import math
import gi

gi.require_version("Gst", "1.0")

from gi.repository import Gst, GLib

from src.configs.runtime import get_rtsp_url, read_config
from src.deepstream.probes.tracker_probe import INVALID_TRACK_ID, tracker_probe
from src.deepstream.tracker.trail_manager import TrailManager
from src.deepstream.visualization.osd_renderer import trail_display_probe

import cv2
import numpy as np

gi.require_version("GstVideo", "1.0")

from gi.repository import GstVideo

gi.require_version("GstRtsp", "1.0")

from gi.repository import GstRtsp

from src.deepstream.roi.roi_scheduler import (
    ROIScheduler
)

from src.deepstream.inference.tensorrt_backend import (
    TensorRTBackend
)

from src.deepstream.inference.dynamic_batch_inference import DynamicBatchROIInference
from src.deepstream.inference.sequential_inference import (
    SequentialROIInference,
    TRAFFIC_LIGHT_CLASS_ID
)

from src.deepstream.inference.metadata_adapter import (
    MetadataAdapter
)

from src.deepstream.inference.inference_probe import (
    InferenceProbe
)
import time

from threading import RLock

import pyds

class DeepStreamPipeline:

    def __init__(self, roi_manager, config=None, evidence=None):

        self.config = read_config() if config is None else config
        self.evidence = evidence

        Gst.init(None)

        self.pipeline = Gst.Pipeline.new(
            "traffic-detection-pipeline"
        )

        self.loop = GLib.MainLoop()

        self.elements = {}

        self.rtsp_url = get_rtsp_url()

        self.source_sink_pad = None
        self.source_linked = False

        self.is_stopping = False

        self.roi_manager = roi_manager

        self.roi_scheduler = None

        self.inference_backend = None

        self.roi_inference = None

        self.metadata_adapter = None

        self.inference_probe = None

        self.metrics_store = None

        self.tracking_timestamps = {}

        self.tracking_metrics_lock = RLock()
        self.trail_manager = TrailManager(
            min_distance=15,
            movement_confirm_frames=2,
            # Allow tracks to return after NvDCF's 75-frame shadow window.
            missing_retention_frames=90
        )

        self.display_fps = self.config.getfloat("display", "fps", fallback=30)
        self.display_pipeline_fps_limit = self.config.getboolean(
            "display", "pipeline-fps-limit", fallback=True
        )

        self.display_interval = (
            1.0 / self.display_fps
            if self.display_fps > 0
            else 0.0
        )

        self.next_display_time = None

        self.display_passed_frames = 0
        self.display_dropped_frames = 0

        if not self.rtsp_url:
            raise RuntimeError(
                "RTSP_URL is not configured"
            )

    # ==========================================
    # ELEMENT CREATION
    # ==========================================

    def create_element(self, factory, name):

        element = Gst.ElementFactory.make(
            factory,
            name
        )

        if element is None:
            raise RuntimeError(
                f"Cannot create GStreamer element: {factory}"
            )

        self.pipeline.add(element)

        self.elements[name] = element

        print(
            f"[ELEMENT] Created: {name} ({factory})",
            flush=True
        )

        return element

    # ==========================================
    # SAFE PROPERTY
    # ==========================================

    def set_property_safe(
        self,
        element,
        property_name,
        value
    ):

        if element.find_property(property_name) is None:
            print(
                f"[WARNING] Property unavailable: "
                f"{element.get_name()}.{property_name}",
                flush=True
            )
            return False

        element.set_property(property_name, value)

        return True

    # ==========================================
    # RTSP SOURCE
    # ==========================================

    def create_source(self):

        source = self.create_element(
            "nvurisrcbin",
            "rtsp-source"
        )

        source.set_property(
            "uri",
            self.rtsp_url
        )

        self.set_property_safe(
            source, "latency", 200
        )

        self.set_property_safe(
            source, "gpu-id", 0
        )

        self.set_property_safe(
            source, "cudadec-memtype", 0
        )

        source.connect(
            "deep-element-added",
            self.on_source_element_added
        )

        print(
            "[SOURCE] RTSP configured",
            flush=True
        )

        return source

    # ==========================================
    # STREAMMUX
    # ==========================================

    def create_streammux(self):

        mux = self.create_element(
            "nvstreammux",
            "stream-muxer"
        )

        mux.set_property("batch-size", 1)
        mux.set_property("width", 1920)
        mux.set_property("height", 1080)
        mux.set_property("live-source", 1)

        mux.set_property(
            "batched-push-timeout",
            40000
        )

        self.set_property_safe(
            mux, "gpu-id", 0
        )

        return mux

    # ==========================================
    # PREPROCESS
    # ==========================================

    def create_preprocess(self):

        preprocess = self.create_element(
            "nvdspreprocess",
            "roi-preprocess"
        )

        preprocess.set_property(
            "config-file",
            "/app/configs/config_preprocess.txt"
        )

        print(
            "[PREPROCESS] Configured 3 ROI",
            flush=True
        )

        return preprocess

    # ==========================================
    # YOLO26 INFERENCE
    # ==========================================

    def create_inference(self):

        pgie = self.create_element(
            "nvinfer",
            "primary-inference"
        )

        pgie.set_property(
            "config-file-path",
            "/app/configs/config_infer_primary_yolo26.txt"
        )

        print(
            "[INFERENCE] YOLO26s configured",
            flush=True
        )

        return pgie

    # ==========================================
    # NVDCF TRACKER
    # ==========================================

    def create_tracker(self):

        tracker = self.create_element(
            "nvtracker",
            "object-tracker"
        )

        tracker.set_property("tracker-width", 640)
        tracker.set_property("tracker-height", 384)
        tracker.set_property("gpu-id", 0)

        tracker.set_property(
            "ll-lib-file",
            "/opt/nvidia/deepstream/deepstream/lib/"
            "libnvds_nvmultiobjecttracker.so"
        )

        tracker.set_property(
            "ll-config-file",
            "/app/configs/config_tracker_NvDCF_perf.yml"
        )

        print(
            "[TRACKER] NvDCF configured",
            flush=True
        )

        return tracker

    # ==========================================
    # OSD
    # ==========================================

    def create_osd(self):

        osd = self.create_element(
            "nvdsosd",
            "onscreen-display"
        )

        self.set_property_safe(
            osd, "process-mode", 0
        )

        self.set_property_safe(
            osd, "display-text", True
        )

        return osd

    # ==========================================
    # SINK
    # ==========================================

    def create_sink(self):

        sink_type = self.config.get("deepstream", "sink", fallback="nveglglessink")

        sink = self.create_element(
            sink_type,
            "video-sink"
        )

        self.set_property_safe(
            sink, "sync", False
        )

        self.set_property_safe(
            sink, "qos", False
        )

        # Avoid waiting for preroll during debugging.
        self.set_property_safe(
            sink, "async", False
        )

        print(
            f"[SINK] Using {sink_type}",
            flush=True
        )

        return sink

    # ==========================================
    # DYNAMIC RTSP PAD
    # ==========================================

    def link_source(self, source, mux):

        self.source_sink_pad = mux.get_request_pad(
            "sink_0"
        )

        if self.source_sink_pad is None:
            raise RuntimeError(
                "Cannot request nvstreammux sink_0"
            )

        source.connect(
            "pad-added",
            self.on_source_pad_added
        )

        print(
            "[SOURCE] Waiting for RTSP dynamic pad",
            flush=True
        )

    def on_source_pad_added(self, element, src_pad):

        print(
            f"[SOURCE] New pad: {src_pad.get_name()}",
            flush=True
        )

        if self.source_linked:
            return

        caps = src_pad.get_current_caps()

        if caps is None:
            caps = src_pad.query_caps(None)

        if caps is None or caps.get_size() == 0:
            print(
                "[SOURCE] Cannot determine caps",
                flush=True
            )
            return

        structure = caps.get_structure(0)

        media_type = structure.get_name()

        print(
            f"[SOURCE] Media type: {media_type}",
            flush=True
        )

        if not media_type.startswith("video/"):
            return

        result = src_pad.link(
            self.source_sink_pad
        )

        if result == Gst.PadLinkReturn.OK:

            self.source_linked = True

            print(
                "[SOURCE] Successfully linked to nvstreammux",
                flush=True
            )

        else:

            print(
                f"[SOURCE] Link failed: {result}",
                flush=True
            )

    def tracker_latency_start(self, pad, info):

        gst_buffer = info.get_buffer()

        if gst_buffer is None:
            return Gst.PadProbeReturn.OK

        batch_meta = (
            pyds.gst_buffer_get_nvds_batch_meta(
                hash(gst_buffer)
            )
        )

        if batch_meta is None:
            return Gst.PadProbeReturn.OK

        now = time.perf_counter()

        frame_list = batch_meta.frame_meta_list

        with self.tracking_metrics_lock:

            # Remove expired timestamps
            expired_keys = [
                key
                for key, timestamp
                in self.tracking_timestamps.items()
                if now - timestamp > 10.0
            ]

            for key in expired_keys:

                self.tracking_timestamps.pop(
                    key,
                    None
                )

            while frame_list is not None:

                try:

                    frame_meta = (
                        pyds.NvDsFrameMeta.cast(
                            frame_list.data
                        )
                    )

                    key = (
                        int(frame_meta.source_id),
                        int(frame_meta.frame_num)
                    )

                    self.tracking_timestamps[key] = now

                    frame_list = frame_list.next

                except StopIteration:
                    break

        return Gst.PadProbeReturn.OK

    def tracker_latency_end(self, pad, info):

        now = time.perf_counter()

        gst_buffer = info.get_buffer()

        if gst_buffer is None:
            return Gst.PadProbeReturn.OK

        batch_meta = (
            pyds.gst_buffer_get_nvds_batch_meta(
                hash(gst_buffer)
            )
        )

        if batch_meta is None:
            return Gst.PadProbeReturn.OK

        frame_list = batch_meta.frame_meta_list

        latencies = []

        while frame_list is not None:

            try:

                frame_meta = (
                    pyds.NvDsFrameMeta.cast(
                        frame_list.data
                    )
                )

                key = (
                    int(frame_meta.source_id),
                    int(frame_meta.frame_num)
                )

                with self.tracking_metrics_lock:

                    start_time = (
                        self.tracking_timestamps.pop(
                            key,
                            None
                        )
                    )

                if start_time is not None:

                    tracking_ms = (
                        now - start_time
                    ) * 1000

                    latencies.append(
                        tracking_ms
                    )

                if self.evidence is not None:
                    self.evidence.record_tracking(
                        *key,
                        lambda: self.collect_tracker_objects(frame_meta),
                        tracking_ms=tracking_ms if start_time is not None else None
                    )

                if self.inference_probe is not None:
                    detect_frame = (
                        self.inference_probe.traffic_light_diagnostic_frames
                        .get(key[0])
                    )
                    if detect_frame is not None and key[1] in (
                        detect_frame, detect_frame + 1
                    ):
                        self.log_traffic_light_tracker_output(frame_meta)

                frame_list = frame_list.next

            except StopIteration:
                break

        if (
            latencies
            and self.metrics_store is not None
        ):

            self.metrics_store.update_stages({

                "tracking_ms": (
                    sum(latencies) / len(latencies)
                )
            })

        return Gst.PadProbeReturn.OK

    @staticmethod
    def collect_tracker_objects(frame_meta):
        objects = []
        node = frame_meta.obj_meta_list
        while node is not None:
            try:
                obj = pyds.NvDsObjectMeta.cast(node.data)
                rect = obj.rect_params
                track_id = int(obj.object_id)
                detector_rect = obj.detector_bbox_info.org_bbox_coords
                detector_box = [
                    float(detector_rect.left), float(detector_rect.top),
                    float(detector_rect.left + detector_rect.width),
                    float(detector_rect.top + detector_rect.height),
                ]
                detector_confidence = float(obj.confidence)
                tracker_confidence = float(obj.tracker_confidence)
                objects.append({
                    "track_id": track_id if track_id != INVALID_TRACK_ID else None,
                    "class_id": int(obj.class_id),
                    "detector_confidence": detector_confidence if math.isfinite(detector_confidence) else None,
                    "tracker_confidence": tracker_confidence if math.isfinite(tracker_confidence) else None,
                    "detector_bbox": (
                        detector_box if all(map(math.isfinite, detector_box))
                        and detector_box[2] > detector_box[0] and detector_box[3] > detector_box[1]
                        else None
                    ),
                    "bbox": [
                        float(rect.left), float(rect.top),
                        float(rect.left + rect.width), float(rect.top + rect.height),
                    ],
                })
                node = node.next
            except StopIteration:
                break
        return objects

    def log_traffic_light_tracker_output(self, frame_meta):

        boxes = []
        obj_list = frame_meta.obj_meta_list
        while obj_list is not None:
            try:
                obj = pyds.NvDsObjectMeta.cast(obj_list.data)
                if int(obj.class_id) == TRAFFIC_LIGHT_CLASS_ID:
                    rect = obj.rect_params
                    boxes.append((
                        int(obj.object_id),
                        round(float(rect.left), 1),
                        round(float(rect.top), 1),
                        round(float(rect.width), 1),
                        round(float(rect.height), 1)
                    ))
                obj_list = obj_list.next
            except StopIteration:
                break

        print(
            f"[TRAFFIC LIGHT] source={frame_meta.source_id} "
            f"frame={frame_meta.frame_num} "
            f"after_tracker(id,x,y,w,h)={boxes}",
            flush=True
        )

    # ==========================================
    # CUSTOM PAD PROBE
    # ==========================================

    def attach_tracker_probe(self, tracker):

        src_pad = tracker.get_static_pad("src")

        if src_pad is None:
            raise RuntimeError(
                "Cannot get NvDCF src pad"
            )

        probe_id = src_pad.add_probe(
            Gst.PadProbeType.BUFFER,
            tracker_probe,
            (self.trail_manager, self.inference_probe)
        )

        if not probe_id:
            raise RuntimeError(
                "Cannot attach tracker probe"
            )

        print(
            "[PROBE] Attached after NvDCF",
            flush=True
        )

    def initialize_inference(self):

        if self.inference_probe is not None:
            return

        mode = self.config.get("inference", "mode", fallback="sequential").strip().lower()
        strategies = {
            "sequential": SequentialROIInference,
            "dynamic_batch": DynamicBatchROIInference,
        }
        if mode not in strategies:
            raise ValueError("[inference] mode must be sequential or dynamic_batch")

        input_width = self.config.getint("inference", "input-width", fallback=640)
        input_height = self.config.getint("inference", "input-height", fallback=640)
        print(f"[PIPELINE] Initializing ROI inference: {mode}", flush=True)

        # ========================================
        # 1. ROI Scheduler
        # ========================================

        self.roi_scheduler = ROIScheduler()

        config = self.roi_manager.get_scheduler_config()

        self.roi_scheduler.update_config(
            source_id=config["source_id"],
            rois=config["rois"],
            source_fps=config["source_fps"]
        )

        # ========================================
        # 2. TensorRT Backend
        # ========================================

        self.inference_backend = TensorRTBackend(
            input_width=input_width,
            input_height=input_height,
            gpu_id=0,
            conf_threshold=0.1,
            dynamic_batch=mode == "dynamic_batch"
        )

        try:

            self.inference_backend.warmup(
                iterations=10
            )
            if self.evidence is not None:
                self.evidence.record_engine(self.inference_backend)

            # ========================================
            # 3. ROI Inference
            # ========================================

            self.roi_inference = strategies[mode](
                roi_manager=self.roi_manager,
                roi_scheduler=self.roi_scheduler,
                inference_backend=self.inference_backend,
                input_width=input_width,
                input_height=input_height,
                conf_threshold=0.25,
                nms_threshold=0.5
            )

            # ========================================
            # 4. Metadata Adapter
            # ========================================

            self.metadata_adapter = MetadataAdapter(
                labels_path="/app/models/labels.txt",
                component_id=1,
                border_width=2
            )

            # ========================================
            # 5. Inference Probe
            # ========================================

            self.inference_probe = InferenceProbe(

                roi_inference=self.roi_inference,

                metadata_adapter=self.metadata_adapter,

                log_interval=5.0,

                metrics_window=10.0,

                metrics_store=self.metrics_store,
                evidence=self.evidence
            )

        except Exception:

            self.inference_backend.close()

            self.inference_backend = None

            raise

        print(
            f"[PIPELINE] ROI inference initialized: {mode}",
            flush=True
        )

    # ==========================================
    # BUILD PIPELINE
    # ==========================================

    def build(self):

        self.initialize_inference()

        print(
            "[PIPELINE] Creating elements",
            flush=True
        )

        # ========================================
        # 1. Core DeepStream elements
        # ========================================

        source = self.create_source()
        mux = self.create_streammux()

        # Sequential ROI inference elements
        inference_convert = self.create_inference_convert()
        inference_caps = self.create_inference_caps()

        tracker = self.create_tracker()
        osd = self.create_osd()

        # ========================================
        # 2. OpenCV display elements
        # ========================================

        converter = self.create_display_convert()
        capsfilter = self.create_display_caps()
        sink = self.create_appsink()

        # ========================================
        # 3. Link RTSP source
        # ========================================

        self.link_source(source, mux)

        # ========================================
        # 4. Link pipeline elements
        # ========================================

        links = [
            (mux, inference_convert),
            (inference_convert, inference_caps),
            (inference_caps, tracker),
            (tracker, osd),
            (osd, converter),
            (converter, capsfilter),
            (capsfilter, sink),
        ]

        for src, dst in links:

            if not src.link(dst):
                raise RuntimeError(
                    f"Cannot link {src.get_name()} "
                    f"to {dst.get_name()}"
                )

            print(
                f"[LINK] {src.get_name()} -> "
                f"{dst.get_name()}",
                flush=True
            )

        # ========================================
        # 5. Sequential ROI Inference Probe
        # ========================================

        inference_pad = (
            inference_caps.get_static_pad("src")
        )

        if inference_pad is None:
            raise RuntimeError(
                "Cannot get inference caps src pad"
            )

        if getattr(self, "inference_probe", None) is None:
            raise RuntimeError(
                "InferenceProbe has not been initialized"
            )

        self.inference_probe.attach(
            inference_pad
        )

        print(
            "[PIPELINE] ROI inference probe attached",
            flush=True
        )

        # ========================================
        # 6. Tracking and trail metadata
        # ========================================

        # Tracking latency monitoring
        self.attach_tracking_latency_probe(tracker)

        # Tracking and trail metadata
        self.attach_tracker_probe(tracker)

        self.attach_display_fps_probe(osd)

        # ========================================
        # 7. Build completed
        # ========================================

        print(
            "[PIPELINE] Build completed",
            flush=True
        )

    # ==========================================
    # BUS MESSAGE
    # ==========================================

    def on_bus_message(self, bus, message):

        msg_type = message.type

        if msg_type == Gst.MessageType.ERROR:

            err, debug = message.parse_error()

            print(
                f"[ERROR] {err}",
                flush=True
            )

            print(
                f"[DEBUG] {debug}",
                flush=True
            )

            self.loop.quit()

        elif msg_type == Gst.MessageType.EOS:

            print(
                "[PIPELINE] EOS",
                flush=True
            )

            self.loop.quit()

        elif msg_type == Gst.MessageType.WARNING:

            err, debug = message.parse_warning()

            print(
                f"[WARNING] {err}",
                flush=True
            )

            print(
                f"[DEBUG] {debug}",
                flush=True
            )

    # ==========================================
    # RUN
    # ==========================================

    def run(self):

        self.build()

        print(
            "[PIPELINE] Starting",
            flush=True
        )

        result = self.pipeline.set_state(
            Gst.State.PLAYING
        )

        if result == Gst.StateChangeReturn.FAILURE:

            self.pipeline.set_state(
                Gst.State.NULL
            )

            raise RuntimeError(
                "Cannot start DeepStream pipeline"
            )

        try:

            self.loop.run()

        except KeyboardInterrupt:

            print(
                "[PIPELINE] Interrupted",
                flush=True
            )

        finally:

            print(
                "[PIPELINE] Stopping",
                flush=True
            )

            self.pipeline.set_state(
                Gst.State.NULL
            )

            self.loop.quit()

            print(
                "[PIPELINE] Stopped",
                flush=True
            )

    def on_new_sample(self, sink):

        sample = sink.emit("pull-sample")

        if sample is None:
            return Gst.FlowReturn.OK

        buffer = sample.get_buffer()
        caps = sample.get_caps()

        info = GstVideo.VideoInfo.new_from_caps(caps)

        width = info.width
        height = info.height
        stride = info.stride[0]

        success, map_info = buffer.map(
            Gst.MapFlags.READ
        )

        if not success:
            return Gst.FlowReturn.ERROR

        try:

            video_meta = GstVideo.buffer_get_video_meta(
                buffer
            )

            offset = info.offset[0]

            if video_meta is not None:

                stride = video_meta.stride[0]
                offset = video_meta.offset[0]

            rgba = np.ndarray(
                shape=(height, width, 4),
                dtype=np.uint8,
                buffer=map_info.data,
                offset=offset,
                strides=(stride, 4, 1)
            )

            frame = cv2.cvtColor(
                rgba,
                cv2.COLOR_RGBA2BGR
            )

            self.display.publish(frame)
            if not self.inference_probe.first_output_received:
                self.inference_probe.first_output_received = True
            if self.evidence is not None:
                self.evidence.record_output(int(buffer.pts), frame)

        finally:

            buffer.unmap(map_info)

        return Gst.FlowReturn.OK

    def create_display_convert(self):

        converter = self.create_element(
            "nvvideoconvert",
            "display-converter"
        )

        return converter

    def create_display_caps(self):

        capsfilter = self.create_element(
            "capsfilter",
            "display-caps"
        )

        width = self.config.getint("display", "width", fallback=1280)
        height = self.config.getint("display", "height", fallback=720)
        capsfilter.set_property(
            "caps",
            Gst.Caps.from_string(
                f"video/x-raw,format=RGBA,width={width},height={height}"
            )
        )

        return capsfilter


    def create_appsink(self):

        sink = self.create_element(
            "appsink",
            "video-appsink"
        )

        sink.set_property("emit-signals", True)
        sink.set_property("sync", False)
        sink.set_property("async", False)

        sink.set_property("max-buffers", 1)
        sink.set_property("drop", True)

        sink.set_property("wait-on-eos", False)
        sink.set_property("enable-last-sample", False)

        sink.connect(
            "new-sample",
            self.on_new_sample
        )

        return sink

    def on_rtsp_before_send(self, source, message):

        if not self.is_stopping:
            return True

        try:

            result, method, uri, version = (
                message.parse_request()
            )

            if result == GstRtsp.RTSPResult.OK:

                if method == GstRtsp.RTSPMethod.PAUSE:

                    print(
                        "[RTSP] Skip PAUSE during shutdown",
                        flush=True
                    )

                    return False

        except Exception as error:

            print(
                f"[RTSP] before-send: {error}",
                flush=True
            )

        return True

    def on_source_element_added(
        self,
        bin_element,
        sub_bin,
        element
    ):

        factory = element.get_factory()

        if factory is None:
            return

        if factory.get_name() != "rtspsrc":
            return

        print(
            f"[RTSP] Found source: {element.get_name()}",
            flush=True
        )

        properties = {
            "teardown-timeout": 100000000,
            "tcp-timeout": 5000000,
            "do-rtsp-keep-alive": True,
        }

        for name, value in properties.items():

            if element.find_property(name) is not None:

                element.set_property(name, value)

                print(
                    f"[RTSP] {name}={value}",
                    flush=True
                )

        element.connect(
            "before-send",
            self.on_rtsp_before_send
        )

    def create_inference_convert(self):

        converter = self.create_element(
            "nvvideoconvert",
            "inference-convert"
        )

        converter.set_property(
            "gpu-id",
            0
        )

        converter.set_property(
            "nvbuf-memory-type",
            3
        )

        return converter

    def create_inference_caps(self):

        capsfilter = self.create_element(
            "capsfilter",
            "inference-caps"
        )

        capsfilter.set_property(
            "caps",
            Gst.Caps.from_string(
                "video/x-raw(memory:NVMM),format=RGBA"
            )
        )

        return capsfilter

    def update_roi_config(self):

        if self.roi_scheduler is None:

            raise RuntimeError(
                "ROI Scheduler is not initialized"
            )

        config = self.roi_manager.get_scheduler_config()

        self.roi_scheduler.update_config(
            source_id=config["source_id"],
            rois=config["rois"],
            source_fps=config["source_fps"]
        )

        print(
            "[PIPELINE] ROI Scheduler updated",
            flush=True
        )

        for roi in config["rois"]:

            print(
                f"[ROI] {roi['id']} | "
                f"FPS={roi['target_fps']} | "
                f"Priority={roi['priority']} | "
                f"Enabled={roi['enabled']}",
                flush=True
            )

    def release_inference(self):

        print(
            "[PIPELINE] Releasing inference resources",
            flush=True
        )

        if self.inference_probe is not None:

            self.inference_probe.detach()

            self.inference_probe = None

        if self.inference_backend is not None:

            self.inference_backend.close()

            self.inference_backend = None

        self.roi_inference = None

        self.metadata_adapter = None

        self.roi_scheduler = None

        print(
            "[PIPELINE] Inference resources released",
            flush=True
        )

    def attach_tracking_latency_probe(self, tracker):

        sink_pad = tracker.get_static_pad("sink")

        src_pad = tracker.get_static_pad("src")

        if sink_pad is None or src_pad is None:

            raise RuntimeError(
                "Cannot get tracker pads"
            )

        sink_pad.add_probe(
            Gst.PadProbeType.BUFFER,
            self.tracker_latency_start
        )

        src_pad.add_probe(
            Gst.PadProbeType.BUFFER,
            self.tracker_latency_end
        )

        print(
            "[MONITORING] Tracking latency probes attached",
            flush=True
        )

    def display_fps_probe_callback(
        self,
        pad,
        info,
        user_data=None
    ):

        if not self.display_pipeline_fps_limit:
            return Gst.PadProbeReturn.OK

        if self.display_interval <= 0:
            return Gst.PadProbeReturn.OK

        gst_buffer = info.get_buffer()

        if gst_buffer is None:
            return Gst.PadProbeReturn.OK

        now = time.monotonic()

        # First frame
        if self.next_display_time is None:

            self.next_display_time = (
                now + self.display_interval
            )

            self.display_passed_frames += 1

            return Gst.PadProbeReturn.OK

        # Drop frames before display deadline
        if now < self.next_display_time:

            self.display_dropped_frames += 1
            if self.evidence is not None:
                self.evidence.record_display_drop(int(gst_buffer.pts))

            return Gst.PadProbeReturn.DROP

        # Advance schedule without accumulating drift
        elapsed = now - self.next_display_time

        skipped_intervals = (
            int(elapsed / self.display_interval) + 1
        )

        self.next_display_time += (
            skipped_intervals * self.display_interval
        )

        self.display_passed_frames += 1

        return Gst.PadProbeReturn.OK

    def attach_display_fps_probe(self, osd):

        sink_pad = osd.get_static_pad("sink")

        if sink_pad is None:

            raise RuntimeError(
                "Cannot get nvdsosd sink pad"
            )

        self.display_fps_probe_id = (
            sink_pad.add_probe(
                Gst.PadProbeType.BUFFER,
                self.display_fps_probe_callback,
                None
            )
        )
        sink_pad.add_probe(
            Gst.PadProbeType.BUFFER,
            trail_display_probe,
            self.trail_manager
        )

        print(
            f"[DISPLAY] Pipeline FPS limit: "
            f"{self.display_fps}",
            flush=True
        )
