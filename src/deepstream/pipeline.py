import os

import gi

gi.require_version("Gst", "1.0")

from gi.repository import Gst, GLib

from src.deepstream.probes.tracker_probe import tracker_probe


class DeepStreamPipeline:

    def __init__(self):

        Gst.init(None)

        self.pipeline = Gst.Pipeline.new(
            "traffic-detection-pipeline"
        )

        self.loop = GLib.MainLoop()

        self.elements = {}

        self.rtsp_url = os.getenv("RTSP_URL")

        self.source_sink_pad = None
        self.source_linked = False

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
            "[INFERENCE] YOLO26n configured",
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

        tracker.set_property(
            "tracker-width", 640
        )

        tracker.set_property(
            "tracker-height", 384
        )

        tracker.set_property(
            "gpu-id", 0
        )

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

        sink_type = os.getenv(
            "DEEPSTREAM_SINK",
            "nveglglessink"
        )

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
            None
        )

        if not probe_id:
            raise RuntimeError(
                "Cannot attach tracker probe"
            )

        print(
            "[PROBE] Attached after NvDCF",
            flush=True
        )

    # ==========================================
    # BUILD PIPELINE
    # ==========================================

    def build(self):

        print(
            "[PIPELINE] Creating elements",
            flush=True
        )

        source = self.create_source()
        mux = self.create_streammux()
        pgie = self.create_inference()
        tracker = self.create_tracker()
        osd = self.create_osd()
        sink = self.create_sink()

        self.link_source(source, mux)

        links = [
            (mux, pgie),
            (pgie, tracker),
            (tracker, osd),
            (osd, sink),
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

        self.attach_tracker_probe(tracker)

        bus = self.pipeline.get_bus()

        bus.add_signal_watch()

        bus.connect(
            "message",
            self.on_bus_message
        )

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
