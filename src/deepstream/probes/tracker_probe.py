import pyds
from gi.repository import Gst

from src.deepstream.visualization.class_colors import (
    style_tracked_box
)

from src.deepstream.visualization.label_manager import (
    get_class_name
)

INVALID_TRACK_ID = 0xFFFFFFFFFFFFFFFF

def tracker_probe(pad, info, user_data):

    trail_manager, inference_probe = user_data
    gst_buffer = info.get_buffer()

    if gst_buffer is None:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(
        hash(gst_buffer)
    )

    if batch_meta is None:
        return Gst.PadProbeReturn.OK

    l_frame = batch_meta.frame_meta_list

    while l_frame is not None:

        try:
            frame_meta = pyds.NvDsFrameMeta.cast(
                l_frame.data
            )
        except StopIteration:
            break

        source_id = int(frame_meta.source_id)
        frame_num = int(frame_meta.frame_num)

        observed_keys = set()
        l_obj = frame_meta.obj_meta_list

        while l_obj is not None:

            try:
                obj_meta = pyds.NvDsObjectMeta.cast(
                    l_obj.data
                )
            except StopIteration:
                break

            track_id = int(obj_meta.object_id)
            class_id = int(obj_meta.class_id)

            if track_id != INVALID_TRACK_ID:

                rect = obj_meta.rect_params

                left = float(rect.left)
                top = float(rect.top)
                width = float(rect.width)
                height = float(rect.height)

                x = int(left + width / 2)
                y = int(top + height)

                key = (
                    source_id,
                    class_id,
                    track_id
                )

                # Detections are filtered by ROI before tracking.
                # Keep recording while NvDCF reports a valid ID.
                observed_keys.add(key)
                trail_manager.update(
                    source_id=source_id,
                    class_id=class_id,
                    track_id=track_id,
                    point=(x, y),
                    frame_num=frame_num,
                )

                style_tracked_box(obj_meta, get_class_name(class_id), track_id)

                # Per-object tracking diagnostics.
                # if frame_num % 30 == 0:
                #     print(
                #         f"[TRACK] Source={source_id} "
                #         f"Frame={frame_num} "
                #         f"ID={track_id} "
                #         f"Class={class_id} "
                #         f"BBox=({left:.1f},{top:.1f},"
                #         f"{width:.1f},{height:.1f}) "
                #         f"BottomCenter=({x},{y})",
                #         flush=True
                #     )

            try:
                l_obj = l_obj.next
            except StopIteration:
                break

        trail_manager.mark_missing(
            source_id,
            observed_keys,
            frame_num
        )
        inference_probe.attach_display_detections(batch_meta, frame_meta)

        try:
            l_frame = l_frame.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK
