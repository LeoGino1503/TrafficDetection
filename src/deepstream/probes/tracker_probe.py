import pyds
from gi.repository import Gst

from src.deepstream.tracker.trail_manager import TrailManager
from src.deepstream.visualization.osd_renderer import (
    draw_trails
)
from src.deepstream.visualization.class_colors import (
    get_class_color
)

from src.deepstream.visualization.label_manager import (
    get_class_name
)

INVALID_TRACK_ID = 0xFFFFFFFFFFFFFFFF

trail_manager = TrailManager(
    max_points=100,
    min_distance=5,
    max_sampling_distance=50,
    missing_retention_frames=60,
    outside_confirm_frames=3,
    screen_margin=20,
)


def tracker_probe(pad, info, user_data):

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

                observed_keys.add(key)

                trail_manager.update(
                    source_id=source_id,
                    class_id=class_id,
                    track_id=track_id,
                    point=(x, y),
                    frame_num=frame_num,
                )

                # Hiển thị Tracking ID
                                # ==============================
                # Class information
                # ==============================

                class_name = get_class_name(class_id)
                color = get_class_color(class_id)

                confidence = float(obj_meta.confidence)

                if confidence >= 0.0:
                    conf_text = f"{confidence * 100:.1f}%"
                else:
                    conf_text = "N/A"

                # ==============================
                # Bounding Box
                # ==============================

                rect.border_width = 3
                rect.has_bg_color = 0

                rect.border_color.set(*color)

                # ==============================
                # Object Label
                # ==============================

                text = obj_meta.text_params

                text.display_text = (
                    f"ID: {track_id} | "
                    f"{class_name} | "
                    f"{conf_text}"
                )

                text.x_offset = max(0, int(rect.left))

                text.y_offset = max(
                    0,
                    int(rect.top) - 22
                )

                # Font
                text.font_params.font_name = "Sans"
                text.font_params.font_size = 14

                text.font_params.font_color.set(
                    1.0, 1.0, 1.0, 1.0
                )

                # Background
                text.set_bg_clr = 1

                text.text_bg_clr.set(
                    color[0] * 0.35,
                    color[1] * 0.35,
                    color[2] * 0.35,
                    0.9
                )

                # Log mỗi 30 frame để tránh spam terminal
                if frame_num % 30 == 0:
                    print(
                        f"[TRACK] Source={source_id} "
                        f"Frame={frame_num} "
                        f"ID={track_id} "
                        f"Class={class_id} "
                        f"BBox=({left:.1f},{top:.1f},"
                        f"{width:.1f},{height:.1f}) "
                        f"BottomCenter=({x},{y})",
                        flush=True
                    )

            try:
                l_obj = l_obj.next
            except StopIteration:
                break

        trail_manager.mark_missing(
            source_id,
            observed_keys,
            frame_num
        )
        draw_trails(
            frame_meta,
            trail_manager,
            source_id
        )   

        try:
            l_frame = l_frame.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK
