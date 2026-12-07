import pyds
from gi.repository import Gst
from src.deepstream.visualization.class_colors import (
    get_class_color
)
from math import hypot
import math

TRAIL_LINE_WIDTH = 2
TRAIL_SPLINE_ALPHA = 0.5
TRAIL_SPLINE_SUBDIVISIONS = 4
TRAIL_SPLINE_MIN_STEP = 4.0
TRAIL_SPLINE_MAX_SUBDIVISIONS = 16

TRAIL_MIN_POINTS = 3
TRAIL_MIN_TOTAL_LENGTH = 40

def trail_display_probe(pad, info, trail_manager):
    buffer = info.get_buffer()
    if buffer is None:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
    if batch_meta is None:
        return Gst.PadProbeReturn.OK

    frames = batch_meta.frame_meta_list
    while frames is not None:
        try:
            frame = pyds.NvDsFrameMeta.cast(frames.data)
            draw_trails(frame, trail_manager, int(frame.source_id))
            frames = frames.next
        except StopIteration:
            break

    return Gst.PadProbeReturn.OK


def draw_trails(frame_meta, trail_manager, source_id):
    """
    Render tracking trails using NvDsDisplayMeta.
    """

    tracks = trail_manager.get_tracks(source_id)

    for state in tracks.values():

        if state.missing_frames or len(state.trail_points) < TRAIL_MIN_POINTS:
            continue
        if state.rendered_points is None:
            raw_points = list(state.trail_points)
            state.rendered_points = ()
            if should_draw_trail(raw_points):
                state.rendered_points = tuple(
                    (max(0, round(x)), max(0, round(y)))
                    for x, y in smooth_trail(raw_points)
                )

        points = state.rendered_points
        if len(points) < 2:
            continue

        color = get_class_color(state.class_id)
        # NvDsDisplayMeta supports a limited number
        # of line segments per metadata object.
        for start in range(0, len(points) - 1, 15):

            display_meta = (
                pyds.nvds_acquire_display_meta_from_pool(
                    frame_meta.base_meta.batch_meta
                )
            )

            if display_meta is None:
                continue

            display_meta.num_lines = 0

            end = min(start + 15, len(points) - 1)

            for i in range(start, end):

                if display_meta.num_lines >= 16:
                    break

                p1 = points[i]
                p2 = points[i + 1]

                line = display_meta.line_params[
                    display_meta.num_lines
                ]

                line.x1, line.y1 = p1
                line.x2, line.y2 = p2

                line.line_width = TRAIL_LINE_WIDTH

                # Green trail
                line.line_color.set(*color)

                display_meta.num_lines += 1

            if display_meta.num_lines > 0:

                pyds.nvds_add_display_meta_to_frame(
                    frame_meta,
                    display_meta
                )
def catmull_rom(p0, p1, p2, p3, u, alpha=0.5):

    def get_t(t, a, b):
        distance = math.hypot(
            b[0] - a[0],
            b[1] - a[1]
        )

        return t + max(distance, 1e-6) ** alpha

    def interpolate(a, b, ta, tb, t):

        ratio = (t - ta) / (tb - ta)

        return (
            a[0] + ratio * (b[0] - a[0]),
            a[1] + ratio * (b[1] - a[1])
        )

    t0 = 0.0
    t1 = get_t(t0, p0, p1)
    t2 = get_t(t1, p1, p2)
    t3 = get_t(t2, p2, p3)

    t = t1 + u * (t2 - t1)

    a1 = interpolate(p0, p1, t0, t1, t)
    a2 = interpolate(p1, p2, t1, t2, t)
    a3 = interpolate(p2, p3, t2, t3, t)

    b1 = interpolate(a1, a2, t0, t2, t)
    b2 = interpolate(a2, a3, t1, t3, t)

    return interpolate(b1, b2, t1, t2, t)

def smooth_trail(
    points,
    subdivisions=TRAIL_SPLINE_SUBDIVISIONS
):

    # Remove duplicate consecutive points
    filtered = []

    for point in points:

        if not filtered or point != filtered[-1]:
            filtered.append(point)

    points = filtered

    if len(points) < 3:
        return points

    # Extrapolate endpoints
    first = (
        2 * points[0][0] - points[1][0],
        2 * points[0][1] - points[1][1]
    )

    last = (
        2 * points[-1][0] - points[-2][0],
        2 * points[-1][1] - points[-2][1]
    )

    extended = [
        first,
        *points,
        last
    ]

    result = [points[0]]

    for i in range(len(extended) - 3):

        p0 = extended[i]
        p1 = extended[i + 1]
        p2 = extended[i + 2]
        p3 = extended[i + 3]

        distance = math.hypot(
            p2[0] - p1[0],
            p2[1] - p1[1]
        )

        steps = max(
            subdivisions,
            math.ceil(
                distance / TRAIL_SPLINE_MIN_STEP
            )
        )

        steps = min(
            steps,
            TRAIL_SPLINE_MAX_SUBDIVISIONS
        )

        for j in range(1, steps + 1):

            u = j / steps

            point = catmull_rom(
                p0,
                p1,
                p2,
                p3,
                u,
                alpha=TRAIL_SPLINE_ALPHA
            )

            result.append(point)

    return result

def calculate_trail_length(points):

    return sum(
        hypot(
            p2[0] - p1[0],
            p2[1] - p1[1]
        )
        for p1, p2 in zip(
            points[:-1],
            points[1:]
        )
    )

def should_draw_trail(points):

    if len(points) < TRAIL_MIN_POINTS:
        return False

    total_length = calculate_trail_length(points)

    if total_length < TRAIL_MIN_TOTAL_LENGTH:
        return False

    return True
