import pyds


def draw_trails(frame_meta, trail_manager, source_id):
    """
    Render tracking trails using NvDsDisplayMeta.
    """

    tracks = trail_manager.get_tracks(source_id)

    for key, state in tracks.items():

        points = list(state.trail_points)

        if len(points) < 2:
            continue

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

                line.x1 = int(p1[0])
                line.y1 = int(p1[1])

                line.x2 = int(p2[0])
                line.y2 = int(p2[1])

                line.line_width = 3

                # Green trail
                line.line_color.set(
                    0.0,
                    1.0,
                    0.0,
                    1.0
                )

                display_meta.num_lines += 1

            if display_meta.num_lines > 0:

                pyds.nvds_add_display_meta_to_frame(
                    frame_meta,
                    display_meta
                )

