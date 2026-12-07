from colorsys import hsv_to_rgb


CLASS_COLORS = {
    0: (1.0, 0.2, 0.2, 1.0),  # Person
    1: (1.0, 1.0, 0.0, 1.0),  # Bicycle
    2: (0.0, 1.0, 0.0, 1.0),  # Car
    3: (0.0, 0.5, 1.0, 1.0),  # Motorcycle
    4: (0.60, 0.80, 1.0, 1.0),  # Airplane
    5: (0.8, 0.2, 1.0, 1.0),  # Bus
    6: (1.0, 0.45, 0.75, 1.0),  # Train
    7: (1.0, 0.5, 0.0, 1.0),  # Truck
    8: (0.0, 0.65, 0.55, 1.0),  # Boat
    9: (0.0, 1.0, 1.0, 1.0),  # Traffic light
    10: (0.95, 0.30, 0.55, 1.0),  # Fire hydrant
    11: (1.0, 0.0, 0.85, 1.0),  # Stop sign
    12: (0.65, 1.0, 0.25, 1.0),  # Parking meter
}

DEFAULT_COLOR = (1.0, 1.0, 1.0, 1.0)


def get_class_color(class_id):
    color = CLASS_COLORS.get(class_id)
    if color is not None:
        return color
    if class_id < 0:
        return DEFAULT_COLOR

    # Space successive class hues apart and vary saturation for similar hues.
    hue = (class_id * 0.61803398875) % 1.0
    saturation = (0.60, 0.80, 0.95)[class_id % 3]
    return (*hsv_to_rgb(hue, saturation, 1.0), 1.0)


def style_tracked_box(obj_meta, class_name, track_id=None):
    color = get_class_color(obj_meta.class_id)
    confidence = float(obj_meta.confidence)
    conf_text = f"{confidence * 100:.1f}%" if confidence >= 0.0 else "N/A"

    rect = obj_meta.rect_params
    rect.border_width = 3
    rect.has_bg_color = 0
    rect.border_color.set(*color)

    text = obj_meta.text_params
    label = f"{class_name} | {conf_text}"
    text.display_text = f"ID: {track_id} | {label}" if track_id is not None else label
    text.x_offset = max(0, int(rect.left))
    text.y_offset = max(0, int(rect.top) - 22)
    text.font_params.font_name = "Sans"
    text.font_params.font_size = 14
    text.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
    text.set_bg_clr = 1
    text.text_bg_clr.set(color[0] * 0.35, color[1] * 0.35, color[2] * 0.35, 0.9)
