CLASS_COLORS = {
    0: (1.0, 0.2, 0.2, 1.0),  # Person
    1: (1.0, 1.0, 0.0, 1.0),  # Bicycle
    2: (0.0, 1.0, 0.0, 1.0),  # Car
    3: (0.0, 0.5, 1.0, 1.0),  # Motorcycle
    5: (0.8, 0.2, 1.0, 1.0),  # Bus
    7: (1.0, 0.5, 0.0, 1.0),  # Truck
}

DEFAULT_COLOR = (1.0, 1.0, 1.0, 1.0)


def get_class_color(class_id):
    return CLASS_COLORS.get(class_id, DEFAULT_COLOR)
