from pathlib import Path


LABEL_PATH = Path("/app/models/labels.txt")

CLASS_NAMES = LABEL_PATH.read_text().splitlines()


def get_class_name(class_id):

    if 0 <= class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id].strip().title()

    return f"Class {class_id}"
