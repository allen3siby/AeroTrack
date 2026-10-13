"""VisDrone and COCO class definitions, index conversions, and vocabulary validation.

Ensures strict distinction between pretrained COCO classes and aerial VisDrone classes,
preventing arbitrary or unprincipled relabeling of predictions.
"""

from __future__ import annotations

from typing import Any

# Official Raw VisDrone 2019 Annotation Categories (1-indexed for targets)
# Annotation format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
VISDRONE_RAW_CLASSES: dict[int, str] = {
    0: "ignored_regions",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}

# Evaluated VisDrone Detection Categories in Standard YOLO Format (0-indexed, 10 categories)
VISDRONE_DET_CLASSES: dict[int, str] = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

# Standard MS COCO 80 Categories (Ultralytics default pretrained vocabulary)
COCO_CLASSES: dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket",
    39: "bottle", 40: "wine glass", 41: "cup", 42: "fork", 43: "knife",
    44: "spoon", 45: "bowl", 46: "banana", 47: "apple", 48: "sandwich",
    49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 60: "dining table", 61: "toilet", 62: "tv", 63: "laptop",
    64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave",
    69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
    74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier",
    79: "toothbrush",
}


def raw_to_yolo_class_id(raw_id: int) -> int | None:
    """Convert raw 1-based VisDrone category ID to 0-based YOLO class ID.

    Raw VisDrone categories 1..10 map to YOLO 0..9.
    Category 0 (ignored regions) and 11 (others) are ignored in benchmark evaluation
    and return None.

    Args:
        raw_id: Category ID from VisDrone raw annotation file.

    Returns:
        int | None: 0-based YOLO class ID, or None if category is non-evaluated.
    """
    if 1 <= raw_id <= 10:
        return raw_id - 1
    return None


def yolo_to_raw_class_id(yolo_id: int) -> int:
    """Convert 0-based YOLO class ID to raw 1-based VisDrone category ID.

    Args:
        yolo_id: 0-based integer in [0, 9].

    Returns:
        int: 1-based raw VisDrone category ID in [1, 10].
    """
    if not (0 <= yolo_id <= 9):
        raise ValueError(f"Invalid VisDrone YOLO class ID: {yolo_id}. Must be between 0 and 9.")
    return yolo_id + 1


def detect_model_vocabulary(model_names: dict[int, str] | list[str] | Any) -> str:
    """Identify the training vocabulary of a loaded detection model.

    Args:
        model_names: Dictionary or list mapping class IDs to class names.

    Returns:
        str: 'visdrone10', 'coco80', or 'custom'.
    """
    if isinstance(model_names, list):
        names_dict = {i: name for i, name in enumerate(model_names)}
    elif isinstance(model_names, dict):
        names_dict = model_names
    else:
        return "custom"

    count = len(names_dict)
    first_name = str(names_dict.get(0, "")).lower()

    if count == 10 and first_name == "pedestrian":
        return "visdrone10"

    if count == 80 and first_name == "person":
        return "coco80"

    return "custom"


def validate_vocabulary_compatibility(
    model_vocab: str,
    target_dataset: str = "visdrone",
) -> tuple[bool, str]:
    """Validate whether the model vocabulary aligns with the target evaluation dataset.

    Prevents naive errors where COCO classes (e.g. 0='person') are mistaken for
    VisDrone classes (e.g. 0='pedestrian') without fine-tuning.

    Args:
        model_vocab: Detected model vocabulary ('coco80', 'visdrone10', 'custom').
        target_dataset: Target evaluation domain ('visdrone' or 'coco').

    Returns:
        tuple[bool, str]: (is_compatible, diagnostic_message).
    """
    target = target_dataset.lower()

    if target == "visdrone":
        if model_vocab == "visdrone10":
            return True, "Model vocabulary matches VisDrone-10 target categories."
        elif model_vocab == "coco80":
            return (
                False,
                "Model was trained on COCO-80, not VisDrone-10. Detections will be output using "
                "COCO categories (e.g., 'person', 'car', 'truck'). They must NOT be relabeled "
                "as VisDrone classes without fine-tuning or formal class alignment.",
            )
        else:
            return (
                False,
                f"Model has a custom vocabulary ({model_vocab}) which does not match VisDrone-10.",
            )

    if target == "coco":
        if model_vocab == "coco80":
            return True, "Model vocabulary matches COCO-80 target categories."
        return (
            False,
            f"Model has '{model_vocab}' vocabulary, which does not match COCO-80.",
        )

    return True, f"Target dataset '{target_dataset}' has no strict schema constraints."
