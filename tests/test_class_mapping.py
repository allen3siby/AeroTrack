"""Unit tests for VisDrone and COCO class mapping, index conversions, and vocabulary checks."""

import pytest

from aerotrack.data.class_mapping import (
    COCO_CLASSES,
    VISDRONE_DET_CLASSES,
    VISDRONE_RAW_CLASSES,
    detect_model_vocabulary,
    raw_to_yolo_class_id,
    validate_vocabulary_compatibility,
    yolo_to_raw_class_id,
)


def test_visdrone_classes_definitions():
    assert len(VISDRONE_DET_CLASSES) == 10
    assert VISDRONE_DET_CLASSES[0] == "pedestrian"
    assert VISDRONE_DET_CLASSES[3] == "car"
    assert VISDRONE_DET_CLASSES[9] == "motor"

    assert len(VISDRONE_RAW_CLASSES) == 12
    assert VISDRONE_RAW_CLASSES[0] == "ignored_regions"
    assert VISDRONE_RAW_CLASSES[11] == "others"


def test_raw_to_yolo_conversion():
    # 1-based targets map to 0-based YOLO IDs
    for raw_id in range(1, 11):
        yolo_id = raw_to_yolo_class_id(raw_id)
        assert yolo_id == raw_id - 1
        assert VISDRONE_DET_CLASSES[yolo_id] == VISDRONE_RAW_CLASSES[raw_id]

    # Special classes are ignored
    assert raw_to_yolo_class_id(0) is None
    assert raw_to_yolo_class_id(11) is None
    assert raw_to_yolo_class_id(-1) is None
    assert raw_to_yolo_class_id(99) is None


def test_yolo_to_raw_conversion():
    assert yolo_to_raw_class_id(0) == 1
    assert yolo_to_raw_class_id(9) == 10
    with pytest.raises(ValueError):
        yolo_to_raw_class_id(-1)
    with pytest.raises(ValueError):
        yolo_to_raw_class_id(10)


def test_detect_model_vocabulary():
    coco_names = {i: COCO_CLASSES[i] for i in range(80)}
    assert detect_model_vocabulary(coco_names) == "coco80"

    visdrone_names = {i: VISDRONE_DET_CLASSES[i] for i in range(10)}
    assert detect_model_vocabulary(visdrone_names) == "visdrone10"

    custom_names = {0: "drone", 1: "plane"}
    assert detect_model_vocabulary(custom_names) == "custom"


def test_validate_vocabulary_compatibility():
    # VisDrone target with VisDrone model is compatible
    ok, msg = validate_vocabulary_compatibility("visdrone10", "visdrone")
    assert ok is True

    # VisDrone target with COCO model is NOT compatible (triggers warning)
    ok, msg = validate_vocabulary_compatibility("coco80", "visdrone")
    assert ok is False
    assert "COCO-80" in msg
    assert "NOT be relabeled" in msg

    # COCO target with COCO model is compatible
    ok, msg = validate_vocabulary_compatibility("coco80", "coco")
    assert ok is True
