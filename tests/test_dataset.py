"""Unit tests for AeroTrack data validation, annotation conversion, and dataset statistics."""

from pathlib import Path

import pytest

from aerotrack.data.annotation_conversion import (
    convert_visdrone_annotation_file,
    convert_visdrone_split,
    raw_visdrone_to_yolo_line,
    yolo_to_visdrone_line,
)
from aerotrack.data.dataset_statistics import compute_dataset_statistics
from aerotrack.data.dataset_validation import (
    parse_visdrone_line,
    validate_annotation_line,
    validate_visdrone_split,
)


def test_parse_visdrone_line_valid():
    line = "100,150,50,40,1,4,0,1"
    parsed = parse_visdrone_line(line)
    assert parsed["bbox_left"] == 100.0
    assert parsed["bbox_top"] == 150.0
    assert parsed["bbox_width"] == 50.0
    assert parsed["bbox_height"] == 40.0
    assert parsed["score"] == 1.0
    assert parsed["category"] == 4  # van
    assert parsed["truncation"] == 0
    assert parsed["occlusion"] == 1


def test_parse_visdrone_line_invalid_length():
    with pytest.raises(ValueError, match="Expected at least 8"):
        parse_visdrone_line("100,150,50,40")


def test_parse_visdrone_line_non_numeric():
    with pytest.raises(ValueError, match="Non-numeric field"):
        parse_visdrone_line("100,150,foo,40,1,4,0,1")


def test_validate_annotation_line_valid():
    line = "50,60,40,30,1,1,0,0"  # pedestrian
    is_valid, err, data = validate_annotation_line(line, img_width=640, img_height=480)
    assert is_valid is True
    assert err is None
    assert data["category"] == 1


def test_validate_annotation_line_negative_coords():
    line = "-10,60,40,30,1,1,0,0"
    is_valid, err, _ = validate_annotation_line(line, img_width=640, img_height=480)
    assert is_valid is False
    assert "Negative coordinates" in err


def test_validate_annotation_line_invalid_dimensions():
    line = "50,60,0,30,1,1,0,0"
    is_valid, err, _ = validate_annotation_line(line, img_width=640, img_height=480)
    assert is_valid is False
    assert "Non-positive dimensions" in err


def test_validate_annotation_line_invalid_category():
    line = "50,60,40,30,1,99,0,0"
    is_valid, err, _ = validate_annotation_line(line, img_width=640, img_height=480)
    assert is_valid is False
    assert "Invalid category ID" in err


def test_raw_visdrone_to_yolo_line_conversion():
    # Image 1000x500
    # Box left=100, top=100, w=200, h=100 -> cx=200, cy=150
    # norm_cx = 200/1000 = 0.2, norm_cy = 150/500 = 0.3, norm_w = 200/1000 = 0.2, norm_h = 100/500 = 0.2
    # category 4 (van) -> YOLO class 3 (car=3, van=4 in raw -> 3 in yolo)
    line = "100,100,200,100,1,4,0,0"
    yolo_str = raw_visdrone_to_yolo_line(line, img_width=1000, img_height=500)
    assert yolo_str is not None
    parts = yolo_str.split()
    assert parts[0] == "3"  # van: raw 4 -> yolo 3
    assert float(parts[1]) == pytest.approx(0.2, 1e-4)
    assert float(parts[2]) == pytest.approx(0.3, 1e-4)
    assert float(parts[3]) == pytest.approx(0.2, 1e-4)
    assert float(parts[4]) == pytest.approx(0.2, 1e-4)


def test_raw_visdrone_to_yolo_line_filtering():
    # Category 0: ignored regions -> should be filtered
    line_ignored = "50,50,20,20,1,0,0,0"
    assert raw_visdrone_to_yolo_line(line_ignored, 640, 480, filter_eval_only=True) is None

    # Category 11: others -> should be filtered
    line_others = "50,50,20,20,1,11,0,0"
    assert raw_visdrone_to_yolo_line(line_others, 640, 480, filter_eval_only=True) is None


def test_yolo_to_visdrone_line_roundtrip():
    # YOLO: class 3, center=(0.2, 0.3), w=0.2, h=0.2 on 1000x500
    # Should convert back to left=100, top=100, w=200, h=100, raw_cls=4
    yolo_line = "3 0.200000 0.300000 0.200000 0.200000"
    vis_line = yolo_to_visdrone_line(yolo_line, img_width=1000, img_height=500)
    parts = [p.strip() for p in vis_line.split(",")]
    assert int(parts[0]) == 100
    assert int(parts[1]) == 100
    assert int(parts[2]) == 200
    assert int(parts[3]) == 100
    assert parts[5] == "4"  # raw class 4


def test_annotation_file_and_split_conversion(tmp_path: Path):
    # Setup mock image and annotation files
    img_dir = tmp_path / "images"
    ann_dir = tmp_path / "annotations"
    out_dir = tmp_path / "labels"
    img_dir.mkdir()
    ann_dir.mkdir()

    import cv2
    import numpy as np
    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(img_dir / "sample_001.jpg"), dummy_img)

    ann_content = (
        "10,10,30,40,1,1,0,0\n"   # pedestrian -> yolo 0
        "100,100,60,50,1,4,0,0\n" # van -> yolo 3
        "200,200,50,50,1,0,0,0\n" # ignored -> filtered
    )
    with open(ann_dir / "sample_001.txt", "w", encoding="utf-8") as f:
        f.write(ann_content)

    summary = convert_visdrone_split(
        images_dir=img_dir,
        raw_annotations_dir=ann_dir,
        output_labels_dir=out_dir,
        filter_eval_only=True,
    )

    assert summary["files_converted"] == 1
    assert summary["boxes_converted"] == 2  # 2 valid, 1 ignored

    out_file = out_dir / "sample_001.txt"
    assert out_file.is_file()
    with open(out_file, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    assert len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("3 ")


def test_dataset_validation_and_statistics(tmp_path: Path):
    img_dir = tmp_path / "images"
    ann_dir = tmp_path / "annotations"
    img_dir.mkdir()
    ann_dir.mkdir()

    import cv2
    import numpy as np
    cv2.imwrite(str(img_dir / "img1.jpg"), np.zeros((480, 640, 3), dtype=np.uint8))
    cv2.imwrite(str(img_dir / "img2.jpg"), np.zeros((480, 640, 3), dtype=np.uint8))

    # img1 has 2 small objects (e.g. pedestrian, area < 1024)
    # img2 has 1 large object (area > 9216)
    with open(ann_dir / "img1.txt", "w", encoding="utf-8") as f:
        f.write("10,10,20,20,1,1,0,0\n100,100,15,20,1,1,0,0\n")
    with open(ann_dir / "img2.txt", "w", encoding="utf-8") as f:
        f.write("50,50,150,100,1,5,0,0\n")  # truck: 150*100=15000 > 9216 (large)

    val_summary = validate_visdrone_split(img_dir, ann_dir, split_name="test_split")
    assert val_summary.is_valid is True
    assert val_summary.total_images == 2
    assert val_summary.valid_pairs == 2
    assert val_summary.total_objects == 3

    stats = compute_dataset_statistics(img_dir, ann_dir, split_name="test_split")
    assert stats.total_images == 2
    assert stats.total_objects == 3
    assert stats.mean_objects_per_image == pytest.approx(1.5, 0.01)
    assert stats.scale_counts["small"] == 2
    assert stats.scale_counts["large"] == 1
    assert "pedestrian" in stats.class_counts
    assert stats.class_counts["pedestrian"] == 2

    # Verify JSON export
    stats_json = tmp_path / "stats.json"
    stats.save_json(stats_json)
    assert stats_json.is_file()
