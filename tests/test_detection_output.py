"""Unit and integration tests for AeroTrack detection data schemas and YOLO inference."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from aerotrack.detection.detector import Detection, DetectionResult
from aerotrack.detection.yolo_detector import YOLODetector


def test_detection_valid_creation():
    det = Detection(
        class_id=3,
        class_name="car",
        confidence=0.88,
        bbox_xyxy=[100.0, 150.0, 200.0, 220.0],
        bbox_xywh=[100.0, 150.0, 100.0, 70.0],
        bbox_normalized=[0.23, 0.38, 0.15, 0.14],
    )
    assert det.class_id == 3
    assert det.class_name == "car"
    assert det.confidence == 0.88
    d_dict = det.to_dict()
    assert d_dict["class_id"] == 3
    assert d_dict["confidence"] == 0.88


def test_detection_invalid_negative_coordinates():
    with pytest.raises(ValueError, match="cannot be negative"):
        Detection(
            class_id=0,
            class_name="pedestrian",
            confidence=0.5,
            bbox_xyxy=[-10.0, 20.0, 50.0, 80.0],
            bbox_xywh=[-10.0, 20.0, 60.0, 60.0],
            bbox_normalized=[0.1, 0.1, 0.2, 0.2],
        )


def test_detection_invalid_inverted_coordinates():
    with pytest.raises(ValueError, match="Invalid bounding box boundaries"):
        Detection(
            class_id=0,
            class_name="pedestrian",
            confidence=0.5,
            bbox_xyxy=[100.0, 20.0, 50.0, 80.0],  # x1 > x2
            bbox_xywh=[100.0, 20.0, -50.0, 60.0],
            bbox_normalized=[0.1, 0.1, 0.2, 0.2],
        )


def test_detection_invalid_confidence():
    with pytest.raises(ValueError, match="Confidence score"):
        Detection(
            class_id=0,
            class_name="pedestrian",
            confidence=1.5,  # Out of range
            bbox_xyxy=[10.0, 20.0, 50.0, 80.0],
            bbox_xywh=[10.0, 20.0, 40.0, 60.0],
            bbox_normalized=[0.1, 0.1, 0.2, 0.2],
        )


def test_detection_result_empty_serialization(tmp_path: Path):
    result = DetectionResult(
        source_path="empty_test.jpg",
        image_height=480,
        image_width=640,
        model_name="yolov8n",
        weights_path="weights/yolov8n.pt",
        vocabulary_type="visdrone10",
        device="cpu",
        preprocess_time_ms=2.0,
        inference_time_ms=25.0,
        postprocess_time_ms=1.0,
        detections=[],
    )

    assert result.count == 0
    assert result.total_latency_ms == 28.0

    json_path = tmp_path / "empty_detections.json"
    result.save_json(json_path)
    assert json_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["detection_count"] == 0
    assert data["detections"] == []
    assert data["model"]["name"] == "yolov8n"
    assert data["image_dimensions"]["height"] == 480


def test_detection_result_json_and_csv_export(tmp_path: Path):
    det1 = Detection(
        class_id=0, class_name="pedestrian", confidence=0.75,
        bbox_xyxy=[10.0, 20.0, 30.0, 50.0], bbox_xywh=[10.0, 20.0, 20.0, 30.0],
        bbox_normalized=[0.03, 0.07, 0.03, 0.06],
    )
    det2 = Detection(
        class_id=3, class_name="car", confidence=0.92,
        bbox_xyxy=[100.0, 200.0, 180.0, 260.0], bbox_xywh=[100.0, 200.0, 80.0, 60.0],
        bbox_normalized=[0.21, 0.47, 0.12, 0.12],
    )
    result = DetectionResult(
        source_path="aerial_01.jpg",
        image_height=480,
        image_width=640,
        model_name="yolov8n",
        weights_path="weights/yolov8n.pt",
        vocabulary_type="visdrone10",
        device="cpu",
        detections=[det1, det2],
    )

    json_path = tmp_path / "detections.json"
    csv_path = tmp_path / "detections.csv"

    result.save_json(json_path)
    result.save_csv(csv_path)

    assert json_path.is_file()
    assert csv_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["detection_count"] == 2
    assert payload["detections"][0]["class_name"] == "pedestrian"
    assert payload["detections"][1]["class_name"] == "car"

    csv_content = csv_path.read_text(encoding="utf-8")
    assert "pedestrian" in csv_content
    assert "car" in csv_content


def test_yolo_missing_weights_raises_error():
    with pytest.raises(FileNotFoundError, match="Model weights file not found"):
        YOLODetector(weights_path="invalid_path_to_model_xyz.pt")


def test_yolo_missing_image_raises_error():
    # If weights/yolov8n.pt exists or can resolve yolov8n.pt
    detector = YOLODetector(weights_path="weights/yolov8n.pt")
    with pytest.raises(FileNotFoundError, match="Input image file not found"):
        detector.predict(image="non_existent_image_12345.jpg")


def test_mocked_yolo_inference():
    """Verify YOLODetector prediction pipeline with a mocked Ultralytics YOLO model."""
    mock_box = MagicMock()
    mock_box.cls = [MagicMock(item=lambda: 3)]
    mock_box.conf = [MagicMock(item=lambda: 0.85)]
    mock_box.xyxy = [MagicMock(tolist=lambda: [50.0, 60.0, 150.0, 140.0])]

    mock_result = MagicMock()
    mock_result.boxes = [mock_box]
    mock_result.speed = {"preprocess": 1.5, "inference": 18.0, "postprocess": 1.2}

    with patch("ultralytics.YOLO") as mock_yolo_cls:
        mock_yolo_instance = MagicMock()
        mock_yolo_instance.names = {0: "person", 2: "car", 3: "motorcycle", 5: "bus"}
        mock_yolo_instance.predict.return_value = [mock_result]
        mock_yolo_cls.return_value = mock_yolo_instance

        detector = YOLODetector(weights_path="yolov8n.pt", target_dataset="coco")
        fake_img = np.zeros((480, 640, 3), dtype=np.uint8)
        res = detector.predict(fake_img, conf_threshold=0.3)

        assert res.count == 1
        assert res.detections[0].class_id == 3
        assert res.detections[0].class_name == "motorcycle"
        assert res.detections[0].confidence == 0.85
        assert res.total_latency_ms == pytest.approx(20.7, 0.1)


@pytest.mark.integration
def test_real_model_smoke_test():
    """Real end-to-end inference smoke test on sample aerial image."""
    weights_path = Path("weights/yolov8n.pt")
    image_path = Path("data/samples/sample_aerial.jpg")

    if not weights_path.is_file() or not image_path.is_file():
        pytest.skip("weights/yolov8n.pt or data/samples/sample_aerial.jpg not found")

    detector = YOLODetector(weights_path=weights_path)
    res = detector.predict(image=image_path, conf_threshold=0.25)

    assert res.image_height == 480
    assert res.image_width == 640
    assert res.total_latency_ms > 0.0
    assert isinstance(res.detections, list)
