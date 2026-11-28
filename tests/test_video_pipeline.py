"""Automated unit and integration tests for AeroTrack video perception pipeline."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from aerotrack.detection.detector import BaseDetector, Detection, DetectionResult
from aerotrack.video.pipeline import VideoPipeline
from aerotrack.video.video_reader import VideoMetadata, VideoReader
from aerotrack.video.video_writer import VideoWriter


def create_synthetic_test_video(path: Path, num_frames: int = 15, width: int = 160, height: int = 120, fps: float = 30.0) -> Path:
    """Create a short synthetic test video file using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(num_frames):
        # Create synthetic frame with shifting color
        frame = np.full((height, width, 3), (i * 15 % 255, 100, 150), dtype=np.uint8)
        # Draw a small box
        cv2.rectangle(frame, (20 + i * 2, 20), (50 + i * 2, 50), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()
    return path


class MockDetector(BaseDetector):
    """Deterministic mock detector for unit tests."""

    def __init__(self, detections_per_frame: int = 1) -> None:
        self.detections_per_frame = detections_per_frame

    def load_weights(self, weights_path: str | Path) -> None:
        pass

    def predict(
        self,
        image: np.ndarray | str | Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        half: bool = False,
    ) -> DetectionResult:
        h, w = (image.shape[:2] if isinstance(image, np.ndarray) else (120, 160))
        dets = []
        if self.detections_per_frame > 0:
            dets.append(
                Detection(
                    class_id=3,
                    class_name="car",
                    confidence=0.85,
                    bbox_xyxy=[20.0, 30.0, 60.0, 70.0],
                    bbox_xywh=[20.0, 30.0, 40.0, 40.0],
                    bbox_normalized=[0.25, 0.42, 0.25, 0.33],
                )
            )
        return DetectionResult(
            source_path=None,
            image_height=h,
            image_width=w,
            model_name="mock_yolo",
            weights_path="mock.pt",
            vocabulary_type="visdrone10",
            device="cpu",
            preprocess_time_ms=1.0,
            inference_time_ms=5.0,
            postprocess_time_ms=0.5,
            detections=dets,
        )

    def get_model_info(self) -> dict:
        return {
            "weights_path": "mock.pt",
            "device": "cpu",
            "vocabulary_type": "visdrone10",
        }


def test_video_reader_metadata_and_stream(tmp_path: Path):
    video_path = tmp_path / "test_in.mp4"
    create_synthetic_test_video(video_path, num_frames=10, width=160, height=120, fps=25.0)

    with VideoReader(video_path) as reader:
        meta = reader.metadata
        assert meta.width == 160
        assert meta.height == 120
        assert meta.fps == pytest.approx(25.0, 0.5)
        assert meta.frame_count == 10
        assert meta.duration_sec == pytest.approx(0.4, 0.1)

        frames = list(reader.stream_frames(stride=1))
        assert len(frames) == 10
        for idx, (f_idx, t_sec, frame, is_proc, dec_ms) in enumerate(frames):
            assert f_idx == idx
            assert t_sec == pytest.approx(idx / meta.fps, 0.01)
            assert is_proc is True
            assert frame.shape == (120, 160, 3)
            assert dec_ms >= 0.0


def test_video_reader_missing_file_raises_error():
    with pytest.raises(FileNotFoundError):
        VideoReader("non_existent_video_xyz.mp4")


def test_video_writer_basic(tmp_path: Path):
    out_path = tmp_path / "test_out.mp4"
    with VideoWriter(out_path, fps=30.0, width=160, height=120) as writer:
        assert writer.output_path.name == "test_out.mp4"
        dummy_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        w_ms = writer.write_frame(dummy_frame)
        assert w_ms >= 0.0

    assert out_path.is_file()
    assert out_path.stat().st_size > 0


def test_video_writer_invalid_dimensions_raises_error(tmp_path: Path):
    with pytest.raises(ValueError):
        VideoWriter(tmp_path / "err.mp4", fps=30.0, width=-100, height=120)

    with pytest.raises(ValueError):
        VideoWriter(tmp_path / "err.mp4", fps=-30.0, width=160, height=120)


def test_video_pipeline_valid_short_video(tmp_path: Path):
    video_path = tmp_path / "short.mp4"
    create_synthetic_test_video(video_path, num_frames=12, width=160, height=120, fps=20.0)

    detector = MockDetector(detections_per_frame=1)
    pipeline = VideoPipeline(detector)

    summary = pipeline.process_video(
        video_path=video_path,
        output_dir=tmp_path / "outputs",
        conf_threshold=0.3,
        frame_stride=1,
        save_annotated_video=True,
        save_json=True,
        save_csv=True,
    )

    assert summary.total_frames_read == 12
    assert summary.processed_frames_count == 12
    assert summary.skipped_frames_count == 0
    assert summary.total_detections_count == 12
    assert summary.class_counts.get("car") == 12
    assert summary.processing_fps > 0.0
    assert summary.average_frame_latency_ms > 0.0

    # Verify JSON and CSV outputs exist
    json_path = tmp_path / "outputs" / "short_video_summary.json"
    csv_path = tmp_path / "outputs" / "short_video_detections.csv"
    mp4_path = tmp_path / "outputs" / "short_annotated.mp4"

    assert json_path.is_file()
    assert csv_path.is_file()
    assert mp4_path.is_file()

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["counts"]["processed_frames"] == 12
    assert len(payload["frames"]) == 12


def test_video_pipeline_frame_stride(tmp_path: Path):
    video_path = tmp_path / "stride.mp4"
    create_synthetic_test_video(video_path, num_frames=10, width=160, height=120, fps=20.0)

    detector = MockDetector(detections_per_frame=1)
    pipeline = VideoPipeline(detector)

    summary = pipeline.process_video(
        video_path=video_path,
        output_dir=tmp_path / "outputs",
        frame_stride=2,  # Process every 2nd frame
        save_annotated_video=True,
        save_json=False,
    )

    assert summary.total_frames_read == 10
    assert summary.processed_frames_count == 5
    assert summary.skipped_frames_count == 5
    assert summary.total_detections_count == 5


def test_video_pipeline_empty_detections(tmp_path: Path):
    video_path = tmp_path / "empty.mp4"
    create_synthetic_test_video(video_path, num_frames=6, width=160, height=120, fps=20.0)

    # Mock detector returning 0 detections
    detector = MockDetector(detections_per_frame=0)
    pipeline = VideoPipeline(detector)

    summary = pipeline.process_video(
        video_path=video_path,
        output_dir=tmp_path / "outputs",
        save_annotated_video=False,
        save_json=True,
    )

    assert summary.total_frames_read == 6
    assert summary.processed_frames_count == 6
    assert summary.total_detections_count == 0
    assert summary.class_counts == {}


def test_video_pipeline_resource_cleanup_on_error(tmp_path: Path):
    video_path = tmp_path / "cleanup.mp4"
    create_synthetic_test_video(video_path, num_frames=8, width=160, height=120, fps=20.0)

    class FailingDetector(BaseDetector):
        def load_weights(self, weights_path): pass
        def predict(self, image, **kwargs):
            raise RuntimeError("Simulated detector hardware failure mid-stream")
        def get_model_info(self): return {}

    pipeline = VideoPipeline(FailingDetector())

    with pytest.raises(RuntimeError, match="Simulated detector hardware failure"):
        pipeline.process_video(
            video_path=video_path,
            output_dir=tmp_path / "outputs",
            save_annotated_video=True,
        )


@pytest.mark.integration
def test_real_yolo_video_smoke_test(tmp_path: Path):
    """Integration smoke test using genuine YOLODetector on a small synthetic test video."""
    weights_path = Path("weights/yolov8n.pt")
    if not weights_path.is_file():
        pytest.skip("weights/yolov8n.pt not found")

    from aerotrack.detection.yolo_detector import YOLODetector

    video_path = tmp_path / "real_smoke.mp4"
    create_synthetic_test_video(video_path, num_frames=5, width=160, height=120, fps=15.0)

    detector = YOLODetector(weights_path=weights_path)
    pipeline = VideoPipeline(detector)

    summary = pipeline.process_video(
        video_path=video_path,
        output_dir=tmp_path / "smoke_out",
        save_annotated_video=True,
        save_json=True,
        save_csv=True,
    )

    assert summary.total_frames_read == 5
    assert summary.processed_frames_count == 5
    assert summary.processing_fps > 0.0
    assert (tmp_path / "smoke_out" / "real_smoke_annotated.mp4").is_file()


def test_video_pipeline_with_bytetrack(tmp_path: Path):
    """Verify VideoPipeline integration with ByteTracker for consistent track ID propagation."""
    from aerotrack.tracking.bytetrack import ByteTracker

    video_path = tmp_path / "track_test.mp4"
    create_synthetic_test_video(video_path, num_frames=8, width=160, height=120, fps=20.0)

    detector = MockDetector(detections_per_frame=1)
    tracker = ByteTracker(track_thresh=0.5)
    pipeline = VideoPipeline(detector=detector, tracker=tracker)

    summary = pipeline.process_video(
        video_path=video_path,
        output_dir=tmp_path / "track_out",
        conf_threshold=0.3,
        frame_stride=1,
        save_annotated_video=True,
        save_json=True,
        save_csv=True,
    )

    assert summary.total_frames_read == 8
    assert summary.processed_frames_count == 8
    assert summary.total_detections_count == 8

    # All frames should have tracked the consistent object with track_id == 1
    for frame_rec in summary.frame_records:
        assert len(frame_rec.detections) == 1
        assert frame_rec.detections[0].track_id == 1

    json_path = tmp_path / "track_out" / "track_test_video_summary.json"
    assert json_path.is_file()
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["frames"][0]["detections"][0]["track_id"] == 1

