"""End-to-end video perception pipeline with performance profiling for AeroTrack.

Processes video streams frame-by-frame incrementally, coordinates detector inference,
renders annotated bounding boxes, saves output MP4, and profiles timing breakdowns.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from aerotrack.detection.detector import BaseDetector, Detection
from aerotrack.utils.logging_utils import get_logger
from aerotrack.video.video_reader import VideoMetadata, VideoReader
from aerotrack.video.video_writer import VideoWriter

logger = get_logger("video.pipeline")


@dataclass
class FrameRecord:
    """Detection records and latency profile for a single video frame."""

    frame_index: int
    timestamp_sec: float
    is_processed: bool
    detections: list[Detection] = field(default_factory=list)
    decode_ms: float = 0.0
    detector_ms: float = 0.0
    render_ms: float = 0.0
    write_ms: float = 0.0

    @property
    def total_frame_ms(self) -> float:
        """Total processing latency for this individual frame."""
        return self.decode_ms + self.detector_ms + self.render_ms + self.write_ms

    def to_dict(self) -> dict[str, Any]:
        """Convert frame record to primitive dictionary."""
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "is_processed": self.is_processed,
            "detection_count": len(self.detections),
            "latency_ms": {
                "decode": round(self.decode_ms, 2),
                "detector": round(self.detector_ms, 2),
                "render": round(self.render_ms, 2),
                "write": round(self.write_ms, 2),
                "total": round(self.total_frame_ms, 2),
            },
            "detections": [d.to_dict() for d in self.detections],
        }


@dataclass
class VideoProcessingSummary:
    """Comprehensive performance profile and detection statistics for a processed video."""

    source_path: str
    output_video_path: str | None
    video_metadata: VideoMetadata
    model_name: str
    weights_path: str
    vocabulary_type: str
    device: str
    conf_threshold: float
    imgsz: int
    frame_stride: int
    model_init_time_sec: float
    wall_clock_time_sec: float
    total_frames_read: int
    processed_frames_count: int
    skipped_frames_count: int
    total_detections_count: int
    timing_breakdown_sec: dict[str, float]
    processing_fps: float
    average_frame_latency_ms: float
    latency_percentiles_ms: dict[str, float]
    class_counts: dict[str, int]
    frame_records: list[FrameRecord] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self, include_frames: bool = True) -> dict[str, Any]:
        """Convert summary to dictionary format."""
        payload: dict[str, Any] = {
            "source_video": self.video_metadata.to_dict(),
            "output_video_path": self.output_video_path,
            "model": {
                "name": self.model_name,
                "weights": self.weights_path,
                "vocabulary": self.vocabulary_type,
            },
            "execution": {
                "device": self.device,
                "conf_threshold": self.conf_threshold,
                "imgsz": self.imgsz,
                "frame_stride": self.frame_stride,
                "timestamp_utc": self.timestamp,
            },
            "performance": {
                "model_init_time_sec": round(self.model_init_time_sec, 3),
                "wall_clock_time_sec": round(self.wall_clock_time_sec, 3),
                "timing_breakdown_sec": {
                    k: round(v, 3) for k, v in self.timing_breakdown_sec.items()
                },
                "source_fps": round(self.video_metadata.fps, 2),
                "processing_throughput_fps": round(self.processing_fps, 2),
                "average_frame_latency_ms": round(self.average_frame_latency_ms, 2),
                "latency_percentiles_ms": {
                    k: round(v, 2) for k, v in self.latency_percentiles_ms.items()
                },
            },
            "counts": {
                "total_frames_read": self.total_frames_read,
                "processed_frames": self.processed_frames_count,
                "skipped_frames": self.skipped_frames_count,
                "total_detections": self.total_detections_count,
                "class_distribution": self.class_counts,
            },
        }
        if include_frames:
            payload["frames"] = [f.to_dict() for f in self.frame_records]
        return payload

    def save_json(self, output_path: str | Path, include_frames: bool = True) -> Path:
        """Export structured summary to a JSON file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(include_frames=include_frames), f, indent=2)
        return path

    def save_csv(self, output_path: str | Path) -> Path:
        """Export every detection occurrence across all frames to a tabular CSV file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "frame_index", "timestamp_sec", "track_id", "class_id", "class_name",
                "confidence", "x1", "y1", "x2", "y2", "width", "height"
            ])
            for frame in self.frame_records:
                for d in frame.detections:
                    x1, y1, x2, y2 = d.bbox_xyxy
                    w, h = x2 - x1, y2 - y1
                    writer.writerow([
                        frame.frame_index,
                        f"{frame.timestamp_sec:.3f}",
                        d.track_id if d.track_id is not None else "",
                        d.class_id,
                        d.class_name,
                        f"{d.confidence:.4f}",
                        f"{x1:.2f}",
                        f"{y1:.2f}",
                        f"{x2:.2f}",
                        f"{y2:.2f}",
                        f"{w:.2f}",
                        f"{h:.2f}",
                    ])
        return path


class VideoPipeline:
    """Incremental video perception pipeline with profiling and resource safety."""

    def __init__(self, detector: BaseDetector, tracker: Any | None = None) -> None:
        """Initialize pipeline with a pre-instantiated detector and optional tracker.

        Args:
            detector: Concrete BaseDetector instance (e.g. YOLODetector).
            tracker: Optional BaseTracker instance (e.g. ByteTracker).
        """
        self.detector = detector
        self.tracker = tracker

    def process_video(
        self,
        video_path: str | Path,
        output_dir: str | Path = "outputs/detections",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        frame_stride: int = 1,
        save_annotated_video: bool = True,
        save_json: bool = True,
        save_csv: bool = False,
        max_frames: int | None = None,
        model_init_time_sec: float = 0.0,
    ) -> VideoProcessingSummary:
        """Run incremental frame-by-frame detection over a video file.

        Args:
            video_path: Input video file path.
            output_dir: Target directory for video and metric artifacts.
            conf_threshold: Detection confidence threshold.
            iou_threshold: NMS IoU threshold.
            imgsz: Inference image size.
            frame_stride: Frame sampling interval (1 = process every frame).
            save_annotated_video: Whether to write an annotated MP4.
            save_json: Whether to write structured JSON summary.
            save_csv: Whether to write detection records CSV.
            max_frames: Optional upper limit on processed frames (for quick test runs).

        Returns:
            VideoProcessingSummary: Full profiling breakdown and detection statistics.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        in_path = Path(video_path)

        reader: VideoReader | None = None
        writer: VideoWriter | None = None

        out_video_path: Path | None = None
        if save_annotated_video:
            out_video_path = out_dir / f"{in_path.stem}_annotated.mp4"

        # Timing accumulators (seconds)
        total_decode_sec = 0.0
        total_detector_sec = 0.0
        total_render_sec = 0.0
        total_write_sec = 0.0

        frame_records: list[FrameRecord] = []
        class_counts: dict[str, int] = {}
        processed_latencies_ms: list[float] = []

        total_read = 0
        processed_count = 0
        skipped_count = 0
        total_detections = 0

        if self.tracker is not None:
            self.tracker.reset()

        pipeline_start = time.perf_counter()

        try:
            reader = VideoReader(in_path)
            meta = reader.metadata

            if save_annotated_video and out_video_path is not None:
                writer = VideoWriter(
                    output_path=out_video_path,
                    fps=meta.fps,
                    width=meta.width,
                    height=meta.height,
                )

            logger.info(f"Starting video processing: {in_path.name} (Stride={frame_stride})")

            for frame_idx, t_sec, frame, is_proc, decode_ms in reader.stream_frames(stride=frame_stride):
                if max_frames is not None and total_read >= max_frames:
                    break

                total_read += 1
                total_decode_sec += (decode_ms / 1000.0)

                frame_rec = FrameRecord(
                    frame_index=frame_idx,
                    timestamp_sec=t_sec,
                    is_processed=is_proc,
                    decode_ms=decode_ms,
                )

                if is_proc:
                    processed_count += 1

                    # 1. Detector Inference
                    t_det0 = time.perf_counter()
                    det_res = self.detector.predict(
                        image=frame,
                        conf_threshold=conf_threshold,
                        iou_threshold=iou_threshold,
                        imgsz=imgsz,
                    )
                    det_ms = (time.perf_counter() - t_det0) * 1000.0
                    total_detector_sec += (det_ms / 1000.0)
                    frame_rec.detector_ms = det_ms

                    # Optional Multi-Object Tracking
                    if self.tracker is not None:
                        t_track0 = time.perf_counter()
                        tracking_res = self.tracker.update(
                            detections=det_res.detections,
                            frame_index=frame_idx,
                            timestamp_sec=t_sec,
                        )
                        det_res.detections = tracking_res.to_detections()
                        track_ms = (time.perf_counter() - t_track0) * 1000.0
                        frame_rec.detector_ms += track_ms
                        total_detector_sec += (track_ms / 1000.0)

                    frame_rec.detections = det_res.detections
                    total_detections += len(det_res.detections)

                    # Update class counts
                    for d in det_res.detections:
                        class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1

                    # 2. Rendering / Annotation
                    t_rend0 = time.perf_counter()
                    annotated_frame = det_res.draw_annotations(frame)
                    rend_ms = (time.perf_counter() - t_rend0) * 1000.0
                    total_render_sec += (rend_ms / 1000.0)
                    frame_rec.render_ms = rend_ms

                    # 3. Writing
                    if writer is not None:
                        w_ms = writer.write_frame(annotated_frame)
                        total_write_sec += (w_ms / 1000.0)
                        frame_rec.write_ms = w_ms

                    processed_latencies_ms.append(frame_rec.total_frame_ms)

                else:
                    # Skipped frame (stride > 1)
                    skipped_count += 1
                    # In output video, preserve original unannotated frame to maintain playback timing
                    if writer is not None:
                        w_ms = writer.write_frame(frame)
                        total_write_sec += (w_ms / 1000.0)
                        frame_rec.write_ms = w_ms

                frame_records.append(frame_rec)

        finally:
            # Guarantee resource cleanup in all scenarios
            if reader is not None:
                reader.close()
            if writer is not None:
                writer.close()

        wall_clock_sec = time.perf_counter() - pipeline_start
        processing_fps = (total_read / wall_clock_sec) if wall_clock_sec > 0 else 0.0

        # Latency statistics
        if processed_latencies_ms:
            avg_latency = float(np.mean(processed_latencies_ms))
            p50 = float(np.percentile(processed_latencies_ms, 50))
            p90 = float(np.percentile(processed_latencies_ms, 90))
            p95 = float(np.percentile(processed_latencies_ms, 95))
        else:
            avg_latency = p50 = p90 = p95 = 0.0

        model_info = self.detector.get_model_info()

        summary = VideoProcessingSummary(
            source_path=str(in_path.resolve()),
            output_video_path=str(out_video_path.resolve()) if out_video_path else None,
            video_metadata=meta,
            model_name=Path(model_info.get("weights_path", "unknown")).stem,
            weights_path=str(model_info.get("weights_path", "")),
            vocabulary_type=str(model_info.get("vocabulary_type", "unknown")),
            device=str(model_info.get("device", "cpu")),
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            frame_stride=frame_stride,
            model_init_time_sec=model_init_time_sec,
            wall_clock_time_sec=wall_clock_sec,
            total_frames_read=total_read,
            processed_frames_count=processed_count,
            skipped_frames_count=skipped_count,
            total_detections_count=total_detections,
            timing_breakdown_sec={
                "decode": total_decode_sec,
                "detector": total_detector_sec,
                "render": total_render_sec,
                "write": total_write_sec,
            },
            processing_fps=processing_fps,
            average_frame_latency_ms=avg_latency,
            latency_percentiles_ms={"p50": p50, "p90": p90, "p95": p95},
            class_counts=class_counts,
            frame_records=frame_records,
        )

        # Export structured outputs
        stem = in_path.stem
        if save_json:
            json_file = out_dir / f"{stem}_video_summary.json"
            summary.save_json(json_file)
            logger.info(f"Saved video JSON summary: {json_file}")

        if save_csv:
            csv_file = out_dir / f"{stem}_video_detections.csv"
            summary.save_csv(csv_file)
            logger.info(f"Saved video CSV detections: {csv_file}")

        return summary
