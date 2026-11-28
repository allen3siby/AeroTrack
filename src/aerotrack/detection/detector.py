"""Detector base interface and structured detection data schemas for AeroTrack.

Defines standardized detection schemas, coordinate validation, bounding box drawing,
and JSON serialization.
"""

from __future__ import annotations

import csv
import json
import math
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Detection:
    """A single object detection prediction with validated bounding box geometry."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]          # [x1, y1, x2, y2] in pixel coordinates
    bbox_xywh: list[float]          # [x, y, w, h] in pixel coordinates
    bbox_normalized: list[float]    # [x_center, y_center, w, h] in [0, 1] relative coordinates
    track_id: int | None = None
    trajectory: list[tuple[float, float]] | None = None

    def __post_init__(self) -> None:
        """Validate bounding box geometry and confidence ranges."""
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Confidence score {self.confidence} must be in [0.0, 1.0].")

        if len(self.bbox_xyxy) != 4:
            raise ValueError(f"bbox_xyxy must contain exactly 4 coordinates, got {len(self.bbox_xyxy)}.")

        x1, y1, x2, y2 = self.bbox_xyxy
        for val in (x1, y1, x2, y2):
            if math.isnan(val) or math.isinf(val):
                raise ValueError(f"Invalid non-finite coordinate in bbox_xyxy: {self.bbox_xyxy}")

        if x1 < 0.0 or y1 < 0.0:
            raise ValueError(f"Bounding box coordinates cannot be negative: {self.bbox_xyxy}")

        if x1 > x2 or y1 > y2:
            raise ValueError(
                f"Invalid bounding box boundaries: x1 ({x1}) > x2 ({x2}) or y1 ({y1}) > y2 ({y2})."
            )

        for norm_val in self.bbox_normalized:
            if not (-1e-4 <= norm_val <= 1.0001):
                raise ValueError(
                    f"Normalized coordinate {norm_val} is outside [0.0, 1.0] range in {self.bbox_normalized}."
                )

    def to_dict(self) -> dict[str, Any]:
        """Convert detection to primitive dictionary."""
        d: dict[str, Any] = {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "bbox_xywh": [round(float(v), 2) for v in self.bbox_xywh],
            "bbox_normalized": [round(float(v), 4) for v in self.bbox_normalized],
        }
        if self.track_id is not None:
            d["track_id"] = self.track_id
        if self.trajectory is not None:
            d["trajectory"] = [[round(x, 2), round(y, 2)] for (x, y) in self.trajectory]
        return d


@dataclass
class DetectionResult:
    """Comprehensive result of detector inference on a single image frame."""

    source_path: str | None
    image_height: int
    image_width: int
    model_name: str
    weights_path: str
    vocabulary_type: str            # "visdrone10", "coco80", or "custom"
    device: str
    preprocess_time_ms: float = 0.0
    inference_time_ms: float = 0.0
    postprocess_time_ms: float = 0.0
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    detections: list[Detection] = field(default_factory=list)

    @property
    def total_latency_ms(self) -> float:
        """Total pipeline inference latency in milliseconds."""
        return self.preprocess_time_ms + self.inference_time_ms + self.postprocess_time_ms

    @property
    def count(self) -> int:
        """Number of detected objects."""
        return len(self.detections)

    def to_dict(self) -> dict[str, Any]:
        """Convert result into a serializable dictionary."""
        return {
            "source_path": self.source_path,
            "image_dimensions": {
                "height": self.image_height,
                "width": self.image_width,
            },
            "model": {
                "name": self.model_name,
                "weights": self.weights_path,
                "vocabulary": self.vocabulary_type,
            },
            "execution": {
                "device": self.device,
                "timestamp_utc": self.timestamp,
                "latency_breakdown_ms": {
                    "preprocess": round(self.preprocess_time_ms, 2),
                    "inference": round(self.inference_time_ms, 2),
                    "postprocess": round(self.postprocess_time_ms, 2),
                    "total": round(self.total_latency_ms, 2),
                },
                "throughput_fps": (
                    round(1000.0 / self.total_latency_ms, 2)
                    if self.total_latency_ms > 0
                    else 0.0
                ),
            },
            "detection_count": self.count,
            "detections": [d.to_dict() for d in self.detections],
        }

    def save_json(self, output_path: str | Path) -> Path:
        """Save structured detection result to a JSON file.

        Args:
            output_path: Target JSON file path.

        Returns:
            Path: Absolute resolved path of the created file.
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    def save_csv(self, output_path: str | Path) -> Path:
        """Export detections to a CSV table."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "image_source", "track_id", "class_id", "class_name", "confidence",
                "x1", "y1", "x2", "y2", "width", "height"
            ])
            for d in self.detections:
                x1, y1, x2, y2 = d.bbox_xyxy
                w, h = x2 - x1, y2 - y1
                writer.writerow([
                    self.source_path or "unknown",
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

    def draw_annotations(
        self,
        image: np.ndarray,
        line_thickness: int = 2,
        show_conf: bool = True,
        show_labels: bool = True,
        draw_trajectories: bool = True,
        trajectory_length: int = 30,
    ) -> np.ndarray:
        """Render labeled bounding boxes and motion trajectories onto an RGB/BGR image array.

        Args:
            image: NumPy image array (H, W, 3).
            line_thickness: Thickness of bounding box borders and trajectory lines.
            show_conf: Whether to display confidence scores.
            show_labels: Whether to display class label text.
            draw_trajectories: Whether to draw historical centroid trajectories.
            trajectory_length: Number of historical centroid points to draw.

        Returns:
            np.ndarray: Annotated copy of the image.
        """
        annotated = image.copy()
        try:
            import cv2
        except ImportError:
            # If OpenCV is not yet present, return unchanged image
            return annotated

        # Dynamic color palette for distinct classes
        def get_color(class_id: int) -> tuple[int, int, int]:
            palette = [
                (0, 165, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
                (255, 0, 255), (255, 255, 0), (0, 128, 255), (255, 128, 0),
                (128, 0, 255), (0, 255, 128),
            ]
            return palette[class_id % len(palette)]

        for d in self.detections:
            x1, y1, x2, y2 = [int(v) for v in d.bbox_xyxy]
            color = get_color(d.class_id)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)

            # Render motion trajectory trail if present
            if draw_trajectories and d.trajectory and len(d.trajectory) > 1:
                trail_pts = d.trajectory[-trajectory_length:]
                for i in range(1, len(trail_pts)):
                    pt_prev = (int(round(trail_pts[i - 1][0])), int(round(trail_pts[i - 1][1])))
                    pt_curr = (int(round(trail_pts[i][0])), int(round(trail_pts[i][1])))
                    cv2.line(annotated, pt_prev, pt_curr, color, max(1, line_thickness))
                # Current centroid marker dot
                head_pt = (int(round(trail_pts[-1][0])), int(round(trail_pts[-1][1])))
                cv2.circle(annotated, head_pt, max(2, line_thickness + 1), color, -1)

            if show_labels:
                label = d.class_name
                if d.track_id is not None:
                    label = f"#{d.track_id} {label}"
                if show_conf:
                    label += f" {d.confidence:.2f}"

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                thickness = 1
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

                # Label background badge
                badge_y1 = max(0, y1 - text_h - 4)
                badge_y2 = y1
                badge_x2 = min(image.shape[1], x1 + text_w + 4)
                cv2.rectangle(annotated, (x1, badge_y1), (badge_x2, badge_y2), color, -1)

                # Label text
                cv2.putText(
                    annotated,
                    label,
                    (x1 + 2, max(text_h, y1 - 2)),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                    lineType=cv2.LINE_AA,
                )

        return annotated


class BaseDetector(ABC):
    """Abstract Base Class for AeroTrack perception models."""

    @abstractmethod
    def load_weights(self, weights_path: str | Path) -> None:
        """Load detector model weights from disk or model registry."""
        pass

    @abstractmethod
    def predict(
        self,
        image: np.ndarray | str | Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        half: bool = False,
    ) -> DetectionResult:
        """Execute inference on a single image and return structured detections."""
        pass

    @abstractmethod
    def get_model_info(self) -> dict[str, Any]:
        """Return architecture parameters, device, and class vocabulary metadata."""
        pass
