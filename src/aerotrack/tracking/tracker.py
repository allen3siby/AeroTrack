"""Core tracking state schemas, tracked object representations, and tracker interfaces for AeroTrack.

Defines TrackState, TrackedObject (with centroid trajectory recording and state transitions),
and TrackingResult.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from aerotrack.detection.detector import Detection


class TrackState(Enum):
    """Lifecycle state of an individual object track."""

    New = 1
    Tracked = 2
    Lost = 3
    Removed = 4


@dataclass
class TrackedObject:
    """A persistent multi-object tracking target with motion history and lifetime stats."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]          # [x1, y1, x2, y2]
    bbox_xywh: list[float]          # [x, y, w, h]
    bbox_normalized: list[float]    # [cx, cy, w, h] in [0, 1]
    state: TrackState = TrackState.New
    trajectory: list[tuple[float, float]] = field(default_factory=list) # Centroid history (cx, cy)
    trajectory_timestamps: list[float] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)
    age: int = 1                    # Total frames since initialization
    time_since_update: int = 0      # Frames since last matched detection
    hits: int = 1                   # Total detection matches
    max_history: int = 100          # Bounded history to prevent memory leak

    def __post_init__(self) -> None:
        if not self.trajectory:
            cx, cy = self.centroid
            self.trajectory.append((cx, cy))

    @property
    def centroid(self) -> tuple[float, float]:
        """Compute current bounding box centroid (cx, cy) in pixels."""
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def predict_next_box(self) -> list[float]:
        """Predict expected bounding box in next frame using velocity projection."""
        x1, y1, x2, y2 = self.bbox_xyxy
        w = x2 - x1
        h = y2 - y1

        if len(self.trajectory) >= 2:
            (prev_cx, prev_cy) = self.trajectory[-2]
            (curr_cx, curr_cy) = self.trajectory[-1]
            vx = curr_cx - prev_cx
            vy = curr_cy - prev_cy
            pred_cx = curr_cx + vx
            pred_cy = curr_cy + vy
            return [pred_cx - w / 2.0, pred_cy - h / 2.0, pred_cx + w / 2.0, pred_cy + h / 2.0]

        return [x1, y1, x2, y2]

    def update(self, detection: Detection, frame_index: int, timestamp_sec: float) -> None:
        """Update track with a newly matched detection."""
        self.confidence = float(detection.confidence)
        self.bbox_xyxy = [float(v) for v in detection.bbox_xyxy]
        self.bbox_xywh = [float(v) for v in detection.bbox_xywh]
        self.bbox_normalized = [float(v) for v in detection.bbox_normalized]
        self.state = TrackState.Tracked
        self.time_since_update = 0
        self.hits += 1
        self.age += 1

        cx, cy = self.centroid
        self.trajectory.append((cx, cy))
        self.trajectory_timestamps.append(timestamp_sec)
        self.frame_indices.append(frame_index)

        # Enforce bounded memory
        if len(self.trajectory) > self.max_history:
            self.trajectory.pop(0)
        if len(self.trajectory_timestamps) > self.max_history:
            self.trajectory_timestamps.pop(0)
        if len(self.frame_indices) > self.max_history:
            self.frame_indices.pop(0)

    def mark_missed(self) -> None:
        """Mark track as missed during a frame without detection match."""
        self.state = TrackState.Lost
        self.time_since_update += 1
        self.age += 1

    def mark_removed(self) -> None:
        """Mark track as expired and removed from active tracking."""
        self.state = TrackState.Removed

    def to_detection(self) -> Detection:
        """Convert tracked object into a standard Detection instance with track_id and trajectory set."""
        return Detection(
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence,
            bbox_xyxy=list(self.bbox_xyxy),
            bbox_xywh=list(self.bbox_xywh),
            bbox_normalized=list(self.bbox_normalized),
            track_id=self.track_id,
            trajectory=list(self.trajectory),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert tracked object to dictionary."""
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "state": self.state.name,
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "bbox_xywh": [round(float(v), 2) for v in self.bbox_xywh],
            "bbox_normalized": [round(float(v), 4) for v in self.bbox_normalized],
            "hits": self.hits,
            "age": self.age,
            "time_since_update": self.time_since_update,
            "trajectory_points_count": len(self.trajectory),
            "trajectory": [[round(x, 2), round(y, 2)] for (x, y) in self.trajectory],
        }


@dataclass
class TrackingResult:
    """Frame-level tracking output container."""

    frame_index: int
    timestamp_sec: float
    active_tracks: list[TrackedObject] = field(default_factory=list)
    lost_tracks: list[TrackedObject] = field(default_factory=list)
    removed_tracks: list[TrackedObject] = field(default_factory=list)
    tracking_time_ms: float = 0.0

    @property
    def count(self) -> int:
        """Number of active tracks in this frame."""
        return len(self.active_tracks)

    def to_detections(self) -> list[Detection]:
        """Convert all active tracks into Detection objects carrying track_id."""
        return [t.to_detection() for t in self.active_tracks]

    def to_dict(self) -> dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "active_track_count": self.count,
            "lost_track_count": len(self.lost_tracks),
            "removed_track_count": len(self.removed_tracks),
            "tracking_time_ms": round(self.tracking_time_ms, 2),
            "active_tracks": [t.to_dict() for t in self.active_tracks],
        }


class BaseTracker(ABC):
    """Abstract Base Class for multi-object tracking engines."""

    @abstractmethod
    def update(
        self,
        detections: list[Detection],
        frame_index: int,
        timestamp_sec: float,
    ) -> TrackingResult:
        """Update tracker state with a new frame's detections."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal tracker state and ID counters between video sequences."""
        pass
