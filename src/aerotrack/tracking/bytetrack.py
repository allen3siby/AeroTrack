"""ByteTrack multi-object tracking implementation for AeroTrack.

Implements two-stage association to recover occluded and blurred aerial targets
without introducing false-positive tracks.
Ref: "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from aerotrack.detection.detector import Detection
from aerotrack.tracking.tracker import BaseTracker, TrackedObject, TrackingResult, TrackState
from aerotrack.utils.logging_utils import get_logger

logger = get_logger("tracking.bytetrack")


def box_iou_xyxy(box1: list[float], box2: list[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] bounding boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    union = area1 + area2 - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def associate_boxes(
    tracks: list[TrackedObject],
    detections: list[Detection],
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Associate tracks with detections using maximum IoU greedy bipartite matching.

    Args:
        tracks: List of candidate TrackedObject instances.
        detections: List of candidate Detection instances.
        iou_threshold: Minimum IoU required to form an association.

    Returns:
        tuple: (matches, unmatched_track_indices, unmatched_detection_indices)
               where matches is a list of (track_idx, detection_idx) pairs.
    """
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    num_tracks = len(tracks)
    num_dets = len(detections)

    # Compute IoU matrix
    iou_matrix = np.zeros((num_tracks, num_dets), dtype=np.float32)
    for t_idx, track in enumerate(tracks):
        pred_box = track.predict_next_box()
        for d_idx, det in enumerate(detections):
            # Class constraint: Only match targets of the identical class
            if track.class_id != det.class_id:
                iou_matrix[t_idx, d_idx] = 0.0
            else:
                iou_matrix[t_idx, d_idx] = box_iou_xyxy(pred_box, det.bbox_xyxy)

    # Greedy bipartite matching in descending order of IoU
    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    # Extract all candidate pairs with IoU >= threshold
    candidates = []
    for t_idx in range(num_tracks):
        for d_idx in range(num_dets):
            iou_val = float(iou_matrix[t_idx, d_idx])
            if iou_val >= iou_threshold:
                candidates.append((iou_val, t_idx, d_idx))

    # Sort candidates descending by IoU
    candidates.sort(key=lambda x: x[0], reverse=True)

    for iou_val, t_idx, d_idx in candidates:
        if t_idx not in matched_tracks and d_idx not in matched_dets:
            matches.append((t_idx, d_idx))
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

    unmatched_tracks = [i for i in range(num_tracks) if i not in matched_tracks]
    unmatched_dets = [j for j in range(num_dets) if j not in matched_dets]

    return matches, unmatched_tracks, unmatched_dets


class ByteTracker(BaseTracker):
    """ByteTrack: Multi-Object Tracking by Associating Every Detection Box.

    Uses a two-stage association strategy:
    1. First stage: Associates high-confidence detections with active/lost tracks.
    2. Second stage: Associates remaining low-confidence detections with unmatched tracks,
       recovering occluded/blurred targets while preventing false-positive track initiations.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        new_track_thresh: float = 0.6,
        low_conf_thresh: float = 0.1,
        match_thresh: float = 0.5,
        track_buffer: int = 30,
        max_history: int = 100,
    ) -> None:
        """Initialize ByteTracker.

        Args:
            track_thresh: Confidence threshold for high-confidence detections (first stage).
            new_track_thresh: Minimum confidence required to initialize a new track.
            low_conf_thresh: Minimum confidence required for second-stage recovery.
            match_thresh: Minimum IoU required to confirm association.
            track_buffer: Maximum frames to preserve lost tracks before expiry removal.
            max_history: Maximum trajectory centroid history per track.
        """
        self.track_thresh = track_thresh
        self.new_track_thresh = new_track_thresh
        self.low_conf_thresh = low_conf_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.max_history = max_history

        self.next_id: int = 1
        self.active_tracks: list[TrackedObject] = []
        self.lost_tracks: list[TrackedObject] = []
        self.last_frame_index: int | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ByteTracker:
        """Instantiate ByteTracker from a configuration dictionary or tracking.yaml structure.

        Args:
            cfg: Dictionary containing tracking configuration.
        """
        tracker_cfg = cfg.get("tracker", {})
        bt_cfg = tracker_cfg.get("bytetrack", tracker_cfg)

        vis_cfg = cfg.get("visualization", {})
        traj_len = int(vis_cfg.get("trajectory_length", 100))

        return cls(
            track_thresh=float(bt_cfg.get("track_high_thresh", bt_cfg.get("track_thresh", 0.5))),
            new_track_thresh=float(bt_cfg.get("new_track_thresh", 0.6)),
            low_conf_thresh=float(bt_cfg.get("track_low_thresh", bt_cfg.get("low_conf_thresh", 0.1))),
            match_thresh=float(bt_cfg.get("match_thresh", 0.5)),
            track_buffer=int(bt_cfg.get("track_buffer", 30)),
            max_history=traj_len,
        )

    def reset(self) -> None:
        """Clear all active/lost tracks and reset ID counter and temporal markers."""
        self.next_id = 1
        self.active_tracks.clear()
        self.lost_tracks.clear()
        self.last_frame_index = None
        logger.info("Reset ByteTracker state: cleared all tracks and reset ID counter to 1")

    def update(
        self,
        detections: list[Detection],
        frame_index: int,
        timestamp_sec: float,
    ) -> TrackingResult:
        """Update tracker with detections from a new video frame.

        Args:
            detections: List of candidate Detection instances.
            frame_index: Current 0-based frame index.
            timestamp_sec: Frame timestamp in seconds.

        Returns:
            TrackingResult: Structured tracking output containing active tracks.

        Raises:
            ValueError: If frame_index is out-of-order (non-strictly increasing).
        """
        t0 = time.perf_counter()

        # Enforce strict sequential frame ordering
        if self.last_frame_index is not None and frame_index <= self.last_frame_index:
            raise ValueError(
                f"Frame ordering violation: frame_index {frame_index} <= previous frame_index {self.last_frame_index}. "
                "Tracker requires strictly sequential frame streams."
            )
        self.last_frame_index = frame_index

        # Partition detections into high-score and low-score buckets
        det_high: list[Detection] = []
        det_low: list[Detection] = []

        for d in detections:
            if d.confidence >= self.track_thresh:
                det_high.append(d)
            elif d.confidence >= self.low_conf_thresh:
                det_low.append(d)

        # Pool candidate tracks: active tracks + lost tracks
        track_pool = self.active_tracks + self.lost_tracks

        # -------------------------------------------------------------
        # STAGE 1: Associate high-score detections with candidate tracks
        # -------------------------------------------------------------
        matches_1, unmatched_tracks_1_idx, unmatched_dets_1_idx = associate_boxes(
            tracks=track_pool,
            detections=det_high,
            iou_threshold=self.match_thresh,
        )

        matched_tracks_1: list[TrackedObject] = []
        for t_idx, d_idx in matches_1:
            track = track_pool[t_idx]
            det = det_high[d_idx]
            track.update(detection=det, frame_index=frame_index, timestamp_sec=timestamp_sec)
            matched_tracks_1.append(track)

        unmatched_tracks_1 = [track_pool[i] for i in unmatched_tracks_1_idx]
        unmatched_dets_1 = [det_high[j] for j in unmatched_dets_1_idx]

        # -------------------------------------------------------------
        # STAGE 2: Associate low-score detections with remaining tracks
        # -------------------------------------------------------------
        matches_2, unmatched_tracks_2_idx, _ = associate_boxes(
            tracks=unmatched_tracks_1,
            detections=det_low,
            iou_threshold=self.match_thresh,
        )

        matched_tracks_2: list[TrackedObject] = []
        for t_idx, d_idx in matches_2:
            track = unmatched_tracks_1[t_idx]
            det = det_low[d_idx]
            track.update(detection=det, frame_index=frame_index, timestamp_sec=timestamp_sec)
            matched_tracks_2.append(track)

        # -------------------------------------------------------------
        # STAGE 3: Initialize new tracks from unmatched high-score boxes
        # -------------------------------------------------------------
        new_tracks: list[TrackedObject] = []
        for det in unmatched_dets_1:
            if det.confidence >= self.new_track_thresh:
                new_track = TrackedObject(
                    track_id=self.next_id,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    bbox_xyxy=list(det.bbox_xyxy),
                    bbox_xywh=list(det.bbox_xywh),
                    bbox_normalized=list(det.bbox_normalized),
                    state=TrackState.Tracked,
                    trajectory=[((det.bbox_xyxy[0] + det.bbox_xyxy[2]) / 2.0, (det.bbox_xyxy[1] + det.bbox_xyxy[3]) / 2.0)],
                    trajectory_timestamps=[timestamp_sec],
                    frame_indices=[frame_index],
                    age=1,
                    time_since_update=0,
                    hits=1,
                    max_history=self.max_history,
                )
                self.next_id += 1
                new_tracks.append(new_track)

        # -------------------------------------------------------------
        # STAGE 4: Update lost and removed tracks
        # -------------------------------------------------------------
        still_unmatched_tracks = [unmatched_tracks_1[i] for i in unmatched_tracks_2_idx]
        current_lost: list[TrackedObject] = []
        current_removed: list[TrackedObject] = []

        for track in still_unmatched_tracks:
            track.mark_missed()
            if track.time_since_update > self.track_buffer:
                track.mark_removed()
                current_removed.append(track)
            else:
                current_lost.append(track)

        # Reconstruct updated active and lost track sets
        self.active_tracks = matched_tracks_1 + matched_tracks_2 + new_tracks
        self.lost_tracks = current_lost

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return TrackingResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            active_tracks=list(self.active_tracks),
            lost_tracks=list(self.lost_tracks),
            removed_tracks=current_removed,
            tracking_time_ms=elapsed_ms,
        )
