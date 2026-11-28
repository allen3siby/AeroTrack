"""Automated tests for ByteTrack multi-object tracking implementation.

Tests ID persistence, missed detection recovery via second-stage association,
track expiry, tracker reset, frame ordering constraints, and trajectory management.
"""

import pytest

from aerotrack.detection.detector import Detection
from aerotrack.tracking.bytetrack import ByteTracker, associate_boxes, box_iou_xyxy
from aerotrack.tracking.tracker import TrackState


def make_det(
    x1: float, y1: float, w: float, h: float,
    conf: float = 0.85,
    class_id: int = 3,
    class_name: str = "car",
) -> Detection:
    """Helper to create a valid Detection object."""
    return Detection(
        class_id=class_id,
        class_name=class_name,
        confidence=conf,
        bbox_xyxy=[x1, y1, x1 + w, y1 + h],
        bbox_xywh=[x1, y1, w, h],
        bbox_normalized=[0.5, 0.5, 0.1, 0.1],
    )


def test_box_iou():
    box_a = [10.0, 10.0, 50.0, 50.0]  # area = 1600
    box_b = [10.0, 10.0, 50.0, 50.0]  # identical
    assert box_iou_xyxy(box_a, box_b) == pytest.approx(1.0, 1e-4)

    box_c = [100.0, 100.0, 150.0, 150.0]  # disjoint
    assert box_iou_xyxy(box_a, box_c) == 0.0

    box_d = [30.0, 10.0, 70.0, 50.0]  # 50% overlap in x -> inter = 20*40=800, union = 1600+1600-800=2400 -> IoU = 1/3
    assert box_iou_xyxy(box_a, box_d) == pytest.approx(800.0 / 2400.0, 1e-4)


def test_track_id_persistence():
    """An object moving smoothly across consecutive frames must maintain the exact same track_id."""
    tracker = ByteTracker(track_thresh=0.5, match_thresh=0.5)

    # Frame 0: Initial detection
    det0 = make_det(100.0, 100.0, 50.0, 50.0, conf=0.9)
    res0 = tracker.update([det0], frame_index=0, timestamp_sec=0.0)
    assert len(res0.active_tracks) == 1
    track_id = res0.active_tracks[0].track_id
    assert track_id == 1

    # Frame 1: Object moves slightly (dx=4, dy=2)
    det1 = make_det(104.0, 102.0, 50.0, 50.0, conf=0.88)
    res1 = tracker.update([det1], frame_index=1, timestamp_sec=0.033)
    assert len(res1.active_tracks) == 1
    assert res1.active_tracks[0].track_id == track_id  # ID persisted!
    assert res1.active_tracks[0].hits == 2

    # Frame 2: Object continues motion
    det2 = make_det(108.0, 104.0, 50.0, 50.0, conf=0.85)
    res2 = tracker.update([det2], frame_index=2, timestamp_sec=0.067)
    assert len(res2.active_tracks) == 1
    assert res2.active_tracks[0].track_id == track_id  # ID persisted!
    assert res2.active_tracks[0].hits == 3


def test_missed_detections_recovery():
    """Test that a track missed for a frame is recovered when a low-confidence detection appears."""
    tracker = ByteTracker(
        track_thresh=0.5,
        new_track_thresh=0.6,
        low_conf_thresh=0.2,
        match_thresh=0.4,
        track_buffer=5,
    )

    # Frame 0: High-confidence detection initializes track
    det0 = make_det(200.0, 200.0, 60.0, 60.0, conf=0.92)
    res0 = tracker.update([det0], frame_index=0, timestamp_sec=0.0)
    initial_id = res0.active_tracks[0].track_id
    assert initial_id == 1

    # Frame 1: Target is occluded (no detections in frame)
    res1 = tracker.update([], frame_index=1, timestamp_sec=0.033)
    assert len(res1.active_tracks) == 0
    assert len(res1.lost_tracks) == 1
    assert res1.lost_tracks[0].track_id == initial_id
    assert res1.lost_tracks[0].state == TrackState.Lost

    # Frame 2: Target re-emerges with degraded, low confidence (0.35 < track_thresh=0.5)
    # ByteTrack stage 2 must recover this without creating a new ID!
    det2_low = make_det(202.0, 202.0, 60.0, 60.0, conf=0.35)
    res2 = tracker.update([det2_low], frame_index=2, timestamp_sec=0.067)
    assert len(res2.active_tracks) == 1
    recovered_track = res2.active_tracks[0]
    assert recovered_track.track_id == initial_id  # Recovered with same ID!
    assert recovered_track.state == TrackState.Tracked
    assert len(res2.lost_tracks) == 0


def test_track_expiry():
    """A track remaining lost for more than track_buffer frames must be permanently removed."""
    track_buffer = 3
    tracker = ByteTracker(track_thresh=0.5, track_buffer=track_buffer)

    # Frame 0: Track initialized
    det0 = make_det(50.0, 50.0, 40.0, 40.0, conf=0.9)
    tracker.update([det0], frame_index=0, timestamp_sec=0.0)

    # Miss frames 1, 2, 3 (lost but not yet expired)
    for f in range(1, 4):
        res = tracker.update([], frame_index=f, timestamp_sec=f * 0.033)
        assert len(res.active_tracks) == 0
        assert len(res.lost_tracks) == 1

    # Frame 4: time_since_update becomes 4 > track_buffer (3) -> track removed!
    res4 = tracker.update([], frame_index=4, timestamp_sec=4 * 0.033)
    assert len(res4.active_tracks) == 0
    assert len(res4.lost_tracks) == 0
    assert len(res4.removed_tracks) == 1
    assert res4.removed_tracks[0].track_id == 1
    assert res4.removed_tracks[0].state == TrackState.Removed


def test_tracker_reset():
    """reset() must clear all active/lost tracks, reset IDs to 1, and reset frame markers."""
    tracker = ByteTracker()

    # Track two objects
    det_a = make_det(10.0, 10.0, 30.0, 30.0, conf=0.85)
    det_b = make_det(200.0, 200.0, 40.0, 40.0, conf=0.85)
    tracker.update([det_a, det_b], frame_index=0, timestamp_sec=0.0)
    assert tracker.next_id == 3

    # Reset
    tracker.reset()
    assert tracker.next_id == 1
    assert len(tracker.active_tracks) == 0
    assert len(tracker.lost_tracks) == 0
    assert tracker.last_frame_index is None

    # New video begins at frame 0
    new_det = make_det(50.0, 50.0, 40.0, 40.0, conf=0.85)
    res = tracker.update([new_det], frame_index=0, timestamp_sec=0.0)
    assert len(res.active_tracks) == 1
    assert res.active_tracks[0].track_id == 1  # Reset to 1


def test_frame_ordering_validation():
    """Tracker must reject non-increasing or out-of-order frame indices."""
    tracker = ByteTracker()
    det = make_det(10.0, 10.0, 30.0, 30.0, conf=0.8)

    tracker.update([det], frame_index=5, timestamp_sec=0.16)

    # Frame 4 (out of order, smaller than 5) must raise ValueError
    with pytest.raises(ValueError, match="Frame ordering violation"):
        tracker.update([det], frame_index=4, timestamp_sec=0.13)

    # Repeated frame index 5 must also raise ValueError
    with pytest.raises(ValueError, match="Frame ordering violation"):
        tracker.update([det], frame_index=5, timestamp_sec=0.16)


def test_trajectory_recording_and_bounds():
    """TrackedObject must record centroid trajectory history and respect max_history limit."""
    max_hist = 5
    tracker = ByteTracker(max_history=max_hist)

    for i in range(10):
        # Center moves from (125, 125) rightwards
        det = make_det(100.0 + i * 10, 100.0, 50.0, 50.0, conf=0.9)
        res = tracker.update([det], frame_index=i, timestamp_sec=i * 0.033)

    track = res.active_tracks[0]
    # Check bounded history length
    assert len(track.trajectory) <= max_hist
    assert len(track.trajectory_timestamps) <= max_hist
    assert len(track.frame_indices) <= max_hist

    # Latest centroid matches frame 9 detection: left=190, w=50 -> cx=215, cy=125
    last_cx, last_cy = track.trajectory[-1]
    assert last_cx == pytest.approx(215.0, 0.1)
    assert last_cy == pytest.approx(125.0, 0.1)


def test_class_isolation_in_tracking():
    """Tracks of different classes must never associate even if bounding boxes overlap completely."""
    tracker = ByteTracker(track_thresh=0.5, match_thresh=0.5)

    # Frame 0: Pedestrian at (100, 100)
    ped = make_det(100.0, 100.0, 40.0, 40.0, conf=0.9, class_id=0, class_name="pedestrian")
    tracker.update([ped], frame_index=0, timestamp_sec=0.0)

    # Frame 1: A car appears at exactly the same coordinates (100, 100)
    car = make_det(100.0, 100.0, 40.0, 40.0, conf=0.9, class_id=3, class_name="car")
    res1 = tracker.update([car], frame_index=1, timestamp_sec=0.033)

    # The car must NOT adopt the pedestrian's track ID
    assert len(res1.active_tracks) == 1
    new_track = res1.active_tracks[0]
    assert new_track.class_name == "car"
    assert new_track.track_id == 2  # New ID created, pedestrian track lost


def test_empty_frames_handling():
    """Tracker must safely process sequences of empty frames without errors."""
    tracker = ByteTracker(track_thresh=0.5, track_buffer=5)

    # Initial frame has 0 detections
    res0 = tracker.update([], frame_index=0, timestamp_sec=0.0)
    assert len(res0.active_tracks) == 0
    assert len(res0.lost_tracks) == 0

    # Frame 1 has 1 detection
    det = make_det(100.0, 100.0, 50.0, 50.0, conf=0.85)
    res1 = tracker.update([det], frame_index=1, timestamp_sec=0.033)
    assert len(res1.active_tracks) == 1

    # Frames 2 and 3 are empty -> track transitions to lost
    res2 = tracker.update([], frame_index=2, timestamp_sec=0.067)
    assert len(res2.active_tracks) == 0
    assert len(res2.lost_tracks) == 1

    res3 = tracker.update([], frame_index=3, timestamp_sec=0.100)
    assert len(res3.active_tracks) == 0
    assert len(res3.lost_tracks) == 1


def test_tracker_from_config():
    """Verify loading ByteTracker hyperparameters from config dictionary and YAML."""
    from aerotrack.config import load_config

    cfg = load_config("configs/tracking.yaml")
    tracker = ByteTracker.from_config(cfg)
    assert tracker.track_thresh == 0.5
    assert tracker.low_conf_thresh == 0.1
    assert tracker.new_track_thresh == 0.6
    assert tracker.track_buffer == 30


def test_trajectory_rendering_in_annotations():
    """Verify that draw_annotations draws bounding boxes, labels, and motion trajectory lines."""
    import numpy as np
    from aerotrack.detection.detector import DetectionResult

    img = np.zeros((200, 200, 3), dtype=np.uint8)

    det = make_det(50.0, 50.0, 40.0, 40.0, conf=0.9, class_id=3, class_name="car")
    det.track_id = 7
    det.trajectory = [(70.0, 70.0), (75.0, 72.0), (80.0, 75.0)]

    result = DetectionResult(
        source_path=None,
        image_height=200,
        image_width=200,
        model_name="yolov8n",
        weights_path="weights/yolov8n.pt",
        vocabulary_type="visdrone10",
        device="cpu",
        detections=[det],
    )

    annotated = result.draw_annotations(img, draw_trajectories=True, show_labels=True)
    assert annotated.shape == (200, 200, 3)
    # The canvas should no longer be completely black
    assert annotated.sum() > 0


def test_csv_export_includes_track_id(tmp_path):
    """Verify that DetectionResult.save_csv includes track_id column in export."""
    from pathlib import Path
    from aerotrack.detection.detector import DetectionResult

    det = make_det(10.0, 20.0, 30.0, 40.0, conf=0.9)
    det.track_id = 42

    result = DetectionResult(
        source_path="frame_001.jpg",
        image_height=100,
        image_width=100,
        model_name="yolov8n",
        weights_path="weights/yolov8n.pt",
        vocabulary_type="coco80",
        device="cpu",
        detections=[det],
    )

    csv_path = Path(tmp_path) / "test_tracks.csv"
    result.save_csv(csv_path)

    csv_text = csv_path.read_text(encoding="utf-8")
    lines = [l.strip() for l in csv_text.splitlines() if l.strip()]
    assert "track_id" in lines[0]
    assert "42" in lines[1]

