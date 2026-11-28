"""AeroTrack Multi-Object Tracking (MOT) Subpackage.

Provides multi-object tracking architectures for aerial robotics,
including ByteTrack two-stage association and trajectory management.
"""

from aerotrack.tracking.bytetrack import ByteTracker, associate_boxes, box_iou_xyxy
from aerotrack.tracking.tracker import (
    BaseTracker,
    TrackedObject,
    TrackingResult,
    TrackState,
)

__all__ = [
    "TrackState",
    "TrackedObject",
    "TrackingResult",
    "BaseTracker",
    "ByteTracker",
    "associate_boxes",
    "box_iou_xyxy",
]
