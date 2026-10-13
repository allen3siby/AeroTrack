"""AeroTrack Detection Subpackage.

Provides base detector interfaces and YOLOv8 aerial perception engine.
"""

from aerotrack.detection.detector import BaseDetector, Detection, DetectionResult
from aerotrack.detection.yolo_detector import YOLODetector

__all__ = [
    "BaseDetector",
    "Detection",
    "DetectionResult",
    "YOLODetector",
]
