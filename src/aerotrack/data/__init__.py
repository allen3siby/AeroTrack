"""AeroTrack Data Subpackage.

Handles dataset validation, class mapping, annotation conversion,
and dataset statistics for aerial imagery benchmarks.
"""

from aerotrack.data.class_mapping import (
    COCO_CLASSES,
    VISDRONE_DET_CLASSES,
    VISDRONE_RAW_CLASSES,
    detect_model_vocabulary,
    raw_to_yolo_class_id,
    validate_vocabulary_compatibility,
)

__all__ = [
    "COCO_CLASSES",
    "VISDRONE_DET_CLASSES",
    "VISDRONE_RAW_CLASSES",
    "detect_model_vocabulary",
    "raw_to_yolo_class_id",
    "validate_vocabulary_compatibility",
]
