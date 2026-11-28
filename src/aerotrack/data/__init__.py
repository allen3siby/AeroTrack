"""AeroTrack Data Subpackage.

Handles dataset validation, class mapping, annotation conversion,
and dataset statistics for aerial imagery benchmarks.
"""

from aerotrack.data.annotation_conversion import (
    convert_visdrone_annotation_file,
    convert_visdrone_split,
    raw_visdrone_to_yolo_line,
    yolo_to_visdrone_line,
)
from aerotrack.data.class_mapping import (
    COCO_CLASSES,
    VISDRONE_DET_CLASSES,
    VISDRONE_RAW_CLASSES,
    detect_model_vocabulary,
    raw_to_yolo_class_id,
    validate_vocabulary_compatibility,
    yolo_to_raw_class_id,
)
from aerotrack.data.dataset_statistics import (
    DatasetStatistics,
    compute_dataset_statistics,
)
from aerotrack.data.dataset_validation import (
    AnnotationError,
    ValidationSummary,
    get_image_dimensions,
    parse_visdrone_line,
    validate_annotation_line,
    validate_visdrone_split,
)

__all__ = [
    "COCO_CLASSES",
    "VISDRONE_DET_CLASSES",
    "VISDRONE_RAW_CLASSES",
    "detect_model_vocabulary",
    "raw_to_yolo_class_id",
    "yolo_to_raw_class_id",
    "validate_vocabulary_compatibility",
    "AnnotationError",
    "ValidationSummary",
    "get_image_dimensions",
    "parse_visdrone_line",
    "validate_annotation_line",
    "validate_visdrone_split",
    "raw_visdrone_to_yolo_line",
    "yolo_to_visdrone_line",
    "convert_visdrone_annotation_file",
    "convert_visdrone_split",
    "DatasetStatistics",
    "compute_dataset_statistics",
]
