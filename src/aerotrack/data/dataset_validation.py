"""VisDrone aerial dataset validation utilities for AeroTrack.

Validates image-annotation pairs, parses raw VisDrone annotations,
checks coordinate boundaries, and detects data corruption or missing files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aerotrack.data.class_mapping import VISDRONE_RAW_CLASSES
from aerotrack.utils.logging_utils import get_logger

logger = get_logger("data.validation")


@dataclass
class AnnotationError:
    """Detailed error record for an invalid annotation line."""

    file_path: str
    line_number: int
    line_content: str
    error_message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "line_number": self.line_number,
            "line_content": self.line_content,
            "error_message": self.error_message,
        }


@dataclass
class ValidationSummary:
    """Comprehensive validation report for a dataset split."""

    split_name: str
    total_images: int
    total_annotations: int
    valid_pairs: int
    missing_annotations: int
    missing_images: int
    corrupted_images: int
    total_objects: int
    ignored_regions_count: int
    errors: list[AnnotationError] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Returns True if there are zero missing/corrupted files and no format errors."""
        return (
            self.missing_annotations == 0
            and self.missing_images == 0
            and self.corrupted_images == 0
            and len(self.errors) == 0
            and self.valid_pairs > 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_name": self.split_name,
            "is_valid": self.is_valid,
            "total_images": self.total_images,
            "total_annotations": self.total_annotations,
            "valid_pairs": self.valid_pairs,
            "missing_annotations": self.missing_annotations,
            "missing_images": self.missing_images,
            "corrupted_images": self.corrupted_images,
            "total_objects": self.total_objects,
            "ignored_regions_count": self.ignored_regions_count,
            "error_count": len(self.errors),
            "errors": [e.to_dict() for e in self.errors[:50]],  # Cap error list in dict
            "warnings": self.warnings[:50],
        }


def parse_visdrone_line(line: str) -> dict[str, Any]:
    """Parse a single raw VisDrone annotation line.

    VisDrone format:
    <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>

    Args:
        line: Raw comma-separated string line.

    Returns:
        dict: Parsed fields with integer/float conversions.

    Raises:
        ValueError: If line cannot be split into at least 8 fields or contains non-numeric data.
    """
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 8:
        # Some formats use spaces or tabs
        parts = [p.strip() for p in line.strip().split()]
        if len(parts) < 8:
            raise ValueError(f"Expected at least 8 comma-separated fields, got {len(parts)}: '{line.strip()}'")

    try:
        bbox_left = float(parts[0])
        bbox_top = float(parts[1])
        bbox_width = float(parts[2])
        bbox_height = float(parts[3])
        score = float(parts[4])
        category = int(parts[5])
        truncation = int(float(parts[6]))
        occlusion = int(float(parts[7]))
    except ValueError as e:
        raise ValueError(f"Non-numeric field in annotation line: '{line.strip()}'") from e

    return {
        "bbox_left": bbox_left,
        "bbox_top": bbox_top,
        "bbox_width": bbox_width,
        "bbox_height": bbox_height,
        "score": score,
        "category": category,
        "truncation": truncation,
        "occlusion": occlusion,
    }


def validate_annotation_line(
    line: str,
    img_width: int,
    img_height: int,
    file_path: str = "",
    line_number: int = 1,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Validate a parsed VisDrone annotation line against image dimensions and category bounds.

    Returns:
        tuple: (is_valid, error_message_or_None, parsed_data_dict_or_None)
    """
    try:
        data = parse_visdrone_line(line)
    except ValueError as e:
        return False, str(e), None

    # Geometry checks
    left, top, w, h = data["bbox_left"], data["bbox_top"], data["bbox_width"], data["bbox_height"]

    if w <= 0 or h <= 0:
        return False, f"Non-positive dimensions (w={w}, h={h})", data

    if left < 0 or top < 0:
        return False, f"Negative coordinates (left={left}, top={top})", data

    # Boundary check with 5% tolerance for annotation drift
    if left > img_width or top > img_height:
        return False, f"Bounding box origin ({left}, {top}) outside image size ({img_width}x{img_height})", data

    # Category validity check
    cat = data["category"]
    if cat not in VISDRONE_RAW_CLASSES:
        return False, f"Invalid category ID {cat}. Must be in {list(VISDRONE_RAW_CLASSES.keys())}", data

    return True, None, data


def get_image_dimensions(image_path: str | Path) -> tuple[int, int]:
    """Retrieve image dimensions (width, height) safely.

    Uses OpenCV if available, falling back to PIL.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        import cv2
        img = cv2.imread(str(path))
        if img is not None:
            return img.shape[1], img.shape[0]
    except Exception:
        pass

    try:
        from PIL import Image
        with Image.open(path) as img:
            return img.size[0], img.size[1]
    except Exception as e:
        raise ValueError(f"Could not read image dimensions for {path}: {e}") from e


def validate_visdrone_split(
    images_dir: str | Path,
    annotations_dir: str | Path,
    split_name: str = "custom",
    max_samples: int | None = None,
) -> ValidationSummary:
    """Validate a complete VisDrone image/annotation directory pair.

    Args:
        images_dir: Directory containing aerial images (.jpg, .png).
        annotations_dir: Directory containing raw VisDrone text annotations (.txt).
        split_name: Name of the split (e.g. 'train', 'val', 'test-dev').
        max_samples: Optional limit on number of pairs to inspect.

    Returns:
        ValidationSummary: Full validation report.
    """
    img_dir = Path(images_dir)
    ann_dir = Path(annotations_dir)

    valid_img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted([f for f in img_dir.glob("*") if f.suffix.lower() in valid_img_exts])
    if max_samples is not None:
        images = images[:max_samples]

    summary = ValidationSummary(
        split_name=split_name,
        total_images=len(images),
        total_annotations=0,
        valid_pairs=0,
        missing_annotations=0,
        missing_images=0,
        corrupted_images=0,
        total_objects=0,
        ignored_regions_count=0,
    )

    if not img_dir.is_dir():
        summary.warnings.append(f"Images directory does not exist: {img_dir}")
        return summary

    if not ann_dir.is_dir():
        summary.warnings.append(f"Annotations directory does not exist: {ann_dir}")
        return summary

    for img_path in images:
        # Check corresponding annotation
        ann_path = ann_dir / f"{img_path.stem}.txt"
        if not ann_path.is_file():
            summary.missing_annotations += 1
            summary.warnings.append(f"Missing annotation file for image: {img_path.name}")
            continue

        try:
            w, h = get_image_dimensions(img_path)
        except Exception as e:
            summary.corrupted_images += 1
            summary.errors.append(
                AnnotationError(
                    file_path=str(img_path),
                    line_number=0,
                    line_content="",
                    error_message=f"Corrupt image file: {e}",
                )
            )
            continue

        summary.total_annotations += 1
        has_pair_error = False

        try:
            with open(ann_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except Exception as e:
            summary.errors.append(
                AnnotationError(
                    file_path=str(ann_path),
                    line_number=0,
                    line_content="",
                    error_message=f"Could not read annotation file: {e}",
                )
            )
            continue

        for line_idx, line in enumerate(lines, start=1):
            line_str = line.strip()
            if not line_str:
                continue

            is_valid_line, err_msg, data = validate_annotation_line(
                line=line_str,
                img_width=w,
                img_height=h,
                file_path=str(ann_path),
                line_number=line_idx,
            )

            if not is_valid_line:
                has_pair_error = True
                summary.errors.append(
                    AnnotationError(
                        file_path=str(ann_path),
                        line_number=line_idx,
                        line_content=line_str,
                        error_message=err_msg or "Unknown error",
                    )
                )
            elif data is not None:
                summary.total_objects += 1
                if data["category"] == 0:
                    summary.ignored_regions_count += 1

        if not has_pair_error:
            summary.valid_pairs += 1

    return summary
