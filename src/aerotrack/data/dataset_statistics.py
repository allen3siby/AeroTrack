"""Dataset statistics profiling and distribution analysis for AeroTrack.

Computes class distributions, object density (per-image), bounding box scale breakdowns
(small, medium, large per MS COCO standards), aspect ratio histograms, and occlusion metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from aerotrack.data.class_mapping import VISDRONE_DET_CLASSES, VISDRONE_RAW_CLASSES
from aerotrack.data.dataset_validation import get_image_dimensions, parse_visdrone_line
from aerotrack.utils.logging_utils import get_logger

logger = get_logger("data.statistics")


@dataclass
class DatasetStatistics:
    """Comprehensive statistical profile of an aerial dataset split."""

    split_name: str
    total_images: int
    total_objects: int
    mean_objects_per_image: float
    class_counts: dict[str, int]
    class_percentages: dict[str, float]
    scale_counts: dict[str, int]        # "small" (<32^2), "medium" (32^2..96^2), "large" (>96^2)
    scale_percentages: dict[str, float]
    aspect_ratio_stats: dict[str, float] # mean, std, min, max, median
    occlusion_counts: dict[int, int]    # 0: None, 1: 1-50%, 2: >50%
    truncation_counts: dict[int, int]   # 0: None, 1: Truncated
    empty_images_count: int

    def to_dict(self) -> dict[str, Any]:
        """Convert statistics to primitive dictionary."""
        return {
            "split_name": self.split_name,
            "total_images": self.total_images,
            "total_objects": self.total_objects,
            "mean_objects_per_image": round(self.mean_objects_per_image, 2),
            "empty_images_count": self.empty_images_count,
            "class_distribution": {
                "counts": self.class_counts,
                "percentages": {k: round(v, 2) for k, v in self.class_percentages.items()},
            },
            "scale_distribution": {
                "counts": self.scale_counts,
                "percentages": {k: round(v, 2) for k, v in self.scale_percentages.items()},
            },
            "aspect_ratio_summary": {k: round(v, 3) for k, v in self.aspect_ratio_stats.items()},
            "occlusion_counts": self.occlusion_counts,
            "truncation_counts": self.truncation_counts,
        }

    def save_json(self, output_path: str | Path) -> Path:
        """Export statistical summary to a JSON file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    def summary_table(self) -> str:
        """Format an ASCII summary table for reporting."""
        lines = [
            f"=== DATASET STATISTICS: {self.split_name.upper()} ===",
            f"Total Images:            {self.total_images}",
            f"Total Annotated Objects: {self.total_objects}",
            f"Mean Objects / Image:    {self.mean_objects_per_image:.2f}",
            f"Images with Zero Boxes:  {self.empty_images_count}",
            "",
            "--- Scale Breakdown (COCO Aerial Standard) ---",
            f"  Small (< 32x32 px)     : {self.scale_counts.get('small', 0):>6} ({self.scale_percentages.get('small', 0.0):.1f}%)",
            f"  Medium (32x32 - 96x96) : {self.scale_counts.get('medium', 0):>6} ({self.scale_percentages.get('medium', 0.0):.1f}%)",
            f"  Large (> 96x96 px)     : {self.scale_counts.get('large', 0):>6} ({self.scale_percentages.get('large', 0.0):.1f}%)",
            "",
            "--- Class Distribution ---",
        ]
        for name, cnt in sorted(self.class_counts.items(), key=lambda x: -x[1]):
            pct = self.class_percentages.get(name, 0.0)
            lines.append(f"  {name:<18}: {cnt:>6} ({pct:>5.1f}%)")
        return "\n".join(lines)


def compute_dataset_statistics(
    images_dir: str | Path,
    annotations_dir: str | Path,
    split_name: str = "visdrone",
    max_samples: int | None = None,
) -> DatasetStatistics:
    """Analyze aerial dataset split and compute full statistical breakdown.

    Args:
        images_dir: Directory containing images.
        annotations_dir: Directory containing raw VisDrone annotations.
        split_name: Name identifier for the split.
        max_samples: Optional limit on analyzed files.

    Returns:
        DatasetStatistics: Computed statistical profile.
    """
    img_dir = Path(images_dir)
    ann_dir = Path(annotations_dir)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_files = sorted([f for f in img_dir.glob("*") if f.suffix.lower() in valid_exts])
    if max_samples is not None:
        img_files = img_files[:max_samples]

    total_images = len(img_files)
    total_objects = 0
    empty_images = 0

    class_counts: dict[str, int] = {}
    scale_counts = {"small": 0, "medium": 0, "large": 0}
    aspect_ratios: list[float] = []
    occlusion_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
    truncation_counts: dict[int, int] = {0: 0, 1: 0}

    small_area_thresh = 32.0 * 32.0      # 1024 px^2
    large_area_thresh = 96.0 * 96.0      # 9216 px^2

    for img_path in img_files:
        ann_path = ann_dir / f"{img_path.stem}.txt"
        if not ann_path.is_file():
            empty_images += 1
            continue

        with open(ann_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [l.strip() for l in f if l.strip()]

        if not lines:
            empty_images += 1
            continue

        img_obj_count = 0
        for line in lines:
            try:
                parsed = parse_visdrone_line(line)
            except ValueError:
                continue

            cat_id = parsed["category"]
            # Exclude ignored regions (0) and others (11) from detection evaluation stats
            if cat_id in (0, 11):
                continue

            class_name = VISDRONE_RAW_CLASSES.get(cat_id, f"class_{cat_id}")
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

            w = parsed["bbox_width"]
            h = parsed["bbox_height"]
            area = w * h

            # Scale bucket
            if area < small_area_thresh:
                scale_counts["small"] += 1
            elif area <= large_area_thresh:
                scale_counts["medium"] += 1
            else:
                scale_counts["large"] += 1

            if h > 0:
                aspect_ratios.append(w / h)

            occ = parsed.get("occlusion", 0)
            occlusion_counts[occ] = occlusion_counts.get(occ, 0) + 1

            trunc = parsed.get("truncation", 0)
            truncation_counts[trunc] = truncation_counts.get(trunc, 0) + 1

            img_obj_count += 1

        if img_obj_count == 0:
            empty_images += 1
        total_objects += img_obj_count

    # Percentages
    class_pcts: dict[str, float] = {}
    if total_objects > 0:
        for cls_name, count in class_counts.items():
            class_pcts[cls_name] = (count / total_objects) * 100.0

    scale_pcts: dict[str, float] = {}
    if total_objects > 0:
        for scale_name, count in scale_counts.items():
            scale_pcts[scale_name] = (count / total_objects) * 100.0

    ar_stats: dict[str, float] = {}
    if aspect_ratios:
        ar_arr = np.array(aspect_ratios)
        ar_stats = {
            "mean": float(np.mean(ar_arr)),
            "std": float(np.std(ar_arr)),
            "min": float(np.min(ar_arr)),
            "max": float(np.max(ar_arr)),
            "median": float(np.median(ar_arr)),
        }
    else:
        ar_stats = {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}

    mean_density = (total_objects / total_images) if total_images > 0 else 0.0

    return DatasetStatistics(
        split_name=split_name,
        total_images=total_images,
        total_objects=total_objects,
        mean_objects_per_image=mean_density,
        class_counts=class_counts,
        class_percentages=class_pcts,
        scale_counts=scale_counts,
        scale_percentages=scale_pcts,
        aspect_ratio_stats=ar_stats,
        occlusion_counts=occlusion_counts,
        truncation_counts=truncation_counts,
        empty_images_count=empty_images,
    )
