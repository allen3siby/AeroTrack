"""VisDrone to YOLO annotation converter for AeroTrack.

Converts raw VisDrone annotations (<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,...)
into normalized YOLO bounding boxes (<class_id> <x_center> <y_center> <width> <height>),
handling ignored classes and coordinate clamping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aerotrack.data.class_mapping import raw_to_yolo_class_id, yolo_to_raw_class_id
from aerotrack.data.dataset_validation import get_image_dimensions, parse_visdrone_line
from aerotrack.utils.logging_utils import get_logger

logger = get_logger("data.conversion")


def raw_visdrone_to_yolo_line(
    line: str,
    img_width: int,
    img_height: int,
    filter_eval_only: bool = True,
) -> str | None:
    """Convert a single VisDrone raw annotation line to a YOLO normalized line.

    VisDrone format:
        <left>,<top>,<width>,<height>,<score>,<category>,<truncation>,<occlusion>
    YOLO format:
        <class_id> <x_center> <y_center> <width> <height>

    Args:
        line: Raw comma-separated annotation string.
        img_width: Image width in pixels.
        img_height: Image height in pixels.
        filter_eval_only: If True, skips ignored regions (cat=0) and others (cat=11).

    Returns:
        str | None: Formatted YOLO line or None if the category is excluded.
    """
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")

    parsed = parse_visdrone_line(line)
    raw_cat = parsed["category"]

    yolo_cat = raw_to_yolo_class_id(raw_cat)
    if yolo_cat is None and filter_eval_only:
        return None

    # Default to raw category if not filtering
    final_cat = yolo_cat if yolo_cat is not None else raw_cat

    left = parsed["bbox_left"]
    top = parsed["bbox_top"]
    w = parsed["bbox_width"]
    h = parsed["bbox_height"]

    if w <= 0 or h <= 0:
        return None

    # Compute center coordinates
    cx = left + w / 2.0
    cy = top + h / 2.0

    # Normalize and clamp strictly to [0.0, 1.0]
    norm_cx = max(0.0, min(1.0, cx / img_width))
    norm_cy = max(0.0, min(1.0, cy / img_height))
    norm_w = max(0.0, min(1.0, w / img_width))
    norm_h = max(0.0, min(1.0, h / img_height))

    return f"{final_cat} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}"


def yolo_to_visdrone_line(
    yolo_line: str,
    img_width: int,
    img_height: int,
    score: float = 1.0,
    truncation: int = 0,
    occlusion: int = 0,
) -> str:
    """Convert a single YOLO normalized line back into a VisDrone raw annotation line.

    Args:
        yolo_line: Space-separated '<class_id> <x_center> <y_center> <width> <height>'
        img_width: Image width in pixels.
        img_height: Image height in pixels.
        score: Object score (default 1.0).
        truncation: Truncation flag (0 = none).
        occlusion: Occlusion flag (0 = none).

    Returns:
        str: Comma-separated VisDrone annotation line.
    """
    parts = yolo_line.strip().split()
    if len(parts) < 5:
        raise ValueError(f"Invalid YOLO line format: '{yolo_line}'")

    yolo_cls = int(parts[0])
    raw_cls = yolo_to_raw_class_id(yolo_cls)

    norm_cx = float(parts[1])
    norm_cy = float(parts[2])
    norm_w = float(parts[3])
    norm_h = float(parts[4])

    w = norm_w * img_width
    h = norm_h * img_height
    left = (norm_cx * img_width) - (w / 2.0)
    top = (norm_cy * img_height) - (h / 2.0)

    # Clamping
    left = max(0.0, left)
    top = max(0.0, top)

    return f"{int(round(left))},{int(round(top))},{int(round(w))},{int(round(h))},{score:.1f},{raw_cls},{truncation},{occlusion}"


def convert_visdrone_annotation_file(
    raw_annotation_path: str | Path,
    output_yolo_path: str | Path,
    img_width: int,
    img_height: int,
    filter_eval_only: bool = True,
) -> int:
    """Convert an individual VisDrone annotation file to YOLO format.

    Args:
        raw_annotation_path: Path to raw VisDrone .txt annotation.
        output_yolo_path: Destination path for normalized YOLO .txt.
        img_width: Width of corresponding image in pixels.
        img_height: Height of corresponding image in pixels.
        filter_eval_only: If True, ignores categories 0 and 11.

    Returns:
        int: Number of valid bounding boxes converted and written.
    """
    raw_path = Path(raw_annotation_path)
    out_path = Path(output_yolo_path)

    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw annotation file not found: {raw_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    yolo_lines: list[str] = []
    with open(raw_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue
            try:
                converted = raw_visdrone_to_yolo_line(
                    line_str,
                    img_width=img_width,
                    img_height=img_height,
                    filter_eval_only=filter_eval_only,
                )
                if converted:
                    yolo_lines.append(converted)
            except Exception as e:
                logger.warning(f"Skipping corrupt line in {raw_path.name}: '{line_str}' ({e})")

    with open(out_path, "w", encoding="utf-8") as f:
        for y_line in yolo_lines:
            f.write(f"{y_line}\n")

    return len(yolo_lines)


def convert_visdrone_split(
    images_dir: str | Path,
    raw_annotations_dir: str | Path,
    output_labels_dir: str | Path,
    filter_eval_only: bool = True,
    max_samples: int | None = None,
) -> dict[str, int]:
    """Convert an entire VisDrone split (images & annotations) to YOLO format.

    Args:
        images_dir: Directory containing images.
        raw_annotations_dir: Directory containing raw annotations.
        output_labels_dir: Destination directory for YOLO labels.
        filter_eval_only: Whether to filter out ignored/non-evaluated categories.
        max_samples: Optional limit on processed files.

    Returns:
        dict: Summary containing counts of files processed and boxes written.
    """
    img_dir = Path(images_dir)
    ann_dir = Path(raw_annotations_dir)
    out_dir = Path(output_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_files = sorted([f for f in img_dir.glob("*") if f.suffix.lower() in valid_exts])
    if max_samples is not None:
        img_files = img_files[:max_samples]

    total_files = 0
    total_boxes = 0
    skipped_missing = 0

    for img_path in img_files:
        raw_ann = ann_dir / f"{img_path.stem}.txt"
        if not raw_ann.is_file():
            skipped_missing += 1
            continue

        try:
            w, h = get_image_dimensions(img_path)
        except Exception:
            continue

        out_label = out_dir / f"{img_path.stem}.txt"
        boxes_written = convert_visdrone_annotation_file(
            raw_annotation_path=raw_ann,
            output_yolo_path=out_label,
            img_width=w,
            img_height=h,
            filter_eval_only=filter_eval_only,
        )
        total_files += 1
        total_boxes += boxes_written

    return {
        "files_converted": total_files,
        "boxes_converted": total_boxes,
        "skipped_missing_annotations": skipped_missing,
    }
