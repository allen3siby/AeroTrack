"""AeroTrack Image Detection CLI.

Runs genuine YOLO inference on an input image, generates annotated visual output,
exports structured JSON/CSV records, and prints latency & detection summaries.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root and src to path
workspace_root = Path(__file__).resolve().parent.parent
src_path = workspace_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from aerotrack.detection.yolo_detector import YOLODetector
from aerotrack.utils.logging_utils import get_logger

logger = get_logger("scripts.image_detection")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AeroTrack Image Perception: Run YOLO detection and export structured records."
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input aerial image file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/detections",
        help="Directory to save annotated image and structured JSON/CSV records.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/yolov8n.pt",
        help="Path or identifier for YOLO weights (e.g. weights/yolov8n.pt or yolov8n.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detection (0.0 to 1.0).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold for Non-Maximum Suppression (0.0 to 1.0).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution (square dimension, e.g. 640 or 960).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target execution device ('auto', 'cuda', 'cuda:0', 'cpu', 'mps').",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Enable FP16 half precision when running on CUDA.",
    )
    parser.add_argument(
        "--target-dataset",
        type=str,
        default="visdrone",
        choices=["visdrone", "coco"],
        help="Target evaluation domain (validates vocabulary compatibility).",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Also export detections to a CSV table in addition to JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.is_file():
        logger.error(f"Input image not found: {image_path}")
        sys.exit(1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("   AEROTRACK: IMAGE OBJECT DETECTION & PERCEPTION PIPELINE   ")
    print("=" * 70)

    # 1. Initialize Detector
    try:
        detector = YOLODetector(
            weights_path=args.weights,
            device=args.device,
            target_dataset=args.target_dataset,
        )
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}")
        sys.exit(1)

    # 2. Execute Inference
    print(f"\n[*] Processing image: {image_path.name}")
    print(f"    Resolution: {args.imgsz}x{args.imgsz} | Conf: {args.conf} | IoU: {args.iou}")
    print(f"    Device: {detector.device} | FP16: {args.half}")

    try:
        result = detector.predict(
            image=image_path,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            half=args.half,
        )
    except Exception as e:
        logger.error(f"Inference execution failed: {e}")
        sys.exit(1)

    # 3. Export Structured JSON
    stem = image_path.stem
    json_path = out_dir / f"{stem}_detections.json"
    result.save_json(json_path)
    print(f"[+] Exported JSON records: {json_path}")

    # 4. Optional CSV export
    if args.save_csv:
        csv_path = out_dir / f"{stem}_detections.csv"
        result.save_csv(csv_path)
        print(f"[+] Exported CSV records:  {csv_path}")

    # 5. Save Annotated Image
    annotated_path = out_dir / f"{stem}_annotated.jpg"
    try:
        import cv2
        raw_img = cv2.imread(str(image_path))
        if raw_img is not None:
            annotated_img = result.draw_annotations(raw_img)
            cv2.imwrite(str(annotated_path), annotated_img)
            print(f"[+] Saved annotated image: {annotated_path}")
    except ImportError:
        logger.warning("OpenCV not installed; skipping annotated image rendering.")

    # 6. Display Execution Summary Table
    print("\n" + "-" * 70)
    print("PERCEPTION & LATENCY SUMMARY")
    print("-" * 70)
    print(f"Source Image:        {image_path.name} ({result.image_width}x{result.image_height})")
    print(f"Model Architecture:  {result.model_name}")
    print(f"Vocabulary Type:     {result.vocabulary_type.upper()}")
    print(f"Execution Device:    {result.device}")
    print(f"Detected Objects:    {result.count}")
    print(f"Preprocess Latency:  {result.preprocess_time_ms:.2f} ms")
    print(f"Inference Latency:   {result.inference_time_ms:.2f} ms")
    print(f"Postprocess (NMS):   {result.postprocess_time_ms:.2f} ms")
    print(f"Total Latency:       {result.total_latency_ms:.2f} ms")
    fps = 1000.0 / result.total_latency_ms if result.total_latency_ms > 0 else 0.0
    print(f"Throughput:          {fps:.2f} FPS")
    print("-" * 70)

    # Group counts by class
    if result.count > 0:
        print("\nClass Breakdown:")
        class_counts: dict[str, int] = {}
        for d in result.detections:
            class_counts[d.class_name] = class_counts.get(d.class_name, 0) + 1
        for name, cnt in sorted(class_counts.items(), key=lambda x: -x[1]):
            print(f"  - {name:<18}: {cnt:>4} detections")
    else:
        print("\n[*] Zero objects detected with current confidence threshold.")

    if detector.vocab_warning:
        print(f"\n[!] Vocabulary Notice: {detector.vocab_warning}")

    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
