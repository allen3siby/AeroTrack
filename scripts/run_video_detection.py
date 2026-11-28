"""AeroTrack Video Detection CLI.

Runs frame-by-frame YOLO inference on an input video, writes an annotated MP4 video,
exports structured JSON/CSV records, and prints a comprehensive performance profiling report.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Add project root and src to path
workspace_root = Path(__file__).resolve().parent.parent
src_path = workspace_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from aerotrack.detection.yolo_detector import YOLODetector
from aerotrack.tracking.bytetrack import ByteTracker
from aerotrack.utils.logging_utils import get_logger
from aerotrack.video.pipeline import VideoPipeline

logger = get_logger("scripts.video_detection")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AeroTrack Video Perception: Run frame-by-frame YOLO detection and profile throughput."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input video file (e.g. data/samples/sample_uav_video.mp4).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/detections",
        help="Directory to save annotated video and structured JSON/CSV records.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/yolov8n.pt",
        help="Path or identifier for YOLO model weights.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device target ('auto', 'cuda', 'cuda:0', 'cpu', 'mps').",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for positive detection (0.0 to 1.0).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS Intersection-over-Union threshold (0.0 to 1.0).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution (square dimension, e.g. 640 or 960).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Frame sampling stride (1 = process every frame; >1 = process every Nth frame).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Disable generating annotated video output (process detections & profile only).",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        default=True,
        help="Save structured video processing JSON summary.",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Export all frame-by-frame detections to tabular CSV format.",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Enable ByteTrack multi-object tracking to assign persistent IDs and trajectories.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional upper limit on frames to process (useful for rapid testing).",
    )
    return parser.parse_args()


def format_table_row(col1: str, col2: str, width1: int = 30, width2: int = 42) -> str:
    """Format a two-column row with clean borders."""
    return f"| {col1:<{width1}} | {col2:<{width2}} |"


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.is_file():
        logger.error(f"Input video file not found: {video_path}")
        sys.exit(1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w1, w2 = 30, 42
    sep = "+" + "-" * (w1 + 2) + "+" + "-" * (w2 + 2) + "+"

    print("\n" + "=" * (w1 + w2 + 5))
    print("   AEROTRACK: VIDEO DETECTION & THROUGHPUT PROFILING PIPELINE   ")
    print("=" * (w1 + w2 + 5))

    # 1. Initialize Detector (Model initialization timed separately)
    print("\n[*] Initializing YOLO detector model...")
    t_init0 = time.perf_counter()
    try:
        detector = YOLODetector(
            weights_path=args.weights,
            device=args.device,
            target_dataset="visdrone",
        )
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}")
        sys.exit(1)
    init_duration_sec = time.perf_counter() - t_init0
    print(f"[+] Model initialized in {init_duration_sec:.2f} seconds onto {detector.device}")

    tracker = ByteTracker(track_thresh=args.conf) if args.track else None
    if tracker:
        print("[+] ByteTrack multi-object tracking enabled")

    # 2. Run Video Pipeline
    pipeline = VideoPipeline(detector=detector, tracker=tracker)
    save_annotated = not args.no_video

    print(f"\n[*] Processing video stream: {video_path.name}")
    print(f"    Confidence: {args.conf} | Resolution: {args.imgsz}x{args.imgsz} | Stride: {args.stride}")

    try:
        summary = pipeline.process_video(
            video_path=video_path,
            output_dir=out_dir,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            frame_stride=args.stride,
            save_annotated_video=save_annotated,
            save_json=args.save_json,
            save_csv=args.save_csv,
            max_frames=args.max_frames,
            model_init_time_sec=init_duration_sec,
        )
    except Exception as e:
        logger.error(f"Video pipeline failed: {e}")
        sys.exit(1)

    # 3. Print Comprehensive Performance Profiling Report
    print("\n[1] VIDEO SOURCE & STREAM METADATA")
    print(sep)
    meta = summary.video_metadata
    print(format_table_row("Video Source", video_path.name, w1, w2))
    print(format_table_row("Dimensions", f"{meta.width} x {meta.height}", w1, w2))
    print(format_table_row("Source Playback FPS", f"{meta.fps:.2f} FPS", w1, w2))
    print(format_table_row("Source Total Frames", str(meta.frame_count), w1, w2))
    print(format_table_row("Source Duration", f"{meta.duration_sec:.2f} seconds", w1, w2))
    print(sep)

    print("\n[2] EXECUTION & HARDWARE PROFILE")
    print(sep)
    print(format_table_row("Detector Architecture", summary.model_name, w1, w2))
    print(format_table_row("Weights Path", summary.weights_path[-40:], w1, w2))
    print(format_table_row("Vocabulary Scheme", summary.vocabulary_type.upper(), w1, w2))
    print(format_table_row("Execution Device", summary.device, w1, w2))
    print(format_table_row("Model Load Duration", f"{summary.model_init_time_sec:.3f} s (warmup)", w1, w2))
    print(sep)

    print("\n[3] THROUGHPUT & LATENCY BREAKDOWN (STEADY STATE)")
    print(sep)
    tb = summary.timing_breakdown_sec
    print(format_table_row("Total Wall-Clock Time", f"{summary.wall_clock_time_sec:.2f} seconds", w1, w2))
    print(format_table_row("Frames Read from Stream", str(summary.total_frames_read), w1, w2))
    print(format_table_row("Frames Processed (Inference)", str(summary.processed_frames_count), w1, w2))
    print(format_table_row("Frames Skipped (Stride)", str(summary.skipped_frames_count), w1, w2))
    print(format_table_row("  - Video Decoding Time", f"{tb['decode']:.3f} s ({tb['decode']/summary.wall_clock_time_sec*100:.1f}%)", w1, w2))
    print(format_table_row("  - Detector Inference Time", f"{tb['detector']:.3f} s ({tb['detector']/summary.wall_clock_time_sec*100:.1f}%)", w1, w2))
    print(format_table_row("  - Rendering Annotations", f"{tb['render']:.3f} s ({tb['render']/summary.wall_clock_time_sec*100:.1f}%)", w1, w2))
    print(format_table_row("  - Video Encoding & Writing", f"{tb['write']:.3f} s ({tb['write']/summary.wall_clock_time_sec*100:.1f}%)", w1, w2))
    print(sep)
    print(format_table_row("Processing Throughput FPS", f"{summary.processing_fps:.2f} FPS", w1, w2))
    print(format_table_row("Source Playback FPS", f"{meta.fps:.2f} FPS", w1, w2))
    print(format_table_row("Average Latency per Frame", f"{summary.average_frame_latency_ms:.2f} ms", w1, w2))
    lp = summary.latency_percentiles_ms
    print(format_table_row("Latency Percentiles (ms)", f"P50: {lp['p50']:.1f} | P90: {lp['p90']:.1f} | P95: {lp['p95']:.1f}", w1, w2))
    print(sep)

    print("\n[4] DETECTION STATISTICS")
    print(sep)
    print(format_table_row("Total Detected Objects", str(summary.total_detections_count), w1, w2))
    if summary.class_counts:
        for name, cnt in sorted(summary.class_counts.items(), key=lambda x: -x[1]):
            print(format_table_row(f"  - {name}", f"{cnt} detections", w1, w2))
    else:
        print(format_table_row("Detections Breakdown", "0 objects detected", w1, w2))
    print(sep)

    print("\n[5] GENERATED ARTIFACTS")
    print(sep)
    if summary.output_video_path:
        print(format_table_row("Annotated Video (MP4)", summary.output_video_path[-40:], w1, w2))
    if args.save_json:
        json_name = f"{video_path.stem}_video_summary.json"
        print(format_table_row("Structured Summary (JSON)", (out_dir / json_name).name, w1, w2))
    if args.save_csv:
        csv_name = f"{video_path.stem}_video_detections.csv"
        print(format_table_row("Detections Table (CSV)", (out_dir / csv_name).name, w1, w2))
    print(sep)

    if detector.vocab_warning:
        print(f"\n[!] Vocabulary Notice: {detector.vocab_warning}")

    print("\n" + "=" * (w1 + w2 + 5) + "\n")


if __name__ == "__main__":
    main()
