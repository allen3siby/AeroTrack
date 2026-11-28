"""AeroTrack Video Multi-Object Tracking CLI.

Runs ByteTrack multi-object tracking over input aerial video streams, maintains persistent
track IDs and centroid trajectories, generates annotated MP4 with trajectory trails, and
exports structured JSON/CSV tracking records with performance breakdowns.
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

from aerotrack.config import load_config
from aerotrack.detection.yolo_detector import YOLODetector
from aerotrack.tracking.bytetrack import ByteTracker
from aerotrack.utils.logging_utils import get_logger
from aerotrack.video.pipeline import VideoPipeline

logger = get_logger("scripts.video_tracking")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AeroTrack Video Tracking: Run ByteTrack multi-object tracking and trajectory profiling."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to input video file (e.g. data/samples/sample_uav_video.mp4).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/tracking.yaml",
        help="Path to tracking configuration YAML (default configs/tracking.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/tracking",
        help="Directory to save annotated video and structured tracking JSON/CSV records.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="weights/yolov8n.pt",
        help="Path or identifier for YOLO detector weights.",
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
        default=None,
        help="Override detection confidence threshold (0.0 to 1.0).",
    )
    parser.add_argument(
        "--track-buffer",
        type=int,
        default=None,
        help="Override maximum frames to maintain lost track before expiry removal.",
    )
    parser.add_argument(
        "--match-thresh",
        type=float,
        default=None,
        help="Override IoU matching threshold for assignment.",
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
        help="Disable generating annotated video output.",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        default=True,
        help="Save structured video tracking JSON summary.",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        default=True,
        help="Export all frame-by-frame tracks to tabular CSV format.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional upper limit on frames to process.",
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

    # Load configuration
    try:
        tracking_cfg = load_config(args.config)
    except Exception as e:
        logger.warning(f"Could not load tracking config from {args.config}: {e}. Using defaults.")
        tracking_cfg = {}

    # Initialize Tracker from configuration with CLI overrides
    tracker = ByteTracker.from_config(tracking_cfg)
    if args.conf is not None:
        tracker.track_thresh = args.conf
    if args.track_buffer is not None:
        tracker.track_buffer = args.track_buffer
    if args.match_thresh is not None:
        tracker.match_thresh = args.match_thresh

    w1, w2 = 30, 42
    sep = "+" + "-" * (w1 + 2) + "+" + "-" * (w2 + 2) + "+"

    print("\n" + "=" * (w1 + w2 + 5))
    print("   AEROTRACK: BYTE-TRACK MULTI-OBJECT TRACKING PIPELINE   ")
    print("=" * (w1 + w2 + 5))

    # 1. Initialize Detector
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

    # 2. Run Video Tracking Pipeline
    pipeline = VideoPipeline(detector=detector, tracker=tracker)
    save_annotated = not args.no_video

    print(f"\n[*] Tracking video stream: {video_path.name}")
    print(
        f"    High Thresh: {tracker.track_thresh} | Low Thresh: {tracker.low_conf_thresh} | "
        f"Match Thresh: {tracker.match_thresh} | Buffer: {tracker.track_buffer} frames"
    )

    try:
        summary = pipeline.process_video(
            video_path=video_path,
            output_dir=out_dir,
            conf_threshold=tracker.track_thresh,
            iou_threshold=0.45,
            imgsz=args.imgsz,
            frame_stride=args.stride,
            save_annotated_video=save_annotated,
            save_json=args.save_json,
            save_csv=args.save_csv,
            max_frames=args.max_frames,
            model_init_time_sec=init_duration_sec,
        )
    except Exception as e:
        logger.error(f"Tracking pipeline failed during execution: {e}")
        raise e

    # Calculate tracking statistics across all frames
    unique_track_ids: set[int] = set()
    total_trajectory_points = 0
    for f in summary.frame_records:
        for d in f.detections:
            if d.track_id is not None:
                unique_track_ids.add(d.track_id)
            if d.trajectory:
                total_trajectory_points += len(d.trajectory)

    meta = summary.video_metadata
    perf = summary.timing_breakdown_sec

    # Print Formatted Verification Report
    print("\n[1] VIDEO SOURCE & STREAM METADATA")
    print(sep)
    print(format_table_row("Video Source", video_path.name))
    print(format_table_row("Dimensions", f"{meta.width} x {meta.height}"))
    print(format_table_row("Source Playback FPS", f"{meta.fps:.2f} FPS"))
    print(format_table_row("Source Total Frames", str(meta.frame_count)))
    print(format_table_row("Source Duration", f"{meta.duration_sec:.2f} seconds"))
    print(sep)

    print("\n[2] TRACKER & HARDWARE PROFILE")
    print(sep)
    print(format_table_row("Tracker Architecture", "ByteTrack (Two-Stage MOT)"))
    print(format_table_row("Detector Backbone", detector.weights_path.split("/")[-1].split("\\")[-1]))
    print(format_table_row("Execution Device", detector.device))
    print(format_table_row("Track High Threshold", str(tracker.track_thresh)))
    print(format_table_row("Track Low Threshold", str(tracker.low_conf_thresh)))
    print(format_table_row("Match IoU Threshold", str(tracker.match_thresh)))
    print(format_table_row("Track Expiry Buffer", f"{tracker.track_buffer} frames"))
    print(sep)

    print("\n[3] THROUGHPUT & LATENCY BREAKDOWN")
    print(sep)
    print(format_table_row("Total Wall-Clock Time", f"{summary.wall_clock_time_sec:.2f} seconds"))
    print(format_table_row("Frames Read from Stream", str(summary.total_frames_read)))
    print(format_table_row("Frames Processed", str(summary.processed_frames_count)))
    print(format_table_row("Frames Skipped (Stride)", str(summary.skipped_frames_count)))
    total_time = max(0.001, summary.wall_clock_time_sec)
    print(format_table_row("  - Video Decoding Time", f"{perf.get('decode', 0.0):.3f} s ({perf.get('decode', 0.0)/total_time*100:.1f}%)"))
    print(format_table_row("  - Inference + Tracking", f"{perf.get('detector', 0.0):.3f} s ({perf.get('detector', 0.0)/total_time*100:.1f}%)"))
    print(format_table_row("  - Trajectory Rendering", f"{perf.get('render', 0.0):.3f} s ({perf.get('render', 0.0)/total_time*100:.1f}%)"))
    print(format_table_row("  - Video Encoding & Writing", f"{perf.get('write', 0.0):.3f} s ({perf.get('write', 0.0)/total_time*100:.1f}%)"))
    print(sep)
    print(format_table_row("Processing Throughput FPS", f"{summary.processing_fps:.2f} FPS"))
    print(format_table_row("Source Playback FPS", f"{meta.fps:.2f} FPS"))
    print(format_table_row("Average Latency per Frame", f"{summary.average_frame_latency_ms:.2f} ms"))
    p = summary.latency_percentiles_ms
    print(format_table_row("Latency Percentiles (ms)", f"P50: {p.get('p50', 0):.1f} | P90: {p.get('p90', 0):.1f} | P95: {p.get('p95', 0):.1f}"))
    print(sep)

    print("\n[4] MULTI-OBJECT TRACKING SUMMARY")
    print(sep)
    print(format_table_row("Unique Track IDs Initiated", str(len(unique_track_ids))))
    print(format_table_row("Active Tracks at Termination", str(len(tracker.active_tracks))))
    print(format_table_row("Lost Tracks at Termination", str(len(tracker.lost_tracks))))
    print(format_table_row("Total Trajectory Points", str(total_trajectory_points)))
    print(sep)

    print("\n[5] GENERATED ARTIFACTS")
    print(sep)
    if summary.output_video_path:
        print(format_table_row("Annotated Tracking Video", summary.output_video_path.split("/")[-1].split("\\")[-1]))
    if args.save_json:
        print(format_table_row("Structured Summary (JSON)", f"{video_path.stem}_video_summary.json"))
    if args.save_csv:
        print(format_table_row("Tracked Objects Table (CSV)", f"{video_path.stem}_video_detections.csv"))
    print(sep)

    if detector.vocab_warning:
        print(f"\n[!] Vocabulary Notice: {detector.vocab_warning}")

    print("\n" + "=" * (w1 + w2 + 5) + "\n")


if __name__ == "__main__":
    main()
