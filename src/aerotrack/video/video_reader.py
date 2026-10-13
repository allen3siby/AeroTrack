"""Video ingestion and stream reading utilities for AeroTrack.

Provides resource-safe frame-by-frame streaming, metadata extraction,
and corrupt video handling.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Generator

import cv2
import numpy as np

from aerotrack.utils.logging_utils import get_logger

logger = get_logger("video.reader")


@dataclass
class VideoMetadata:
    """Metadata of an ingested video source."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    fourcc: str

    def to_dict(self) -> dict[str, float | int | str]:
        """Convert metadata to dictionary format."""
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "source_fps": round(self.fps, 2),
            "frame_count": self.frame_count,
            "duration_sec": round(self.duration_sec, 2),
            "fourcc": self.fourcc,
        }


class VideoReader:
    """Resource-safe video frame streamer with context manager support."""

    def __init__(self, video_path: str | Path) -> None:
        """Initialize VideoReader with path verification and metadata extraction.

        Args:
            video_path: Path to video file.

        Raises:
            FileNotFoundError: If the video file does not exist.
            ValueError: If the video cannot be opened or decoded by OpenCV.
        """
        self.path = Path(video_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Input video file not found: {self.path}")

        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError(f"Could not open or decode video at: {self.path}")

        # Extract metadata
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(self.cap.get(cv2.CAP_PROP_FOURCC))

        # Handle edge cases where OpenCV reports zero or invalid metadata
        if width <= 0 or height <= 0:
            self.cap.release()
            raise ValueError(f"Invalid video dimensions ({width}x{height}) in {self.path}")

        fps = fps if fps > 0.0 else 30.0  # Fallback to 30.0 if header lacks FPS
        duration = (frame_count / fps) if frame_count > 0 else 0.0
        fourcc_str = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])

        self.metadata = VideoMetadata(
            path=str(self.path.resolve()),
            width=width,
            height=height,
            fps=fps,
            frame_count=max(0, frame_count),
            duration_sec=duration,
            fourcc=fourcc_str,
        )
        self._is_closed = False
        logger.info(
            f"Opened video '{self.path.name}': {width}x{height} @ {fps:.2f} FPS, "
            f"{frame_count} frames ({duration:.2f}s)"
        )

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type: type | None, exc_val: Exception | None, exc_tb: object | None) -> None:
        self.close()

    def stream_frames(
        self,
        stride: int = 1,
    ) -> Generator[tuple[int, float, np.ndarray, bool, float], None, None]:
        """Stream video frames incrementally one-by-one.

        Args:
            stride: Frame sampling interval. If stride=1, every frame is processed.
                If stride > 1, only frames where frame_idx % stride == 0 are flagged
                for detection processing; other frames are flagged as skipped.

        Yields:
            tuple: (frame_index, timestamp_sec, frame_bgr, is_processed, decode_latency_ms)
        """
        if stride < 1:
            raise ValueError(f"Frame stride must be >= 1, got {stride}")

        frame_idx = 0
        while self.cap.isOpened() and not self._is_closed:
            t0 = time.perf_counter()
            ret, frame = self.cap.read()
            decode_ms = (time.perf_counter() - t0) * 1000.0

            if not ret or frame is None:
                break

            timestamp_sec = frame_idx / self.metadata.fps
            is_processed = (frame_idx % stride == 0)

            yield frame_idx, timestamp_sec, frame, is_processed, decode_ms
            frame_idx += 1

    def close(self) -> None:
        """Release underlying OpenCV VideoCapture resources."""
        if not self._is_closed and hasattr(self, "cap") and self.cap is not None:
            self.cap.release()
            self._is_closed = True
            logger.debug(f"Released VideoCapture for {self.path.name}")
