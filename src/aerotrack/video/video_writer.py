"""Video output writing utilities for AeroTrack.

Provides resource-safe VideoWriter wrapper with automatic codec fallback,
resolution validation, and timing profiling.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from aerotrack.utils.logging_utils import get_logger

logger = get_logger("video.writer")


class VideoWriter:
    """Resource-safe video frame writer with context manager and codec fallback."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float,
        width: int,
        height: int,
        preferred_codec: str = "mp4v",
    ) -> None:
        """Initialize VideoWriter with codec verification and resolution locking.

        Args:
            output_path: Target video file path (e.g. outputs/tracking/out.mp4).
            fps: Frame rate of output video.
            width: Frame width in pixels.
            height: Frame height in pixels.
            preferred_codec: FourCC codec string (default 'mp4v').

        Raises:
            ValueError: If dimensions or FPS are invalid.
            RuntimeError: If VideoWriter cannot be initialized with any available codec.
        """
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid frame dimensions ({width}x{height})")
        if fps <= 0.0:
            raise ValueError(f"Invalid frame rate: {fps}")

        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.width = width
        self.height = height

        # Candidate FourCC codecs to attempt in sequence
        candidate_codecs = [preferred_codec, "mp4v", "avc1", "XVID"]
        self.writer: cv2.VideoWriter | None = None
        self.active_codec = preferred_codec
        self._is_closed = False

        for codec_str in candidate_codecs:
            fourcc = cv2.VideoWriter_fourcc(*codec_str)
            test_writer = cv2.VideoWriter(
                str(self.output_path),
                fourcc,
                self.fps,
                (self.width, self.height),
            )
            if test_writer.isOpened():
                self.writer = test_writer
                self.active_codec = codec_str
                logger.info(
                    f"Initialized VideoWriter for '{self.output_path.name}' "
                    f"({width}x{height} @ {fps:.2f} FPS) using codec '{codec_str}'"
                )
                break
            else:
                test_writer.release()

        if self.writer is None or not self.writer.isOpened():
            raise RuntimeError(
                f"Failed to initialize cv2.VideoWriter for '{self.output_path}' "
                f"using codecs {candidate_codecs}. Check system video codecs."
            )

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, exc_type: type | None, exc_val: Exception | None, exc_tb: object | None) -> None:
        self.close()

    def write_frame(self, frame: np.ndarray) -> float:
        """Write a single BGR frame to the video stream and return write latency in ms.

        Args:
            frame: NumPy BGR array with shape (height, width, 3).

        Returns:
            float: Time spent writing the frame in milliseconds.

        Raises:
            RuntimeError: If writer is already closed.
            ValueError: If frame dimensions do not match writer resolution.
        """
        if self._is_closed or self.writer is None:
            raise RuntimeError("VideoWriter is closed.")

        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            raise ValueError(
                f"Frame size ({w}x{h}) does not match writer resolution ({self.width}x{self.height})"
            )

        t0 = time.perf_counter()
        self.writer.write(frame)
        write_ms = (time.perf_counter() - t0) * 1000.0
        return write_ms

    def close(self) -> None:
        """Release underlying OpenCV VideoWriter resources."""
        if not self._is_closed and self.writer is not None:
            self.writer.release()
            self._is_closed = True
            logger.debug(f"Released VideoWriter for {self.output_path.name}")
