"""AeroTrack Video Processing Subpackage.

Provides streaming video ingestion, frame-by-frame inference pipeline,
video writing with codec fallbacks, and performance profiling.
"""

from aerotrack.video.pipeline import FrameRecord, VideoPipeline, VideoProcessingSummary
from aerotrack.video.video_reader import VideoMetadata, VideoReader
from aerotrack.video.video_writer import VideoWriter

__all__ = [
    "FrameRecord",
    "VideoPipeline",
    "VideoProcessingSummary",
    "VideoMetadata",
    "VideoReader",
    "VideoWriter",
]
