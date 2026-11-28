"""AeroTrack: Robust Real-Time UAV Perception and Tracking.

An end-to-end aerial computer vision package designed for high-speed UAV imaging,
multi-object tracking, robustness benchmarking, and resource-aware edge inference.
"""

__version__ = "0.1.0"
__author__ = "Allen Sebastian Siby"

from aerotrack.config import load_config
from aerotrack.utils.device import get_device_info, select_optimal_device
from aerotrack.utils.logging_utils import get_logger
from aerotrack.utils.reproducibility import set_seed

__all__ = [
    "load_config",
    "get_device_info",
    "select_optimal_device",
    "get_logger",
    "set_seed",
]
