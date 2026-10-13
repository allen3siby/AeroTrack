"""Hardware and execution environment detection for AeroTrack.

Detects CPU, RAM, disk space, and CUDA/MPS accelerators. Provides graceful
fallback to CPU when deep learning accelerators are absent or uninitialized.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
from typing import Any

import psutil


def is_torch_available() -> bool:
    """Check if PyTorch is installed and importable."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def get_device_info() -> dict[str, Any]:
    """Inspect system hardware, OS, memory, and accelerator capabilities.

    Returns:
        dict: Diagnostic details of CPU, RAM, disk, OS, and GPU/CUDA state.
    """
    # System & CPU Info
    cpu_cores_physical = psutil.cpu_count(logical=False) or 1
    cpu_cores_logical = psutil.cpu_count(logical=True) or 1
    cpu_freq = psutil.cpu_freq()
    cpu_freq_mhz = round(cpu_freq.max, 1) if cpu_freq else None

    # RAM Info
    mem = psutil.virtual_memory()
    total_ram_gb = round(mem.total / (1024**3), 2)
    available_ram_gb = round(mem.available / (1024**3), 2)

    # Disk Space (workspace drive)
    disk_path = Path_cwd = os.getcwd()
    disk = shutil.disk_usage(disk_path)
    total_disk_gb = round(disk.total / (1024**3), 2)
    free_disk_gb = round(disk.free / (1024**3), 2)

    info: dict[str, Any] = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "cpu": {
            "cores_physical": cpu_cores_physical,
            "cores_logical": cpu_cores_logical,
            "max_freq_mhz": cpu_freq_mhz,
        },
        "memory": {
            "total_ram_gb": total_ram_gb,
            "available_ram_gb": available_ram_gb,
        },
        "disk": {
            "path": disk_path,
            "total_gb": total_disk_gb,
            "free_gb": free_disk_gb,
        },
        "accelerator": {
            "torch_installed": False,
            "cuda_available": False,
            "mps_available": False,
            "device_count": 0,
            "devices": [],
        },
    }

    if is_torch_available():
        import torch

        info["accelerator"]["torch_installed"] = True
        info["accelerator"]["torch_version"] = torch.__version__
        cuda_ok = torch.cuda.is_available()
        info["accelerator"]["cuda_available"] = cuda_ok

        if cuda_ok:
            info["accelerator"]["cuda_version"] = torch.version.cuda
            count = torch.cuda.device_count()
            info["accelerator"]["device_count"] = count
            for i in range(count):
                props = torch.cuda.get_device_properties(i)
                info["accelerator"]["devices"].append({
                    "index": i,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    "major": props.major,
                    "minor": props.minor,
                    "multi_processor_count": props.multi_processor_count,
                })
            
            functional, err = is_cuda_functional()
            info["accelerator"]["cuda_functional"] = functional
            info["accelerator"]["cuda_error"] = err
        else:
            info["accelerator"]["cuda_functional"] = False
            info["accelerator"]["cuda_error"] = None

        # Apple Silicon MPS check
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["accelerator"]["mps_available"] = True

    return info


def is_cuda_functional() -> tuple[bool, str | None]:
    """Test whether CUDA is available and can execute operations without kernel incompatibility errors."""
    if not is_torch_available():
        return False, "PyTorch is not installed."
    import torch
    if not torch.cuda.is_available():
        return False, "CUDA is not available."
    try:
        x = torch.zeros(1, device="cuda:0")
        _ = x + 1.0
        return True, None
    except Exception as e:
        return False, str(e)


def select_optimal_device(preference: str = "auto") -> str:
    """Select the best available compute device given user preference.

    Args:
        preference: Requested device ("auto", "cuda", "cuda:0", "cpu", "mps").

    Returns:
        str: Valid device string (e.g., "cuda:0", "cpu", "mps").
    """
    pref = preference.lower().strip()

    if not is_torch_available():
        return "cpu"

    import torch

    cuda_ok, cuda_err = is_cuda_functional()
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    if pref in ["auto", "default"]:
        if cuda_ok:
            return "cuda:0"
        elif mps_available:
            return "mps"
        return "cpu"

    if pref.startswith("cuda"):
        if cuda_ok:
            return pref
        # Log graceful fallback
        import logging
        logging.getLogger("aerotrack.device").warning(
            f"Requested device '{pref}', but CUDA is not functional ({cuda_err}). "
            "Falling back to CPU."
        )
        return "cpu"

    if pref == "mps":
        if mps_available:
            return "mps"
        return "cpu"

    return "cpu"


def recommend_execution_settings(info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Recommend batch sizes, image resolutions, and precision based on hardware.

    Provides defensible, realistic engineering settings for an aerial CV workflow.
    """
    if info is None:
        info = get_device_info()

    cuda_ok = info.get("accelerator", {}).get("cuda_functional", False)
    total_ram = info.get("memory", {}).get("total_ram_gb", 8.0)

    if cuda_ok and len(info["accelerator"]["devices"]) > 0:
        gpu_vram = info["accelerator"]["devices"][0].get("total_memory_gb", 4.0)
        if gpu_vram >= 8.0:
            return {
                "device": "cuda:0",
                "precision": "fp16",
                "recommended_imgsz": 640,
                "max_imgsz": 960,
                "batch_size_inference": 1,
                "batch_size_training": 16,
                "workers": min(4, info["cpu"]["cores_physical"]),
                "hardware_tier": "dedicated_gpu_high",
                "can_train_locally": True,
            }
        else:
            return {
                "device": "cuda:0",
                "precision": "fp16",
                "recommended_imgsz": 640,
                "max_imgsz": 640,
                "batch_size_inference": 1,
                "batch_size_training": 8,
                "workers": 2,
                "hardware_tier": "dedicated_gpu_entry",
                "can_train_locally": True,
            }

    # CPU-only execution profile
    workers = min(2, info["cpu"]["cores_physical"])
    return {
        "device": "cpu",
        "precision": "fp32",
        "recommended_imgsz": 640,
        "max_imgsz": 640,
        "batch_size_inference": 1,
        "batch_size_training": 4,
        "workers": workers,
        "hardware_tier": "laptop_cpu",
        "can_train_locally": False,  # Recommend Colab for full training
    }
