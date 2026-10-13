"""Automated unit tests for AeroTrack hardware inspection and device selection."""

import pytest

from aerotrack.utils.device import (
    get_device_info,
    select_optimal_device,
    recommend_execution_settings,
    is_torch_available,
)


def test_get_device_info_schema():
    info = get_device_info()
    assert isinstance(info, dict)
    assert "platform" in info
    assert "python" in info
    assert "cpu" in info
    assert "memory" in info
    assert "disk" in info
    assert "accelerator" in info

    assert info["cpu"]["cores_physical"] >= 1
    assert info["cpu"]["cores_logical"] >= 1
    assert info["memory"]["total_ram_gb"] > 0
    assert info["disk"]["free_gb"] > 0


def test_select_optimal_device_defaults():
    # Calling select_optimal_device with 'cpu' should always return 'cpu'
    dev = select_optimal_device("cpu")
    assert dev == "cpu"

    # Calling with auto should return a valid string
    auto_dev = select_optimal_device("auto")
    assert auto_dev in ["cpu", "cuda:0", "mps"]


def test_recommend_execution_settings():
    info = get_device_info()
    rec = recommend_execution_settings(info)

    assert isinstance(rec, dict)
    assert "device" in rec
    assert "precision" in rec
    assert "recommended_imgsz" in rec
    assert "batch_size_inference" in rec
    assert rec["recommended_imgsz"] in [640, 960]
    assert rec["batch_size_inference"] == 1
