"""Automated unit tests for AeroTrack configuration management."""

import pytest
from pathlib import Path

from aerotrack.config import (
    get_project_root,
    load_config,
    validate_detection_config,
    validate_tracking_config,
    validate_benchmark_config,
    validate_robustness_config,
)


def test_project_root_detection():
    root = get_project_root()
    assert root.exists()
    assert (root / "configs").is_dir()


def test_load_detection_config():
    cfg = load_config("configs/detection.yaml")
    assert isinstance(cfg, dict)
    assert "model" in cfg
    assert "inference" in cfg
    assert cfg["model"]["name"] == "yolov8n"
    assert cfg["inference"]["conf_threshold"] == 0.25

    is_valid, errors = validate_detection_config(cfg)
    assert is_valid, f"Validation errors: {errors}"


def test_load_config_with_overrides():
    overrides = {
        "inference": {
            "conf_threshold": 0.50,
            "imgsz": 960,
        }
    }
    cfg = load_config("configs/detection.yaml", overrides=overrides)
    assert cfg["inference"]["conf_threshold"] == 0.50
    assert cfg["inference"]["imgsz"] == 960
    # Original keys should still be present
    assert cfg["inference"]["iou_threshold"] == 0.45


def test_load_nonexistent_config_raises_error():
    with pytest.raises(FileNotFoundError):
        load_config("configs/non_existent_config.yaml")


def test_load_tracking_config():
    cfg = load_config("configs/tracking.yaml")
    assert "tracker" in cfg
    assert cfg["tracker"]["type"] in ["bytetrack", "botsort"]
    is_valid, errors = validate_tracking_config(cfg)
    assert is_valid, f"Validation errors: {errors}"


def test_load_benchmark_config():
    cfg = load_config("configs/benchmark.yaml")
    assert "models" in cfg
    assert "resolutions" in cfg
    is_valid, errors = validate_benchmark_config(cfg)
    assert is_valid, f"Validation errors: {errors}"


def test_load_robustness_config():
    cfg = load_config("configs/robustness.yaml")
    assert "experiments" in cfg
    is_valid, errors = validate_robustness_config(cfg)
    assert is_valid, f"Validation errors: {errors}"


def test_invalid_detection_config():
    invalid_cfg = {
        "model": {"name": "yolov8n"},
        "inference": {
            "conf_threshold": 2.5,  # Out of range (0-1)
            "iou_threshold": -0.1,  # Out of range (0-1)
            "imgsz": -640,          # Negative
        }
    }
    is_valid, errors = validate_detection_config(invalid_cfg)
    assert not is_valid
    assert len(errors) >= 3
