"""Configuration management module for AeroTrack.

Handles YAML loading, environment overrides, schema validation,
and workspace path resolution.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Locate the root directory of the AeroTrack project.

    Searches upward from the current file for marker files (pyproject.toml or .git).
    Falls back to current working directory if markers are not found.
    """
    current = Path(__file__).resolve().parent
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").is_file() or (parent / "configs").is_dir():
            return parent
    return Path.cwd()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration file and apply optional overrides.

    Args:
        config_path: Path to YAML config file (absolute or relative to project root).
        overrides: Dictionary of key-value pairs to override in the loaded config.

    Returns:
        dict: Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file cannot be found.
        ValueError: If the file is not a valid YAML mapping.
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = get_project_root() / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path} (Resolved from project root: {get_project_root()})"
        )

    with open(path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    if config_data is None:
        config_data = {}

    if not isinstance(config_data, dict):
        raise ValueError(f"Config file {path} must contain a dictionary/mapping, got {type(config_data)}")

    if overrides:
        config_data = _deep_merge(config_data, overrides)

    # Allow environment variable override for device if defined
    env_device = os.getenv("AEROTRACK_DEVICE")
    if env_device and "model" in config_data and isinstance(config_data["model"], dict):
        config_data["model"]["device"] = env_device

    return config_data


def validate_detection_config(cfg: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate schema and value constraints for detection configuration."""
    errors: list[str] = []
    
    if "model" not in cfg or not isinstance(cfg["model"], dict):
        errors.append("Missing or invalid 'model' block.")
    else:
        m = cfg["model"]
        if "name" not in m:
            errors.append("Missing 'model.name'.")
        if "weights" not in m:
            errors.append("Missing 'model.weights'.")

    if "inference" not in cfg or not isinstance(cfg["inference"], dict):
        errors.append("Missing or invalid 'inference' block.")
    else:
        inf = cfg["inference"]
        conf = inf.get("conf_threshold")
        if conf is None or not (0.0 <= float(conf) <= 1.0):
            errors.append("Invalid 'inference.conf_threshold': must be between 0.0 and 1.0.")
        iou = inf.get("iou_threshold")
        if iou is None or not (0.0 <= float(iou) <= 1.0):
            errors.append("Invalid 'inference.iou_threshold': must be between 0.0 and 1.0.")
        imgsz = inf.get("imgsz")
        if imgsz is None or int(imgsz) <= 0:
            errors.append("Invalid 'inference.imgsz': must be a positive integer.")

    return len(errors) == 0, errors


def validate_tracking_config(cfg: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate schema and value constraints for tracking configuration."""
    errors: list[str] = []
    
    if "tracker" not in cfg or not isinstance(cfg["tracker"], dict):
        errors.append("Missing or invalid 'tracker' block.")
    else:
        t = cfg["tracker"]
        tracker_type = t.get("type")
        if tracker_type not in ["bytetrack", "botsort"]:
            errors.append(f"Unsupported tracker type: '{tracker_type}'. Must be 'bytetrack' or 'botsort'.")

    return len(errors) == 0, errors


def validate_benchmark_config(cfg: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate schema and value constraints for benchmark configuration."""
    errors: list[str] = []
    
    if "models" not in cfg or not isinstance(cfg["models"], list) or len(cfg["models"]) == 0:
        errors.append("'models' must be a non-empty list.")
    if "resolutions" not in cfg or not isinstance(cfg["resolutions"], list) or len(cfg["resolutions"]) == 0:
        errors.append("'resolutions' must be a non-empty list.")

    return len(errors) == 0, errors


def validate_robustness_config(cfg: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate schema and value constraints for robustness configuration."""
    errors: list[str] = []
    
    if "experiments" not in cfg or not isinstance(cfg["experiments"], dict):
        errors.append("Missing or invalid 'experiments' block.")

    return len(errors) == 0, errors
