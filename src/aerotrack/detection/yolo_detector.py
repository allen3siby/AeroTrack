"""YOLOv8 Aerial Object Detector for AeroTrack.

Implements genuine Ultralytics YOLOv8 inference, vocabulary inspection,
latency profiling, coordinate normalization, and failure handling.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from aerotrack.data.class_mapping import (
    detect_model_vocabulary,
    validate_vocabulary_compatibility,
)
from aerotrack.detection.detector import BaseDetector, Detection, DetectionResult
from aerotrack.utils.device import select_optimal_device
from aerotrack.utils.logging_utils import get_logger

logger = get_logger("detector.yolo")


class YOLODetector(BaseDetector):
    """Ultralytics YOLOv8 detection engine with VisDrone vocabulary validation."""

    def __init__(
        self,
        weights_path: str | Path = "weights/yolov8n.pt",
        device: str = "auto",
        target_dataset: str = "visdrone",
    ) -> None:
        """Initialize the YOLO detector.

        Args:
            weights_path: Path or identifier for YOLO model weights.
            device: Compute device ('auto', 'cuda', 'cuda:0', 'cpu', 'mps').
            target_dataset: Target dataset domain ('visdrone' or 'coco') to validate
                vocabulary compatibility.
        """
        self.requested_device = device
        self.device = select_optimal_device(device)
        self.target_dataset = target_dataset
        self.model: Any = None
        self.weights_path: str = str(weights_path)
        self.vocabulary_type: str = "unknown"
        self.class_names: dict[int, str] = {}
        self.vocab_warning: str | None = None

        self.load_weights(weights_path)

    def load_weights(self, weights_path: str | Path) -> None:
        """Load genuine YOLO weights from disk or official release.

        Args:
            weights_path: Model weights file path.

        Raises:
            FileNotFoundError: If weights file cannot be found and is not an official model name.
            RuntimeError: If model cannot be loaded.
        """
        path = Path(weights_path)
        standard_models = [
            "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
            "yolov9c.pt", "yolov9e.pt", "yolov10n.pt", "yolov10s.pt",
        ]

        resolved_path: str
        if path.is_file():
            resolved_path = str(path.resolve())
        elif path.name in standard_models and Path("weights").joinpath(path.name).is_file():
            resolved_path = str(Path("weights").joinpath(path.name).resolve())
        elif path.name in standard_models:
            # Standard model identifier allowed for on-demand fetch
            resolved_path = path.name
        else:
            raise FileNotFoundError(
                f"Model weights file not found: {weights_path}. "
                "AeroTrack requires genuine weights and will not fabricate detections."
            )

        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "Ultralytics package is not installed. Install with: pip install ultralytics"
            ) from e

        logger.info(f"Loading YOLO weights from: {resolved_path} onto {self.device}")
        self.model = YOLO(resolved_path)
        self.weights_path = resolved_path

        # Inspect model class names and vocabulary
        if hasattr(self.model, "names") and isinstance(self.model.names, (dict, list)):
            self.class_names = (
                self.model.names
                if isinstance(self.model.names, dict)
                else {i: name for i, name in enumerate(self.model.names)}
            )
            self.vocabulary_type = detect_model_vocabulary(self.class_names)
        else:
            self.vocabulary_type = "unknown"

        # Check domain alignment between model classes and target evaluation
        is_compat, vocab_msg = validate_vocabulary_compatibility(
            self.vocabulary_type, self.target_dataset
        )
        if not is_compat:
            self.vocab_warning = vocab_msg
            logger.warning(f"Vocabulary Notice: {vocab_msg}")
        else:
            logger.info(f"Vocabulary Confirmed: {vocab_msg}")

    def predict(
        self,
        image: np.ndarray | str | Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        half: bool = False,
        classes: list[int] | None = None,
    ) -> DetectionResult:
        """Run object detection on an image input.

        Args:
            image: Image file path or NumPy array (RGB/BGR, shape HxWxC).
            conf_threshold: Confidence filtering threshold in [0, 1].
            iou_threshold: Non-Maximum Suppression (NMS) IoU threshold.
            imgsz: Input inference resolution.
            half: Use FP16 half-precision on CUDA.
            classes: Optional list of class IDs to filter.

        Returns:
            DetectionResult: Structured detection output with latency profiling.

        Raises:
            FileNotFoundError: If image file path does not exist.
            ValueError: If input format is invalid.
        """
        if self.model is None:
            raise RuntimeError("Model is not initialized. Call load_weights first.")

        source_path: str | None = None
        img_h: int
        img_w: int

        if isinstance(image, (str, Path)):
            img_path = Path(image)
            if not img_path.is_file():
                raise FileNotFoundError(f"Input image file not found: {img_path}")
            source_path = str(img_path.resolve())

            # Read dimensions without full decoding if possible, or using cv2/PIL
            try:
                import cv2
                cv_img = cv2.imread(str(img_path))
                if cv_img is None:
                    raise ValueError(f"Could not decode image at: {img_path}")
                img_h, img_w = cv_img.shape[:2]
                predict_input: Any = str(img_path)
            except ImportError:
                from PIL import Image
                with Image.open(img_path) as pil_img:
                    img_w, img_h = pil_img.size
                predict_input = str(img_path)
        elif isinstance(image, np.ndarray):
            if image.ndim != 3:
                raise ValueError(f"Expected 3-channel image array, got shape {image.shape}")
            img_h, img_w = image.shape[:2]
            predict_input = image
        else:
            raise ValueError(f"Unsupported image input type: {type(image)}")

        # Run genuine Ultralytics inference
        predict_kwargs: dict[str, Any] = {
            "source": predict_input,
            "conf": conf_threshold,
            "iou": iou_threshold,
            "imgsz": imgsz,
            "device": self.device,
            "classes": classes,
            "verbose": False,
        }
        if half and self.device.startswith("cuda"):
            predict_kwargs["half"] = True

        results = self.model.predict(**predict_kwargs)

        first_res = results[0]

        # Extract timing profiles
        speed = getattr(first_res, "speed", {})
        prep_ms = float(speed.get("preprocess", 0.0))
        inf_ms = float(speed.get("inference", 0.0))
        post_ms = float(speed.get("postprocess", 0.0))

        detections: list[Detection] = []
        boxes = first_res.boxes

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                cls_name = self.class_names.get(cls_id, f"class_{cls_id}")

                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                x1, y1, x2, y2 = xyxy

                # Bound coordinates strictly to image boundaries to avoid numerical drift
                x1 = max(0.0, min(float(img_w), x1))
                y1 = max(0.0, min(float(img_h), y1))
                x2 = max(x1, min(float(img_w), x2))
                y2 = max(y1, min(float(img_h), y2))

                w = x2 - x1
                h = y2 - y1

                # Normalized coordinates [x_center, y_center, w, h] in [0, 1]
                xc_norm = min(1.0, max(0.0, (x1 + w / 2.0) / img_w)) if img_w > 0 else 0.0
                yc_norm = min(1.0, max(0.0, (y1 + h / 2.0) / img_h)) if img_h > 0 else 0.0
                w_norm = min(1.0, max(0.0, w / img_w)) if img_w > 0 else 0.0
                h_norm = min(1.0, max(0.0, h / img_h)) if img_h > 0 else 0.0

                det = Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox_xyxy=[x1, y1, x2, y2],
                    bbox_xywh=[x1, y1, w, h],
                    bbox_normalized=[xc_norm, yc_norm, w_norm, h_norm],
                )
                detections.append(det)

        model_name = getattr(self.model, "overrides", {}).get("model", Path(self.weights_path).stem)

        return DetectionResult(
            source_path=source_path,
            image_height=img_h,
            image_width=img_w,
            model_name=str(model_name),
            weights_path=self.weights_path,
            vocabulary_type=self.vocabulary_type,
            device=self.device,
            preprocess_time_ms=prep_ms,
            inference_time_ms=inf_ms,
            postprocess_time_ms=post_ms,
            detections=detections,
        )

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata, parameter counts, and class dictionary."""
        params_count = 0
        if hasattr(self.model, "model") and hasattr(self.model.model, "parameters"):
            params_count = sum(p.numel() for p in self.model.model.parameters())

        return {
            "weights_path": self.weights_path,
            "device": self.device,
            "parameters": params_count,
            "parameters_millions": round(params_count / 1e6, 2),
            "vocabulary_type": self.vocabulary_type,
            "target_dataset": self.target_dataset,
            "classes_count": len(self.class_names),
            "class_names": self.class_names,
            "vocabulary_warning": self.vocab_warning,
        }
