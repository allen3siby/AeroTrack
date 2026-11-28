# AeroTrack: System Architecture & Design Specification

## 1. High-Level Pipeline Architecture

AeroTrack is structured as a decoupled, modular perception stack for aerial robotics. The core computer vision engines operate completely independently of any user interface, enabling both headless CLI batch execution and interactive Streamlit demonstration.

```mermaid
flowchart TD
    subgraph Input ["Data & Ingestion Layer"]
        A1[Single Aerial Image] --> V[Video & Image Reader]
        A2[UAV Video Stream] --> V
        A3[VisDrone Dataset Splits] --> V
    end

    subgraph Perception ["Core Perception Pipeline"]
        V --> D[Detection Engine\n(YOLOv8 / RT-DETR)]
        D -->|BBoxes + Conf + Class| T[Multi-Object Tracker\n(ByteTrack / BoT-SORT)]
        T -->|Track IDs + Trajectories| P[Video Annotator & Exporter]
    end

    subgraph Robustness ["Simulation & Stress Testing"]
        V -.-> R[Robustness Module\n(Motion Blur, Downsample, JPEG, Lighting)]
        R --> D
    end

    subgraph Evaluation ["Benchmarking & Reporting"]
        D & T --> M[Metrics Evaluator\n(mAP, Latency, FPS, MOTA/IDF1)]
        M --> REG[Experiment Registry\n(JSON / CSV Logs)]
        REG --> REP[Report Generator\n(Charts, Markdown Report)]
    end

    subgraph Presentation ["Presentation Layer"]
        REG & P --> UI[Streamlit Interactive App]
        REG & P --> CLI[Headless CLI Scripts]
    end
```

---

## 2. Component Breakdown

### A. Data Layer (`aerotrack.data`)
- **`dataset_validation.py`**: Verifies image-annotation pairs, checks bounding box ranges `[0, 1]`, and validates class ID boundaries.
- **`annotation_conversion.py`**: Converts raw VisDrone format (`[bbox_left, bbox_top, bbox_width, bbox_height, score, category, ...]`) into normalized YOLO bounding box coordinates (`[class, x_center, y_center, width, height]`).
- **`dataset_statistics.py`**: Calculates class distributions, bounding box area distributions (small, medium, large according to MS COCO definitions), and aspect ratio histograms.

### B. Detection Layer (`aerotrack.detection`)
- **`detector.py`**: Abstract base class (`BaseDetector`) establishing standard inference signatures (`detect_image`, `detect_batch`, `load_weights`).
- **`yolo_detector.py`**: Ultralytics YOLOv8 wrapper managing FP32/FP16 precision, configurable NMS IoU/confidence thresholds, and inference timing breakdown (preprocess, forward, postprocess).
- **`rtdetr_detector.py`**: Optional Real-Time DEtection TRansformer comparison engine.

### C. Multi-Object Tracking Layer (`aerotrack.tracking`)
- **`tracker.py`**: Base tracker interface (`BaseTracker`) enforcing state resets across video sequences.
- **`bytetrack.py`**: ByteTrack implementation. Associates high-score detections first, then uses low-score detections to recover occluded objects without creating noisy tracks.
- **`botsort.py`** *(Planned)*: BoT-SORT implementation adding Camera Motion Compensation (CMC) to handle rapid drone yaw/pitch shifts.

### D. High-Speed Imaging Robustness (`aerotrack.robustness` — *Planned*)
- **`degradations.py`**: Deterministic optical transforms simulating flight dynamics:
  - Directional motion blur (PSF convolution).
  - Downsampling & re-interpolation (bandwidth degradation).
  - Lossy JPEG compression (telemetry compression artifacts).
  - Illumination variations (glare, underexposure, cloud shadows).
  - Frame drop / subsampling (high-speed temporal decimation).
  - Gaussian sensor noise.
- **`robustness_runner.py`**: Executes parametric stress sweeps, measuring performance degradation curves across increasing severity levels.

### E. Evaluation & Benchmarking (`aerotrack.evaluation`)
- **`detection_metrics.py`**: Computes precision, recall, mAP50, and mAP50-95 using documented IoU thresholds when ground truth is provided.
- **`tracking_metrics.py`**: Calculates track duration, switch count, and formal MOT metrics (HOTA, MOTA, IDF1) when ground truth video tracks exist.
- **`latency_benchmark.py`**: Measures warm-up stabilized inference, separating model-only latency from end-to-end frame decoding/rendering latency.

---

## 3. Engineering Decisions & Constraints

1. **Decoupled Architecture**: All algorithms run via CLI or Python API with zero dependency on Streamlit.
2. **Defensive Hardware Execution**: System inspects CPU, RAM, and GPU at runtime, falling back to CPU gracefully when CUDA is missing.
3. **No Synthetic Shortcuts**: Inference executes genuine weights; missing weights or corrupted files result in explicit diagnostic messages, never mocked bounding boxes.
4. **Reproducibility Guarantee**: Every experiment registers software versions, hardware specs, configuration snapshots, and random seeds.
