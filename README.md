# AeroTrack: Robust Real-Time UAV Perception and Tracking

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Framework: PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![YOLO: Ultralytics](https://img.shields.io/badge/YOLOv8-Ultralytics-blueviolet.svg)](https://docs.ultralytics.com/)
[![Tests: Pytest](https://img.shields.io/badge/Tests-Passing-brightgreen.svg)](https://pytest.org/)

AeroTrack is an end-to-end, research-grade computer vision pipeline designed for real-time aerial object detection, multi-object tracking, and optical robustness evaluation in unmanned aerial vehicle (UAV) scenarios.

---

## 1. Project Capabilities

1. **Aerial Object Detection**: High-speed inference on aerial imagery using state-of-the-art YOLOv8 architectures tailored for small, multi-scale targets.
2. **Multi-Object Tracking (MOT)**: Robust trajectory tracking using **ByteTrack** (two-stage association recovering occluded objects) and **BoT-SORT** (incorporating camera motion compensation).
3. **High-Speed Imaging Robustness**: Systematic stress testing against optical flight degradations (motion blur, frame subsampling, resolution downscaling, compression artifacts, lighting extremes).
4. **Fair Latency & Throughput Benchmarking**: Hardware-aware measurement protocols that separate model-only forward passes from end-to-end video decoding and rendering.
5. **Reproducible Experimentation**: Unified configuration management (`configs/`), structured JSON/CSV logging, and deterministic seed control.
6. **Decoupled Architecture**: All perception and evaluation algorithms are accessible via clean CLI scripts and modular Python APIs, with an interactive **Streamlit** dashboard for live demonstrations.

---

## 2. Directory Structure

```text
AeroTrack/
├── configs/                  # Experiment and pipeline YAML configurations
│   ├── detection.yaml        # YOLO detector, thresholds, and target classes
│   ├── tracking.yaml         # ByteTrack & BoT-SORT association settings
│   ├── benchmark.yaml        # Model variants, resolutions, and timing protocol
│   └── robustness.yaml       # Degradation types, severities, and sweeps
├── src/
│   └── aerotrack/            # Core package
│       ├── __init__.py
│       ├── config.py         # Config loading, validation, and path resolution
│       ├── utils/            # Hardware inspection, logging, reproducibility
│       │   ├── device.py
│       │   ├── logging_utils.py
│       │   └── reproducibility.py
│       ├── data/             # [Milestone 4] Validation, conversion & stats
│       ├── detection/        # [Milestones 2 & 9] YOLOv8 and RT-DETR detectors
│       ├── tracking/         # [Milestone 6] ByteTrack & BoT-SORT trackers
│       ├── video/            # [Milestone 3] Video IO & real-time pipeline
│       ├── robustness/       # [Milestone 7] Synthetic optical degradation suite
│       ├── evaluation/       # [Milestone 5] Accuracy and latency benchmarks
│       └── reporting/        # [Milestone 10] Chart generation & report export
├── scripts/                  # Standalone CLI entry points
│   ├── inspect_environment.py # System, GPU & dependency diagnostic tool
│   ├── run_image_detection.py # Single image YOLO perception & structured export
│   └── ...                   # [Subsequent milestone scripts]
├── tests/                    # Automated pytest test suite
│   ├── test_class_mapping.py # VisDrone vs COCO vocabulary and indexing tests
│   ├── test_config.py        # Configuration loading and schema validation
│   ├── test_detection_output.py # Coordinate validation, JSON/CSV exports, mocked inference
│   ├── test_device.py        # Hardware detection & fallback tests
│   └── test_reproducibility.py # Seed consistency and determinism tests
├── data/                     # VisDrone datasets and samples (see data/README.md)
│   └── samples/              # Test fixtures (sample_aerial.jpg, test_vehicles.jpg)
├── weights/                  # Model weights storage (see weights/README.md)
│   └── yolov8n.pt            # Pretrained genuine weights (gitignored)
├── outputs/                  # Annotated media, benchmark CSVs, logs
│   └── detections/           # Output annotated images, JSON records, CSV tables
└── docs/                     # Engineering design and interview defense guides
    ├── architecture.md       # Pipeline architecture & dataflow diagrams
    ├── methodology.md        # Detection heads, COCO vs VisDrone differences, coordinate math
    └── internship_learning_notes.md # Theoretical defense notes for interviews
```

---

## 3. Quickstart Guide

### Step 1: Initialize Virtual Environment (Python 3.11)
```powershell
# Using uv (fastest):
uv venv --python 3.11 .venv
.\.venv\Scripts\activate
```

### Step 2: Install Dependencies
```powershell
# Install pinned dependencies:
pip install -r requirements.txt
```

### Step 3: Inspect Environment & Hardware
```powershell
python scripts/inspect_environment.py
```

### Step 4: Run Automated Tests
```powershell
pytest -v
```

### Step 5: Run Image Detection
```powershell
python scripts/run_image_detection.py --image data/samples/sample_aerial.jpg --save-csv
```

### Step 6: Run Video Detection & Throughput Profiling
```powershell
python scripts/run_video_detection.py --video data/samples/sample_uav_video.mp4 --stride 1 --save-csv
```

---

## 4. Development Roadmap

- [x] **Milestone 1**: Inspect environment, establish modular skeleton, configs, device profiler, and test foundation.
- [x] **Milestone 2**: Pretrained YOLO image inference with VisDrone class mapping and export records.
- [x] **Milestone 3**: Video stream ingestion, frame processing, and annotated video writer.
- [ ] **Milestone 4**: VisDrone sample validation, annotation converter, and aerial dataset statistics.
- [ ] **Milestone 5**: Model accuracy evaluation (mAP) and rigorous latency benchmarking.
- [ ] **Milestone 6**: Multi-object tracking with ByteTrack and BoT-SORT.
- [ ] **Milestone 7**: High-speed imaging robustness sweeps (motion blur, compression, illumination).
- [ ] **Milestone 8**: Streamlit interactive perception lab and experiment history dashboard.
- [ ] **Milestone 9**: Short smoke-training run and RT-DETR detector comparison.
- [ ] **Milestone 10**: End-to-end integration verification, technical report, and research documentation.
