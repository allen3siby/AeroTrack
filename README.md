# AeroTrack: Real-Time UAV Perception & Multi-Object Tracking

[![Status: Work in Progress](https://img.shields.io/badge/Status-Work%20in%20Progress-orange.svg)](#project-status--roadmap)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework: PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Detector: YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-blueviolet.svg)](https://docs.ultralytics.com/)
[![Tests: 62 Passing](https://img.shields.io/badge/Tests-62%20Passing-brightgreen.svg)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> [!IMPORTANT]
> **Active Work in Progress (WIP):** AeroTrack is an ongoing computer vision engineering and research project currently under active development by [Allen Sebastian Siby](https://github.com/allen3siby). The core modular architecture, YOLOv8 image/video detection pipelines, VisDrone dataset validation & conversion suite, and ByteTrack multi-object tracking engine are implemented and tested. Formal mAP/latency benchmarking, camera-motion-compensated tracking (BoT-SORT), synthetic optical flight degradation sweeps, and the interactive Streamlit dashboard are actively being built. Expect iterative updates and evolving APIs.

AeroTrack is a modular computer vision pipeline designed for **real-time aerial object detection, multi-object tracking (MOT), and optical robustness evaluation** in unmanned aerial vehicle (UAV) imagery. Built around the [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) aerial perception domain, it separates core inference and tracking engines from presentation layers so every workflow runs cleanly from CLI scripts or Python APIs on both GPU and CPU hardware.

---

## Table of Contents

- [Overview & Key Capabilities](#overview--key-capabilities)
- [Project Status & Roadmap](#project-status--roadmap)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Usage (CLI Pipelines)](#usage-cli-pipelines)
- [Testing](#testing)
- [Documentation](#documentation)
- [License](#license)

---

## Overview & Key Capabilities

Aerial perception from moving drones differs fundamentally from ground-level computer vision: targets frequently span fewer than `32x32` pixels, objects cluster densely in urban corridors, and rapid UAV ego-motion introduces blur and occlusion. AeroTrack addresses these challenges through:

- **Aerial Object Detection (`aerotrack.detection`)**: Configurable YOLOv8 inference wrapper supporting FP32/FP16 execution, explicit COCO-80 vs. VisDrone-10 domain vocabulary handling, validated coordinate representations (`xyxy`, `xywh`, normalized), and stage-level timing breakdowns (preprocess, forward pass, postprocess).
- **Multi-Object Tracking (`aerotrack.tracking`)**: Two-stage **ByteTrack** Kalman + IoU association recovering occluded, temporary low-confidence aerial targets while maintaining persistent track IDs and historical centroid trajectories.
- **Video Ingestion & Export (`aerotrack.video`)**: Frame-strided video reader, annotated MP4 writer with bounding boxes and trajectory trails, and structured per-frame JSON/CSV telemetry exports.
- **VisDrone Dataset Tooling (`aerotrack.data`)**: Automated image-annotation integrity validation, VisDrone-to-YOLO normalized coordinate conversion, and COCO-standard scale/occlusion statistical profiling.
- **Hardware-Aware Reproducibility (`aerotrack.utils`)**: Runtime CPU/RAM/CUDA capability diagnostics with graceful CPU fallback, deterministic seeding, and YAML-driven experiment configs.

---

## Project Status & Roadmap

This project is developed incrementally across 10 engineering milestones:

| Milestone | Module / Capability | Status |
| :---: | :--- | :---: |
| **1** | Environment diagnostics, YAML config loader, hardware profiler, and test foundation | Completed |
| **2** | YOLOv8 single-image inference, COCO vs. VisDrone class semantics, JSON/CSV exports | Completed |
| **3** | Frame-by-frame video ingestion, annotated MP4 rendering, and throughput profiling | Completed |
| **4** | VisDrone dataset validation, YOLO label converter, and scale/occlusion statistics | Completed |
| **5** | Formal accuracy evaluation (`mAP@50`, `mAP@50:95`) and isolated vs. E2E latency benchmarks | In Progress |
| **6** | Multi-object tracking with ByteTrack (two-stage association, trajectory trails, state reset) | Completed |
| **7** | High-speed UAV optical robustness sweeps (motion blur, JPEG artifacts, downsampling, lighting) | Planned |
| **8** | Interactive Streamlit perception lab and experiment comparison dashboard | Planned |
| **9** | VisDrone fine-tuning smoke run, BoT-SORT camera motion compensation, and RT-DETR comparison | Planned |
| **10** | End-to-end integration verification, chart generation, and technical research report | Planned |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Input ["Ingestion"]
        IMG["Aerial Images"] --> IO["Readers & Validators"]
        VID["UAV Video Streams"] --> IO
        VIS["VisDrone Splits"] --> IO
    end

    subgraph Core ["Implemented Core Pipeline"]
        IO --> DET["YOLOv8 Detector"]
        DET -->|"BBoxes + Scores"| MOT["ByteTrack Tracker"]
        MOT -->|"Track IDs + Trails"| OUT["Annotated Media & JSON/CSV"]
    end

    subgraph Upcoming ["In-Progress & Planned Modules"]
        IO -.-> ROB["Optical Degradations"]
        ROB -.-> DET
        DET & MOT -.-> EVAL["mAP & Latency Benchmarks"]
        OUT & EVAL -.-> APP["Streamlit Dashboard"]
    end
```

---

## Repository Structure

```text
AeroTrack/
├── configs/                        # Experiment and pipeline YAML configurations
│   ├── detection.yaml              # Detector weights, thresholds, and target classes
│   ├── tracking.yaml               # ByteTrack & BoT-SORT association hyperparameters
│   ├── benchmark.yaml              # Model variants, resolutions, and timing protocols
│   └── robustness.yaml             # Optical degradation severities and sweep definitions
├── src/
│   └── aerotrack/                  # Core Python package
│       ├── __init__.py
│       ├── config.py               # YAML config loader, validation, and path resolution
│       ├── data/                   # Dataset validation, conversion & statistical profiling
│       │   ├── annotation_conversion.py
│       │   ├── class_mapping.py
│       │   ├── dataset_statistics.py
│       │   └── dataset_validation.py
│       ├── detection/              # Abstract detector interface & YOLOv8 engine
│       │   ├── detector.py
│       │   └── yolo_detector.py
│       ├── tracking/               # Multi-object tracking interfaces & ByteTrack
│       │   ├── tracker.py
│       │   └── bytetrack.py
│       ├── utils/                  # Hardware diagnostics, logging, deterministic seeds
│       │   ├── device.py
│       │   ├── logging_utils.py
│       │   └── reproducibility.py
│       └── video/                  # Video capture, annotated MP4 writer & pipeline runner
│           ├── pipeline.py
│           ├── video_reader.py
│           └── video_writer.py
├── scripts/                        # Standalone CLI entry points
│   ├── inspect_environment.py      # System, GPU/CPU, and dependency diagnostic tool
│   ├── run_image_detection.py      # Single-image YOLO detection & JSON/CSV export
│   ├── run_video_detection.py      # Video detection & FPS/latency profiling
│   └── run_video_tracking.py       # Video multi-object tracking with ByteTrack trails
├── tests/                          # Automated pytest suite (62 tests)
│   ├── test_bytetrack.py
│   ├── test_class_mapping.py
│   ├── test_config.py
│   ├── test_dataset.py
│   ├── test_detection_output.py
│   ├── test_device.py
│   ├── test_reproducibility.py
│   └── test_video_pipeline.py
├── data/                           # Dataset docs & lightweight sample media
│   ├── README.md                   # VisDrone provenance, categories, and split rules
│   └── samples/                    # Version-controlled sample aerial images & test clips
├── weights/                        # Model checkpoint directory (weights are gitignored)
│   └── README.md                   # Supported architectures and licensing notes
├── outputs/                        # Runtime detections, tracked videos & logs (gitignored)
│   └── README.md                   # Output directory layout
├── docs/                           # Design specifications & technical notes
│   ├── architecture.md             # System architecture and component specifications
│   ├── methodology.md              # YOLOv8 heads, COCO vs. VisDrone semantics & math
│   └── internship_learning_notes.md# Deep-dive notes on UAV perception & benchmarking
├── .env.example                    # Environment variable template
├── pyproject.toml                  # Package metadata, optional extras, pytest & ruff config
├── requirements.txt                # Pinned development dependencies
└── LICENSE                         # MIT License
```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/allen3siby/AeroTrack.git
cd AeroTrack
```

### 2. Create & Activate a Virtual Environment (Python 3.10+)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

> [!TIP]
> For NVIDIA GPU acceleration on Windows or Linux, install the CUDA-enabled PyTorch build matching your driver before or after installing `requirements.txt` (see [pytorch.org/get-started](https://pytorch.org/get-started/locally/)). AeroTrack automatically detects available hardware and falls back cleanly to CPU when CUDA is unavailable.

### 4. Configure Environment Variables (Optional)

```bash
cp .env.example .env
```

---

## Usage (CLI Pipelines)

### 1. Inspect System & Hardware Environment
Checks Python, OS, RAM, PyTorch/CUDA compatibility, and workspace paths:
```bash
python scripts/inspect_environment.py
```

### 2. Run Single-Image Aerial Detection
Runs YOLOv8 inference on a sample aerial frame, saves an annotated image, and exports structured JSON/CSV detection records:
```bash
python scripts/run_image_detection.py --image data/samples/sample_aerial.jpg --save-csv
```

### 3. Run Video Detection & Throughput Profiling
Processes an aerial video stream frame-by-frame and outputs an annotated MP4 alongside latency/FPS metrics:
```bash
python scripts/run_video_detection.py --video data/samples/sample_uav_video.mp4 --stride 1 --save-csv
```

### 4. Run Multi-Object Tracking (ByteTrack)
Tracks multiple targets across frames with two-stage ByteTrack association, persistent IDs, and trajectory trails:
```bash
python scripts/run_video_tracking.py --video data/samples/synthetic_uav_tracking_test.mp4 --config configs/tracking.yaml
```

*Note: Place `yolov8n.pt` inside `weights/` (or pass `--weights yolov8n.pt` to allow Ultralytics to fetch official weights on first run).*

---

## Testing

Run the automated test suite from the project root:

```bash
pytest -v
```

All **62 unit and pipeline tests** run offline using deterministic fixtures and mocked/lightweight components (covering configuration validation, coordinate math, VisDrone annotation parsing & conversion, dataset statistics, video I/O, and ByteTrack association/lifecycle).

---

## Documentation

Detailed technical documentation is maintained in [`docs/`](docs/):

- [**System Architecture**](docs/architecture.md) — Dataflow diagrams, module responsibilities, and design constraints.
- [**Methodology & Class Semantics**](docs/methodology.md) — YOLOv8 decoupled head formulation, coordinate normalization math, and why COCO-80 weights cannot be naively relabeled as VisDrone-10.
- [**Technical & Theoretical Notes**](docs/internship_learning_notes.md) — Deep dive into small-object feature vanishing, ByteTrack vs. SORT/BoT-SORT, synthetic vs. physical flight degradations, and fair GPU benchmarking.
- [**Data Guide**](data/README.md) · [**Weights Guide**](weights/README.md) · [**Outputs Guide**](outputs/README.md)

---

## License

This project is licensed under the [MIT License](LICENSE).

**Author:** [Allen Sebastian Siby](https://github.com/allen3siby)
