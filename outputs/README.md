# AeroTrack Outputs Directory

## Directory Layout
All runtime outputs, benchmark evaluations, annotated visual artifacts, and experiment registries are saved here.

```text
outputs/
├── README.md               # Layout and artifact documentation (tracked)
├── detections/             # Annotated images & structured detection JSON/CSV records
├── tracking/               # Annotated video files (.mp4) and object trajectory logs
├── robustness/             # Degraded image/video variants and robustness curves
├── benchmarks/             # Latency, FPS, and throughput benchmark measurements
├── reports/                # Generated technical evaluation reports and charts
└── logs/                   # System diagnostic and execution logs
```

## Reproducibility & Retention
- All output directories are excluded from Git version control via `.gitignore`.
- Every generated experiment result includes an execution timestamp, configuration snapshot, hardware profile, and random seed to enable bitwise or statistical reproduction.
