# AeroTrack Data Directory

## 1. Primary Dataset: VisDrone2019
AeroTrack uses the **VisDrone Benchmark Dataset** as its primary aerial dataset.
- **Official Repository**: [https://github.com/VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset)
- **Dataset Paper**: *VisDrone-DET2019: The Vision Meets Drone Object Detection in Images Challenge Results* (Zhu et al., ICCV Workshops 2019)
- **Sensor Modality**: High-resolution video and still images captured by various drone-mounted cameras under diverse weather and lighting conditions across 14 cities in China.

## 2. VisDrone Target Categories
VisDrone annotations contain 10 evaluated object categories:
| Class ID | Label | Description & Perception Challenge |
| :---: | :--- | :--- |
| `0` | `pedestrian` | Standing/walking persons (frequently < 15x15 pixels from high altitude) |
| `1` | `people` | Non-standing persons (sitting, lying down, crowds) |
| `2` | `bicycle` | Non-motorized two-wheelers |
| `3` | `car` | Standard sedans, hatchbacks, coupes |
| `4` | `van` | Passenger and cargo vans |
| `5` | `truck` | Heavy goods vehicles, lorries, flatbeds |
| `6` | `tricycle` | Open three-wheeled human/motor vehicles |
| `7` | `awning-tricycle` | Three-wheeled covered/cabined vehicles |
| `8` | `bus` | Public transit and coach buses |
| `9` | `motor` | Motorbikes and scooters |

*Note: Class `0` (ignored regions) and Class `11` (others) in raw VisDrone annotations are excluded or mapped according to the official VisDrone evaluation protocol.*

## 3. Directory Layout
```text
data/
├── README.md               # This provenance and format documentation
├── samples/                # Small, version-controlled aerial images & test sequences
│   └── sample_aerial.jpg
├── raw/                    # Raw downloaded VisDrone zip archives and unpacked files (gitignored)
│   ├── VisDrone2019-DET-train/
│   ├── VisDrone2019-DET-val/
│   └── VisDrone2019-DET-test-dev/
└── processed/              # YOLO-format normalized dataset (gitignored)
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

## 4. Download and Storage Policy
- **Dataset Volume**: The full VisDrone-DET dataset requires **~2.5 GB compressed** (~5 GB unpacked).
- **Automated Download Restriction**: In accordance with AeroTrack engineering guidelines, large datasets are **never downloaded automatically** without explicit user confirmation of disk availability.
- **Workflow for Small-Scale Development**: AeroTrack provides synthetic test fixtures and small aerial sample images (`data/samples/`) so that all detection, tracking, robustness, and benchmarking pipelines can be tested immediately without requiring the full multi-gigabyte dataset.

## 5. Strict Evaluation Rules
1. **Official Splits**: Preserve official `train`, `val`, and `test-dev` splits.
2. **Zero Data Leakage**: Never train, hyperparameter-tune, or calibrate thresholds on the test split.
3. **No Temporal Leakage**: Video frames from the same flight sequence must strictly belong to the same split.
4. **Aerial Ground-Truth Only**: Never substitute road-damage or generic ground-perspective datasets for aerial perception labels.
