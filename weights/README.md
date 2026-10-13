# AeroTrack Model Weights Directory

## 1. Supported Model Architectures
AeroTrack is architected for resource-aware aerial inference. The following weights are supported:

| Model Identifier | Architecture | Parameters | FP32 Size | Target Hardware & Role |
| :--- | :--- | :---: | :---: | :--- |
| `yolov8n.pt` | YOLOv8 Nano | 3.2M | ~6.2 MB | **Lightweight Baseline**: Real-time on laptop CPU & edge SBCs (e.g., Jetson Orin Nano, Raspberry Pi 5). |
| `yolov8s.pt` | YOLOv8 Small | 11.2M | ~22.5 MB | **Balanced Aerial Model**: Superior feature extraction for tiny objects with modest compute overhead. |
| `rtdetr-l.pt` | RT-DETR Large | 32.0M | ~64.0 MB | **Optional Transformer Comparison**: Non-maximum suppression (NMS)-free detection transformer. |

## 2. Directory Layout
```text
weights/
├── README.md               # Model weights provenance and licensing (tracked)
├── yolov8n.pt              # Downloaded on-demand (gitignored)
└── yolov8s.pt              # Downloaded on-demand (gitignored)
```

## 3. Provenance and Licensing
- **YOLOv8 Pretrained Models**: Ultralytics Inc. (AGPL-3.0 License for open-source research and education).
- **RT-DETR**: Baidu PaddleDetection / Ultralytics PyTorch port (Apache-2.0 License).
- **Custom VisDrone Checkpoints**: Any fine-tuned weights saved under `weights/visdrone_*.pt` inherit the dataset usage conditions.

## 4. Engineering Rule: Genuine Weights Only
In accordance with AeroTrack design principles:
- **No Fabricated Inference**: AeroTrack always loads and executes genuine PyTorch/Ultralytics weights.
- **Graceful Failure**: If model weights are missing or unreachable, the system displays an explicit download prompt or setup instruction rather than synthesizing mock detection outputs.
