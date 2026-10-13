# AeroTrack: Computer Vision Methodology & Class Semantics

## 1. Object Detection Architecture: YOLOv8

AeroTrack uses the **YOLOv8** family of single-stage convolutional detectors developed by Ultralytics. The architecture consists of three primary stages:
1. **Backbone (Modified CSPDarknet53)**: Extracts multi-scale feature hierarchies ($C_3, C_4, C_5$) via convolutional layers and $C_2f$ (Cross-Stage Partial with two convolutions) blocks.
2. **Neck (PAN-FPN)**: Path Aggregation Network combined with a Feature Pyramid Network. Fuses high-level semantic abstractions with low-level spatial detail via bottom-up and top-down pathways.
3. **Decoupled Head**: Unlike earlier YOLO versions (YOLOv3–v5) which predicted bounding box coordinates, objectness, and class logits jointly from a single convolutional branch, YOLOv8 decouples classification and bounding-box regression into separate sub-networks:
   - **Classification Branch**: Binary Cross-Entropy Loss ($\mathcal{L}_{cls} = \text{BCE}$).
   - **Bounding Box Regression Branch**: Distribution Focal Loss ($\mathcal{L}_{DFL}$) combined with Complete IoU Loss ($\mathcal{L}_{CIoU}$).

$$\mathcal{L}_{total} = \lambda_{box}\mathcal{L}_{CIoU} + \lambda_{cls}\mathcal{L}_{BCE} + \lambda_{dfl}\mathcal{L}_{DFL}$$

---

## 2. COCO Pretraining vs. VisDrone Fine-Tuning: Critical Distinctions

In computer vision engineering interviews, confusing pretrained dataset vocabulary with domain-specific dataset classes is a critical error. AeroTrack enforces strict domain separation:

```mermaid
graph TD
    subgraph Pretrained_COCO ["Stock Ultralytics Weights (yolov8n.pt)"]
        A[Trained on MS COCO: 80 Classes] --> B[Ground-Level Camera Perspective]
        B --> C[Large, Centered Targets: ~200x200 px avg]
        C --> D[Outputs: 'person', 'car', 'bus', 'truck', etc.]
    end

    subgraph VisDrone_Aerial ["VisDrone Benchmark Domain"]
        E[Evaluates 10 Drone Categories] --> F[High-Altitude UAV Perspective]
        F --> G[Microscopic Targets: < 32x32 px on avg]
        G --> H[Outputs: 'pedestrian', 'people', 'van', 'awning-tricycle', etc.]
    end

    D -.->|CANNOT Relabel Synthetically| H
    D ==>|Requires Supervised Fine-Tuning (nc=10)| H
```

### Why Pretrained COCO Models Cannot Simply Be "Relabeled":
1. **Semantic Divergence**:
   - COCO has **no concept of "van"**; vans are often classified as `truck` or `car`.
   - COCO has **no concept of "awning-tricycle" or "tricycle"**; three-wheelers are misclassified as `motorcycle` or `bicycle`.
   - COCO groups all humans under a single class `person`. VisDrone strictly differentiates between `pedestrian` (standing/walking) and `people` (crowds, seated, non-upright).
2. **Scale Distribution Mismatch**:
   - COCO training images are dominated by large objects occupying $15\% - 40\%$ of the image area.
   - VisDrone objects often occupy less than $0.1\%$ of the frame.
3. **The Relabeling Fallacy**:
   - Mapping COCO class 0 (`person`) to VisDrone class 0 (`pedestrian`) and COCO class 1 (`bicycle`) to VisDrone class 1 (`people`) produces nonsensical evaluation outputs because class index 1 in COCO is a two-wheeled vehicle, whereas class index 1 in VisDrone is a group of human beings!
4. **AeroTrack Enforcement**:
   - AeroTrack inspects `model.names` at runtime.
   - If a model is loaded with 80 classes, it is tagged as `COCO80` and outputs genuine COCO labels.
   - If evaluated against VisDrone ground-truth, the pipeline issues an explicit domain notice and refuses to calculate fraudulent mAP scores.

---

## 3. Coordinate Systems & Normalization

AeroTrack supports three validated coordinate representations:
1. **Pixel Absolute (`bbox_xyxy`)**: $[x_1, y_1, x_2, y_2]$ where $(x_1, y_1)$ is the top-left corner and $(x_2, y_2)$ is the bottom-right corner. Used for OpenCV visualization.
2. **Pixel Dimensions (`bbox_xywh`)**: $[x_1, y_1, w, h]$ where $w = x_2 - x_1$ and $h = y_2 - y_1$. Used for MOT tracking state vectors.
3. **Normalized Centroid (`bbox_normalized`)**: $[x_c, y_c, w_n, h_n]$ in relative coordinates $[0.0, 1.0]$. Used for YOLO dataset training labels and resolution-invariant spatial comparisons:
   $$x_c = \frac{x_1 + w/2}{W}, \quad y_c = \frac{y_1 + h/2}{H}, \quad w_n = \frac{w}{W}, \quad h_n = \frac{h}{H}$$

All coordinates are rigorously validated in `Detection.__post_init__` to prevent negative values, inverted corners ($x_1 > x_2$), and non-finite NaN/Inf numbers.

---

## 4. Operational Commands (Windows PowerShell)

### Run Image Inference with Pretrained YOLO
```powershell
# Run detection on aerial sample with default parameters:
.\.venv\Scripts\python.exe scripts\run_image_detection.py --image data\samples\sample_aerial.jpg

# Run detection with custom confidence and resolution on test vehicles:
.\.venv\Scripts\python.exe scripts\run_image_detection.py `
    --image data\samples\test_vehicles.jpg `
    --conf 0.35 `
    --imgsz 640 `
    --save-csv

# Run automated tests:
.\.venv\Scripts\python.exe -m pytest -v
```
