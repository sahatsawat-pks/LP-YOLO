# LP-YOLO — License Plate Detection with YOLOv11

A license plate detection project fine-tuned on the [LP2024 dataset](https://universe.roboflow.com/yolo-workshop-2024-u3o9l/lp2024-4jp3w/dataset/1) using **YOLO11n** (Ultralytics).

---

## Results

| Metric | Value |
|---|---|
| Precision | 0.973 |
| Recall | 0.925 |
| mAP@50 | **0.974** |
| mAP@50-95 | 0.730 |

---

## Dataset

- **Source**: [Roboflow Universe — LP2024](https://universe.roboflow.com/yolo-workshop-2024-u3o9l/lp2024-4jp3w/dataset/1)
- **License**: CC BY 4.0
- **Class**: `LicensePlate` (1 class)
- **Splits**: `train/`, `valid/`, `test/`

---

## Project Structure

```
LP-YOLO/
├── LP_YOLO.ipynb          # Main notebook (download, tune, train, evaluate)
├── yolo11n.pt             # Pretrained YOLO11n base model
├── LP/
│   ├── data.yaml          # Dataset config
│   ├── train/images/      # Training images & labels
│   ├── valid/images/      # Validation images & labels
│   └── test/images/       # Test images & labels
└── runs/detect/
    ├── tune/              # Hyperparameter tuning results
    │   ├── best_hyperparameters.yaml
    │   └── tune_results.csv
    └── train/             # Training run artifacts
        ├── args.yaml
        ├── results.csv
        └── weights/
            └── best.pt    # Best trained model weights
```

---

## Setup

**1. Install dependencies**

```bash
pip install ultralytics roboflow
```

**2. Download the dataset**

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("yolo-workshop-2024-u3o9l").project("lp2024-4jp3w")
version = project.version(1)
dataset = version.download("yolov11")
```

---

## Usage

Open and run [LP_YOLO.ipynb](LP_YOLO.ipynb) in order:

### 1. Hyperparameter Tuning

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.tune(
    data="LP/data.yaml",
    epochs=20,
    iterations=30,
    optimizer="SGD",
    device="mps"   # use "cuda" for GPU, "cpu" otherwise
)
```

### 2. Training

```python
model.train(
    data="LP/data.yaml",
    epochs=100,
    imgsz=640,
    device="mps",
    patience=50
)
```

### 3. Evaluation

```python
model = YOLO("runs/detect/train/weights/best.pt")

metrics = model.val(
    data="LP/data.yaml",
    imgsz=640,
    batch=16,
    conf=0.25,
    iou=0.7,
    device="mps"
)
```

---

## Training Configuration

| Parameter | Value |
|---|---|
| Base model | yolo11n.pt |
| Epochs | 30 (early stop) |
| Image size | 640 × 640 |
| Batch size | 16 |
| Optimizer | AdamW |
| Device | MPS (Apple Silicon) |
| Patience | 100 |

---

## License

Dataset licensed under **CC BY 4.0**. See [LP/README.roboflow.txt](LP/README.roboflow.txt) for details.
