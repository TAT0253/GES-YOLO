# GES-YOLO

Official implementation and dataset for **GES-YOLO**, a lightweight YOLOv8-based detector for real-time pavement crack detection on edge devices.

## Highlights

- **Task:** single-class pavement crack detection on a curated subset of RDD2022.
- **Architecture:** YOLOv8n backbone/neck with GhostConv blocks and ECA attention (`C2f_ECA`).
- **Loss:** SIoU bounding-box regression loss.
- **Reported results:** 76.6% mAP@0.5, 2.73 M parameters, 7.65 GFLOPs.
- **Edge deployment:** TensorRT FP16 on an NVIDIA Jetson Orin NX, 217 FPS and 4.6 ms latency.

## Repository layout

```text
GES-YOLO/
├── Datasets/
│   └── newnew_data/
│       ├── train/
│       │   ├── images/       # 6,000 images
│       │   └── labels/       # YOLO-format labels
│       └── val/
│           ├── images/       # 900 images
│           └── labels/       # YOLO-format labels
└── Source Code/
    └── ultralytics-main/     # Modified Ultralytics YOLOv8 codebase
        ├── ACE.yaml          # GES-YOLO model definition
        ├── train.py          # Training entry point
        ├── requirements.txt
        └── ultralytics/      # Model, loss, training and validation code
```

The dataset uses one class, `0: crack`. The released split contains 6,000 training images and 900 validation images. The images are derived from the public RDD2022 dataset.

## Setup

```bash
cd "Source Code/ultralytics-main"
pip install -r requirements.txt
```

Python 3.10+ with a CUDA-capable PyTorch installation is recommended.

## Training

Before running, update the absolute paths in `Source Code/ultralytics-main/train.py` and `ultralytics/cfg/datasets/Crack.yaml` so that they point to the local `ACE.yaml` and `Datasets/newnew_data` directories.

```bash
cd "Source Code/ultralytics-main"
python train.py
```

The default training configuration in `train.py` uses 200 epochs, an input size of 640 × 640, batch size 16, and a single GPU. Results are written under `runs/detect/train/`.

## Inference

After training, run inference with the resulting `best.pt`:

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
results = model.predict("path/to/image.jpg", imgsz=640, conf=0.25)
```

For edge deployment, export the trained model to ONNX/TensorRT:

```python
model.export(format="engine", imgsz=640, half=True)
```

## Results

The values reported in the paper for the full GES-YOLO model are:

| Metric | Value |
|---|---:|
| mAP@0.5 | 0.766 |
| Parameters | 2.73 M |
| GFLOPs | 7.65 |
| Jetson Orin NX + TensorRT | 217 FPS / 4.6 ms |

## Citation

If you use this code or dataset, please cite the GES-YOLO paper:

> GES-YOLO: An Efficient Object Detection Framework for Pavement Cracks on Resource-Constrained Edge Devices.

Citation details will be updated upon publication.

## License and acknowledgements

The modified Ultralytics codebase in `Source Code/ultralytics-main` is distributed under the GNU Affero General Public License v3.0; see `Source Code/ultralytics-main/LICENSE`. The dataset is derived from RDD2022; please follow the original dataset's terms of use.
