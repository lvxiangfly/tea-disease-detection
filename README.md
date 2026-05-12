# tea-disease-detection — CA-YOLOv8n

Reference implementation for the paper:

> Lyu X., Song C., Yu Y. (2026). *Spatial-Aware Lightweight Network for
> Real-time Tea Disease Detection: A Coordinate Attention-Enhanced YOLOv8n
> Approach with Path-Decoupling Strategy.* **PLOS ONE**.

CA-YOLOv8n is a lightweight variant of YOLOv8n in which the full PAN-FPN neck
of the baseline is removed (Path-Decoupling) and a single Coordinate-Attention
block is inserted on the deepest backbone feature. The result is a 33 %
parameter reduction (3.01 M → 2.03 M) and a 24 % drop in GFLOPs (8.20 → 6.22)
while improving mAP@50 from 97.11 % to 98.89 % on the tea-leaf disease test
set.

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Dataset DOI](https://img.shields.io/badge/Dataset-10.6084%2Fm9.figshare.32253357-orange)](https://doi.org/10.6084/m9.figshare.32253357)

## Architecture

![Path-Decoupling Streamlined-Neck](docs/architecture.png)

The standard PAN-FPN neck (left) is replaced by a Coordinate-Attention block on
P5 (right). P3 and P4 backbone features are routed directly into the detection
heads. The full Ultralytics-format model definition is in
[`ca_yolov8n/CA_yolov8n.yaml`](ca_yolov8n/CA_yolov8n.yaml).

## Results (test split, 1,547 images)

| Model         | Params (M) | GFLOPs | mAP@50 (%) | mAP@50-95 (%) | Latency (ms, CPU) | FPS  |
|---------------|-----------:|-------:|-----------:|--------------:|------------------:|-----:|
| YOLOv8n       |       3.01 |   8.20 |      97.11 |         74.42 |             63.62 | 15.7 |
| YOLOv10n      |       8.07 |  12.40 |      98.80 |         75.80 |            179.00 |  5.6 |
| **CA-YOLOv8n**|   **2.03** |**6.22**|  **98.89** |     **76.26** |         **51.39** | **19.5** |

Latency measured on a single thread of an Intel Core i5-13500H CPU at
`batch=1, imgsz=640`, averaged over five passes through the test split.

## Repository layout

```
tea-disease-detection/
├── README.md                       # this file
├── LICENSE                         # AGPL-3.0 (required by the Ultralytics dependency)
├── requirements.txt
├── .gitignore
├── ca_yolov8n/
│   ├── __init__.py
│   ├── coord_attention.py          # CoordAtt + h_swish modules
│   └── CA_yolov8n.yaml             # model definition
├── scripts/
│   ├── train.py                    # portable training entry point
│   ├── eval.py                     # evaluation on a chosen split
│   ├── infer.py                    # single-image / folder / video inference
│   └── measure_latency.py          # CPU latency benchmark used for Table 1
├── notebooks/
│   └── train_kaggle.ipynb          # original Kaggle T4×2 run that produced the released checkpoint
├── weights/
│   └── ca_yolov8n_best.pt          # final trained model (4.07 MB)
└── docs/
    ├── architecture.png            # Fig. 2 of the paper
    └── architecture.pdf
```

## Installation

```bash
git clone https://github.com/lvxiangfly/tea-disease-detection.git
cd tea-disease-detection
python -m venv .venv
. .venv/Scripts/activate           # Windows; use 'source .venv/bin/activate' on Linux/macOS
pip install -r requirements.txt
```

Install a CUDA build of PyTorch matching the local driver if a GPU is intended
for training; see <https://pytorch.org/get-started/locally/>.

## Dataset

The 9,591-image tea-leaf disease dataset used in the paper is hosted on
figshare under DOI [`10.6084/m9.figshare.32253357`](https://doi.org/10.6084/m9.figshare.32253357).
Download the bundle, unzip it, and pass the included `data.yaml` to the scripts
below.

```text
tea_disease_dataset/
├── data.yaml
├── train/{images, labels}/         # 7,260 pairs
├── valid/{images, labels}/         #   784 pairs
└── test/{images, labels}/          # 1,547 pairs
```

## Reproducing the paper

### Train from scratch

Portable training (any environment with the listed requirements):

```bash
python scripts/train.py \
    --data /path/to/tea_disease_dataset/data.yaml \
    --model-cfg ca_yolov8n/CA_yolov8n.yaml \
    --epochs 150 --batch 16 --imgsz 640 --patience 30 \
    --device 0
```

The exact run that produced the shipped checkpoint, including the four-config
ablation (Baseline / +CA only / +PD only / Full), is preserved as a Kaggle
notebook at [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb). It
documents the T4 × 2 environment and the source-injection trick used to load
the custom `CoordAtt` module on Kaggle's pre-installed Ultralytics.

### Evaluate the supplied checkpoint

```bash
python scripts/eval.py \
    --weights weights/ca_yolov8n_best.pt \
    --data    /path/to/tea_disease_dataset/data.yaml \
    --split   test
```

### Single-image inference

```bash
python scripts/infer.py \
    --weights weights/ca_yolov8n_best.pt \
    --source  path/to/image.jpg \
    --conf    0.25
```

### CPU latency benchmark (Table 1)

```bash
python scripts/measure_latency.py \
    --weights weights/ca_yolov8n_best.pt \
    --data    /path/to/tea_disease_dataset/data.yaml \
    --runs    5 --device cpu
```

## Notes on loading the checkpoint

Because the checkpoint contains the custom `CoordAtt` and `h_swish` classes,
client code must register them in the `__main__` namespace before calling
`YOLO(weights)`. The four scripts in `scripts/` already do this; for downstream
applications use the same pattern shown in [`scripts/eval.py`](scripts/eval.py).

## Citation

```bibtex
@article{lyu_caplusyolov8n_2026,
  title   = {Spatial-Aware Lightweight Network for Real-time Tea Disease
             Detection: A Coordinate Attention-Enhanced YOLOv8n Approach with
             Path-Decoupling Strategy},
  author  = {Lyu, Xiang and Song, ChengLei and Yu, Yue},
  journal = {PLOS ONE},
  year    = {2026},
  doi     = {10.1371/journal.pone.PLACEHOLDER}
}
```

The accompanying dataset:

```bibtex
@dataset{lyu_tea_disease_dataset_2026,
  title     = {Tea-Leaf Disease and Pest Detection Dataset (v1.0)},
  author    = {Lyu, Xiang and Song, ChengLei and Yu, Yue},
  year      = {2026},
  publisher = {figshare},
  doi       = {10.6084/m9.figshare.32253357},
  url       = {https://doi.org/10.6084/m9.figshare.32253357}
}
```

## License

Released under the GNU Affero General Public License v3.0 (AGPL-3.0), in
accordance with the licence of the underlying Ultralytics YOLOv8 framework on
which this work builds. The full licence text is in [`LICENSE`](LICENSE).

## Acknowledgements

This work builds on the [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
framework and the Coordinate-Attention module of Hou *et al.* (CVPR 2021). The
underlying image collection was originally compiled from publicly accessible
tea-disease pages on the Tencent Developer Community and processed through the
[Roboflow](https://roboflow.com) data-preparation pipeline.
