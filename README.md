---
title: Safety Helmet Detection
emoji: 🪖
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# HelmetGuard

Object detection service for safety helmet compliance. A YOLOv8 model finds heads in an image or video and labels each as **wear** or **not_wear**.

The HTTP API and browser UI live in `web_application/`. Training data, the Colab notebook, and the written report live in `cv_project/`.

| Class | Meaning |
| --- | --- |
| `wear` | Helmet on the head |
| `not_wear` | Head without a helmet |

**Held-out test set** (YOLOv8n, 50 epochs, 640 px)

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| ---: | ---: | ---: | ---: |
| 0.626 | 0.684 | 0.638 | 0.339 |

`wear` scores higher than `not_wear`. Treat this as a research baseline, not a production safety control.

## Requirements

- Python 3.10 or newer
- About 2 GB of disk for PyTorch and Ultralytics
- The checkpoint at `web_application/models/best.pt` (included) or `MODEL_PATH`

CPU is enough. A GPU is faster.

## Quick start

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python web_application/app.py
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860).

```bash
curl http://127.0.0.1:7860/api/health
```

Run `python web_application/app.py` from the repository root, or `cd web_application` and run `python app.py`.

## Configuration

Weights are resolved in this order:

1. `MODEL_PATH`
2. `web_application/models/best.pt`
3. `cv_project/models/best.pt`
4. `web_application/models/helmet_yolov8n.pt`

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | — | Absolute path to a `.pt` file |
| `PORT` | `7860` | HTTP port |

If no weights load, the UI still opens. Predict routes return HTTP 503.

## HTTP API

Base URL: `http://127.0.0.1:7860`

| Method | Path | Body |
| --- | --- | --- |
| `GET` | `/api/health` | — |
| `POST` | `/api/predict/image` | `file`, optional `conf` (default `0.35`) |
| `POST` | `/api/predict/video` | `file`, optional `conf`, `max_frames` |

Images: jpg, jpeg, png, bmp, webp.  
Video: mp4, avi, mov, mkv, webm, m4v. OpenCV samples frames. Responses include boxes, labels, confidence, and an EigenCAM heatmap.

```bash
curl -F "file=@sample.jpg" -F "conf=0.35" \
  http://127.0.0.1:7860/api/predict/image
```

## Repository layout

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── Dockerfile
├── .github/workflows/ci.yml
├── cv_project/                 # training
│   ├── dataset/                # YOLO labels + data.yaml (images not in git)
│   ├── notebooks/
│   ├── outputs/                # curves, test predictions
│   └── report/final_report.pdf
└── web_application/            # product
    ├── app.py
    ├── backend/
    ├── frontend/
    └── models/best.pt
```

## Training

Colab notebook: `cv_project/notebooks/training_notebook.ipynb`

| Setting | Value |
| --- | --- |
| Model | YOLOv8n |
| Epochs | 50 |
| Image size | 640 |
| Batch | 8 |
| Split | 350 train / 100 valid / 50 test |
| Annotation | Roboflow, YOLO format |

Full write-up: [`cv_project/report/final_report.pdf`](cv_project/report/final_report.pdf).

Dataset images are omitted from git (size). Labels remain under `cv_project/dataset/labels/`. Place images next to those labels as `images/train`, `images/valid`, and `images/test` if you retrain.

## Docker

Build from the repository root (CPU PyTorch):

```bash
docker build -t helmetguard .
docker run --rm -p 7860:7860 helmetguard
```

## Hugging Face Spaces

1. Create a Space with the Docker SDK.
2. Push this repository (`sdk: docker`, `app_port: 7860`).
3. Confirm `web_application/models/best.pt` is present (Git LFS if the host requires it).

## Development

```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files
```

CI runs those hooks and compiles `web_application/`.

## License

MIT. See [LICENSE](LICENSE). Source images follow their original public / Roboflow terms.
