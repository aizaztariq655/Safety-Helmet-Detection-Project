"""Safety Helmet Detection API — local server and Hugging Face Spaces entry point."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from backend.detector import detector  # noqa: E402
from backend.video import extract_frames  # noqa: E402

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

app = FastAPI(
    title="Safety Helmet Detection",
    description="YOLOv8 helmet wearing detector with bounding boxes, labels, confidence, and Grad-CAM-style heatmaps.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _suffix(filename: str | None) -> str:
    return Path(filename or "").suffix.lower()


def _read_image(data: bytes) -> np.ndarray:
    array = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image. Use JPG, PNG, BMP, or WEBP.",
        )
    return image


def _require_model() -> None:
    if not detector.ready:
        raise HTTPException(
            status_code=503,
            detail=detector.error
            or "Model not loaded. Place best.pt in the models/ folder.",
        )


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok" if detector.ready else "model_missing",
        "model_loaded": detector.ready,
        "model_path": str(detector.model_path) if detector.model_path else None,
        "error": detector.error,
        "classes": ["not_wear", "wear"],
    }


@app.post("/api/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
):
    _require_model()
    suffix = _suffix(file.filename)
    if suffix not in IMAGE_TYPES:
        raise HTTPException(
            status_code=400, detail="Upload an image: JPG, PNG, BMP, or WEBP."
        )
    conf = float(np.clip(conf, 0.05, 0.95))
    data = await file.read()
    image = _read_image(data)
    result = detector.predict_numpy(image, conf=conf)
    result["filename"] = file.filename
    result["media_type"] = "image"
    return result


@app.post("/api/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    max_frames: int = Form(12),
):
    _require_model()
    suffix = _suffix(file.filename)
    if suffix not in VIDEO_TYPES:
        raise HTTPException(
            status_code=400, detail="Upload a video: MP4, AVI, MOV, MKV, or WEBM."
        )
    conf = float(np.clip(conf, 0.05, 0.95))
    max_frames = int(np.clip(max_frames, 1, 24))
    data = await file.read()
    if len(data) > 80 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Video is too large (max 80 MB).")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix or ".mp4", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        sampled = extract_frames(tmp_path, max_frames=max_frames)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

    frames = []
    totals = {"total": 0, "wear": 0, "not_wear": 0}
    for item in sampled:
        pred = detector.predict_numpy(item["image"], conf=conf)
        frames.append(
            {
                "frame_index": item["frame_index"],
                "timestamp_sec": item["timestamp_sec"],
                "annotated_image": pred["annotated_image"],
                "gradcam_image": pred["gradcam_image"],
                "detections": pred["detections"],
                "summary": pred["summary"],
            }
        )
        totals["total"] += pred["summary"]["total"]
        totals["wear"] += pred["summary"]["wear"]
        totals["not_wear"] += pred["summary"]["not_wear"]

    return {
        "filename": file.filename,
        "media_type": "video",
        "frame_count": len(frames),
        "frames": frames,
        "summary": totals,
    }


app.mount("/assets", StaticFiles(directory=str(FRONTEND)), name="assets")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(
        "app:app", host="0.0.0.0", port=port, reload=False, app_dir=str(_APP_DIR)
    )
