"""YOLOv8 helmet detector with custom boxes and EigenCAM overlays."""

from __future__ import annotations

import base64
import os
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from backend.cam import EigenCAM, overlay_heatmap

CLASS_NAMES = ["not_wear", "wear"]
# OpenCV BGR
COLORS = {
    "wear": (56, 176, 70),
    "not_wear": (56, 56, 230),
}

APP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = APP_ROOT.parent
CANDIDATE_MODELS = [
    Path(os.environ["MODEL_PATH"]) if os.environ.get("MODEL_PATH") else None,
    APP_ROOT / "models" / "best.pt",
    REPO_ROOT / "cv_project" / "models" / "best.pt",
    APP_ROOT / "models" / "helmet_yolov8n.pt",
]


def resolve_model_path() -> Path | None:
    for path in CANDIDATE_MODELS:
        if path is not None and path.is_file():
            return path
    return None


def encode_jpeg(image_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buffer = cv2.imencode(
        ".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    if not ok:
        raise RuntimeError("Failed to encode image.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii")


def _label_color(name: str) -> tuple[int, int, int]:
    return COLORS.get(name, (220, 220, 220))


def draw_detections(image_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    canvas = image_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        color = _label_color(det["label"])
        thickness = max(2, int(round(min(canvas.shape[:2]) / 280)))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        text = f"{det['label']} {det['confidence'] * 100:.1f}%"
        scale = max(0.45, min(canvas.shape[:2]) / 900)
        (tw, th), baseline = cv2.getTextSize(text, font, scale, max(1, thickness - 1))
        label_y1 = max(0, y1 - th - baseline - 8)
        label_y2 = y1
        cv2.rectangle(canvas, (x1, label_y1), (x1 + tw + 10, label_y2), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + 5, y1 - 6),
            font,
            scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


class HelmetDetector:
    def __init__(self) -> None:
        self.model_path = resolve_model_path()
        self.model: YOLO | None = None
        self.cam: EigenCAM | None = None
        self.error: str | None = None
        self._load()

    @property
    def ready(self) -> bool:
        return self.model is not None

    def _load(self) -> None:
        if self.model_path is None:
            self.error = (
                "No model file found. Copy your trained weights to web_application/models/best.pt "
                "(or set the MODEL_PATH environment variable)."
            )
            return
        try:
            self.model = YOLO(str(self.model_path))
            self.cam = EigenCAM(self.model.model)
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.cam = None
            self.error = f"Failed to load model at {self.model_path}: {exc}"

    def predict_numpy(self, image_bgr: np.ndarray, conf: float = 0.35) -> dict:
        if not self.ready or self.model is None or self.cam is None:
            raise RuntimeError(self.error or "Model is not loaded.")

        results = self.model.predict(
            source=image_bgr,
            conf=conf,
            imgsz=640,
            verbose=False,
        )[0]

        names = results.names or {i: n for i, n in enumerate(CLASS_NAMES)}
        detections: list[dict] = []
        if results.boxes is not None and len(results.boxes):
            for box in results.boxes:
                xyxy = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                score = float(box.conf[0])
                label = str(
                    names.get(
                        cls_id,
                        CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else cls_id,
                    )
                )
                detections.append(
                    {
                        "label": label,
                        "confidence": round(score, 4),
                        "bbox": [round(v, 1) for v in xyxy],
                    }
                )

        annotated = draw_detections(image_bgr, detections)
        try:
            heatmap = overlay_heatmap(image_bgr, self.cam.capture())
            heatmap = draw_detections(heatmap, detections)
        except Exception:
            heatmap = annotated.copy()

        wear = sum(1 for d in detections if d["label"] == "wear")
        not_wear = sum(1 for d in detections if d["label"] == "not_wear")
        return {
            "annotated_image": encode_jpeg(annotated),
            "gradcam_image": encode_jpeg(heatmap),
            "detections": detections,
            "summary": {
                "total": len(detections),
                "wear": wear,
                "not_wear": not_wear,
            },
        }


detector = HelmetDetector()
