"""OpenCV video frame extraction."""

from __future__ import annotations

import cv2
import numpy as np


def extract_frames(
    video_path: str,
    max_frames: int = 12,
) -> list[dict]:
    """Sample evenly spaced frames from a video file.

    Returns a list of dicts with BGR `image`, `frame_index`, and `timestamp_sec`.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video. Use MP4, AVI, MOV, MKV, or WEBM.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if reported_total > 1:
        count = min(max(1, max_frames), reported_total)
        indices = np.unique(
            np.linspace(0, reported_total - 1, num=count, dtype=int)
        ).tolist()
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frames.append(
                {
                    "image": frame,
                    "frame_index": int(idx),
                    "timestamp_sec": round(int(idx) / fps, 3),
                }
            )
        cap.release()
        if frames:
            return frames

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    collected: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        collected.append(frame)
        if len(collected) >= 400:
            break
    cap.release()

    if not collected:
        raise ValueError("No frames could be decoded from this video.")

    count = min(max(1, max_frames), len(collected))
    indices = np.unique(
        np.linspace(0, len(collected) - 1, num=count, dtype=int)
    ).tolist()
    return [
        {
            "image": collected[idx],
            "frame_index": int(idx),
            "timestamp_sec": round(int(idx) / fps, 3),
        }
        for idx in indices
    ]
