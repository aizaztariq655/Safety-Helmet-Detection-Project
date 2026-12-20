"""EigenCAM heatmap for YOLOv8 (Grad-CAM-style overlay)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn


def find_target_layer(model: nn.Module) -> nn.Module:
    """Prefer SPPF (end of YOLOv8 backbone); otherwise last Conv2d before Detect."""
    named = list(model.named_modules())
    for name, module in named:
        if module.__class__.__name__ == "SPPF":
            return module

    convs: list[nn.Module] = []
    for name, module in named:
        if isinstance(module, nn.Conv2d) and "detect" not in name.lower():
            convs.append(module)
    if not convs:
        raise RuntimeError("Could not find a convolutional layer for CAM.")
    return convs[-1]


def eigen_cam(activations: torch.Tensor) -> np.ndarray:
    """First principal component of spatial activations, scaled to [0, 1]."""
    if activations.ndim == 4:
        activations = activations[0]
    if activations.ndim != 3:
        raise ValueError(
            f"Expected CHW activations, got shape {tuple(activations.shape)}"
        )

    channels, height, width = activations.shape
    flat = activations.reshape(channels, height * width).float().cpu().numpy()
    flat = flat - flat.mean(axis=1, keepdims=True)
    try:
        _u, _s, vt = np.linalg.svd(flat, full_matrices=False)
        cam = np.abs(vt[0].reshape(height, width))
    except np.linalg.LinAlgError:
        cam = np.abs(flat.mean(axis=0).reshape(height, width))

    cam_min, cam_max = float(cam.min()), float(cam.max())
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
    return cam.astype(np.float32)


def overlay_heatmap(
    image_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45
) -> np.ndarray:
    heatmap = cv2.resize(cam, (image_bgr.shape[1], image_bgr.shape[0]))
    heatmap_u8 = np.uint8(np.clip(heatmap * 255.0, 0, 255))
    colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(colored, alpha, image_bgr, 1.0 - alpha, 0)
    return blended


class EigenCAM:
    def __init__(self, torch_model: nn.Module):
        self.model = torch_model
        self.target = find_target_layer(torch_model)
        self._activation: torch.Tensor | None = None
        self._handle = self.target.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        if torch.is_tensor(tensor):
            self._activation = tensor.detach()

    def capture(self) -> np.ndarray:
        if self._activation is None:
            raise RuntimeError("No activations captured. Run inference first.")
        return eigen_cam(self._activation)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
