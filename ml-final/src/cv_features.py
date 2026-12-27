"""Feature extraction shared by CV EDA and classical ML experiments.

OpenCV 5.x no longer ships ``cv2.HOGDescriptor``, so a compact HOG
implementation (32x32 window, 8x8 cells, 2x2-cell blocks with 8px stride,
9 unsigned orientation bins, L2-Hys block normalisation -> 324 features) is
implemented with NumPy/OpenCV primitives.
"""
from __future__ import annotations

import cv2
import numpy as np


def extract_hog(crop_uint8: np.ndarray) -> np.ndarray:
    img = crop_uint8.astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bin_idx = (np.floor((ang % 180.0) / 20.0).astype(np.int32)) % 9

    cells = np.empty((4, 4, 9), dtype=np.float32)
    for cy in range(4):
        y0 = cy * 8
        for cx in range(4):
            x0 = cx * 8
            m = mag[y0 : y0 + 8, x0 : x0 + 8].ravel()
            b = bin_idx[y0 : y0 + 8, x0 : x0 + 8].ravel()
            cells[cy, cx] = np.bincount(b, weights=m, minlength=9)

    blocks = []
    for by in range(3):
        for bx in range(3):
            v = cells[by : by + 2, bx : bx + 2, :].reshape(-1).astype(np.float32)
            v = v / (float(np.linalg.norm(v)) + 1e-6)
            v = np.minimum(v, 0.2)
            v = v / (float(np.linalg.norm(v)) + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks).astype(np.float32)


def extract_hog_batch(images: np.ndarray) -> np.ndarray:
    """images: (N, 32, 32) uint8 -> (N, 324) float32."""
    return np.stack([extract_hog(img) for img in images]).astype(np.float32)


def extract_pixel_features(images: np.ndarray, size: int = 8) -> np.ndarray:
    """Downsampled intensity features (8x8 = 64 dims) for quick baselines."""
    n = images.shape[0]
    out = np.zeros((n, size * size), dtype=np.float32)
    for i, img in enumerate(images):
        small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        out[i] = small.reshape(-1).astype(np.float32) / 255.0
    return out
