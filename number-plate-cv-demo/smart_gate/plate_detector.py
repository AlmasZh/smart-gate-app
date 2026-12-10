"""
License Plate Detector and Preprocessor.
Combines a YOLOv9 ONNX plate detector (for real-world vehicle scenes at any angle)
with an OpenCV morphological fallback detector.
"""

from typing import List, Tuple, Optional
import cv2
import numpy as np

try:
    from open_image_models import create_detector
except ImportError:  # pragma: no cover - optional fallback for minimal environments
    create_detector = None


class YOLOPlateDetector:
    """ONNX-based YOLOv9 license plate detector for real-world car photos."""

    def __init__(self, model_name: str = "yolo-v9-s-608-license-plate-end2end", conf_thresh: float = 0.25):
        if create_detector is None:
            raise RuntimeError("open-image-models[onnx] is not installed.")
        self.detector = create_detector(model_name, conf_thresh=conf_thresh)

    def detect_crops(
        self,
        image: np.ndarray,
        max_candidates: int = 3,
        pad_x_ratio: float = 0.04,
        pad_y_ratio: float = 0.06,
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], float]]:
        """Detect license plates and return padded crops sorted by foreground prominence."""
        h_img, w_img = image.shape[:2]
        detections = self.detector.predict(image)
        if not detections:
            return []

        scored = []
        for det in detections:
            box = det.bounding_box
            x1 = max(0, int(box.x1))
            y1 = max(0, int(box.y1))
            x2 = min(w_img, int(box.x2))
            y2 = min(h_img, int(box.y2))
            wb = x2 - x1
            hb = y2 - y1
            if wb <= 4 or hb <= 4:
                continue

            px = int(wb * pad_x_ratio)
            py = int(hb * pad_y_ratio)
            cx1 = max(0, x1 - px)
            cy1 = max(0, y1 - py)
            cx2 = min(w_img, x2 + px)
            cy2 = min(h_img, y2 + py)
            crop = image[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            area = float(wb * hb)
            score = float(det.confidence) * (area ** 0.35)
            scored.append((score, crop, (cx1, cy1, cx2 - cx1, cy2 - cy1), float(det.confidence)))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [(crop, bbox, conf) for (_, crop, bbox, conf) in scored[:max_candidates]]


class PlateDetector:
    """OpenCV morphological fallback detector for candidate license plate regions."""

    def __init__(self, max_dimension: int = 1280):
        self.max_dimension = max_dimension

    def resize_for_inference(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        """Resize image so max dimension does not exceed max_dimension, preserving aspect ratio."""
        h, w = image.shape[:2]
        if max(h, w) <= self.max_dimension:
            return image, 1.0

        scale = self.max_dimension / float(max(h, w))
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale

    def extract_candidates(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """Locate potential license plate bounding boxes using morphological operations."""
        img_scaled, _ = self.resize_for_inference(image)
        h, w = img_scaled.shape[:2]

        if len(img_scaled.shape) == 3:
            gray = cv2.cvtColor(img_scaled, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_scaled

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        contrast_enhanced = clahe.apply(gray)
        blurred = cv2.bilateralFilter(contrast_enhanced, 11, 17, 17)

        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=-1)
        grad_x = np.absolute(grad_x)
        min_val, max_val = np.min(grad_x), np.max(grad_x)
        if max_val > min_val:
            grad_x = (255 * ((grad_x - min_val) / (max_val - min_val))).astype("uint8")
        else:
            grad_x = np.zeros_like(blurred)

        grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_clean)

        contours, _ = cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        img_area = float(w * h)
        for cnt in contours:
            x_box, y_box, w_box, h_box = cv2.boundingRect(cnt)
            area = w_box * h_box
            aspect_ratio = float(w_box) / max(h_box, 1)

            if (1.1 <= aspect_ratio <= 6.5) and (area >= 400) and (area <= 0.55 * img_area):
                pad_x = int(w_box * 0.08)
                pad_y = int(h_box * 0.15)
                x1 = max(0, x_box - pad_x)
                y1 = max(0, y_box - pad_y)
                x2 = min(w, x_box + w_box + pad_x)
                y2 = min(h, y_box + h_box + pad_y)

                crop = img_scaled[y1:y2, x1:x2]
                if crop.size > 0:
                    candidates.append((crop, (x1, y1, x2 - x1, y2 - y1)))

        candidates.sort(key=lambda item: item[1][2] * item[1][3], reverse=True)
        top_candidates = candidates[:5]
        top_candidates.append((img_scaled, (0, 0, w, h)))
        return top_candidates
