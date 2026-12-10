"""
Kazakhstan License Plate Reader Pipeline.
Combines YOLOv9 ONNX plate detection, fast-plate-ocr, upscaled EasyOCR, and KZPlateParser.
"""

import os
import time
from typing import Dict, Any, Optional, Union, List, Tuple
import cv2
import numpy as np
import easyocr

try:
    from fast_plate_ocr import LicensePlateRecognizer
except ImportError:  # pragma: no cover
    LicensePlateRecognizer = None

from .plate_detector import PlateDetector, YOLOPlateDetector
from .kz_plate_parser import KZPlateParser

PLATE_ALLOWLIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _upscale_crop(crop: np.ndarray, min_height: int = 140) -> np.ndarray:
    """Upscale small plate crops with cubic interpolation for sharper OCR."""
    h, w = crop.shape[:2]
    if h <= 0 or w <= 0 or h >= min_height:
        return crop
    scale = min_height / float(h)
    return cv2.resize(crop, (max(1, int(w * scale)), min_height), interpolation=cv2.INTER_CUBIC)


def _enhance_crop(crop: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement and mild unsharp masking for low-contrast crops."""
    upscaled = _upscale_crop(crop, min_height=160)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY) if len(upscaled.shape) == 3 else upscaled
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)


class PlateReader:
    """Full-pipeline license plate recognition engine for smart gate automation."""

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        use_gpu: bool = False,
        model_storage_directory: Optional[str] = None,
    ):
        if languages is None:
            languages = ["en"]
        storage_dir = model_storage_directory or os.getenv("EASYOCR_MODULE_PATH") or None
        reader_kwargs: Dict[str, Any] = {"gpu": use_gpu}
        if storage_dir:
            reader_kwargs["model_storage_directory"] = storage_dir

        self.reader = easyocr.Reader(languages, **reader_kwargs)
        self.detector = PlateDetector(max_dimension=1280)

        self.yolo_detector: Optional[YOLOPlateDetector] = None
        try:
            self.yolo_detector = YOLOPlateDetector(
                model_name="yolo-v9-s-608-license-plate-end2end",
                conf_thresh=0.25,
            )
        except Exception:
            self.yolo_detector = None

        self.plate_ocr = None
        if LicensePlateRecognizer is not None:
            try:
                self.plate_ocr = LicensePlateRecognizer("cct-s-v1-global-model")
            except Exception:
                self.plate_ocr = None

    def _run_fast_plate_ocr(self, crop: np.ndarray) -> Optional[Dict[str, Any]]:
        """Run fast-plate-ocr ONNX model on a plate crop and parse as a KZ plate."""
        if self.plate_ocr is None:
            return None
        preds = self.plate_ocr.run(crop, return_confidence=True)
        if not preds:
            return None

        pred = preds[0]
        raw_plate = pred.plate.replace("_", "").strip()
        if not raw_plate:
            return None

        char_probs = getattr(pred, "char_probs", None)
        if char_probs is not None and len(char_probs) > 0:
            probs = np.asarray(char_probs, dtype=float)
            mean_conf = float(np.mean(probs))
            min_conf = float(np.min(probs))
        else:
            mean_conf = 0.75
            min_conf = 0.75

        parsed = KZPlateParser.parse_tokens([raw_plate])
        if not parsed:
            return None

        return {
            **parsed,
            "confidence": round(mean_conf, 3),
            "min_char_conf": round(min_conf, 3),
            "matched_tokens": [raw_plate],
            "engine": "fast_plate_ocr",
        }

    def _run_easyocr_on_crop(
        self,
        crop: np.ndarray,
        allowlist: Optional[str] = PLATE_ALLOWLIST,
    ) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        """Run EasyOCR on an upscaled crop and compute confidence strictly on matched tokens."""
        up = _upscale_crop(crop, min_height=140)
        kwargs: Dict[str, Any] = {"detail": 1}
        if allowlist:
            kwargs["allowlist"] = allowlist
        ocr_results = self.reader.readtext(up, **kwargs)

        tokens: List[str] = []
        confidences: List[float] = []
        for _, text, conf in ocr_results:
            if conf >= 0.15:
                tokens.append(text)
                confidences.append(float(conf))

        if not tokens:
            return None, []

        parsed = KZPlateParser.parse_tokens(tokens)
        if not parsed:
            return None, tokens

        matched_idxs = parsed.get("matched_indices") or list(range(len(tokens)))
        matched_confs = [confidences[i] for i in matched_idxs if 0 <= i < len(confidences)]
        matched_toks = [tokens[i] for i in matched_idxs if 0 <= i < len(tokens)]
        avg_conf = float(np.mean(matched_confs)) if matched_confs else 0.5

        return {
            **parsed,
            "confidence": round(avg_conf, 3),
            "min_char_conf": round(min(matched_confs) if matched_confs else avg_conf, 3),
            "matched_tokens": matched_toks,
            "engine": "easyocr",
        }, tokens

    def _pick_better_candidate(
        self,
        fpo_res: Optional[Dict[str, Any]],
        easy_res: Optional[Dict[str, Any]],
        aspect_ratio: float,
    ) -> Optional[Dict[str, Any]]:
        """Select the most reliable KZ plate reading between fast-plate-ocr and EasyOCR."""
        if fpo_res is None:
            return easy_res
        if easy_res is None:
            return fpo_res

        # Two-row / square plates favor EasyOCR layout reading over single-line fast-plate-ocr
        if aspect_ratio < 1.9 and easy_res.get("is_valid", False):
            return easy_res

        fpo_valid = bool(fpo_res.get("is_valid", False))
        easy_valid = bool(easy_res.get("is_valid", False))
        if fpo_valid and not easy_valid:
            return fpo_res
        if easy_valid and not fpo_valid:
            return easy_res

        # If fast-plate-ocr had an uncertain character (min_char_conf < 0.78), trust high-confidence EasyOCR
        if (
            fpo_res.get("min_char_conf", 0.0) < 0.78
            and easy_res.get("confidence", 0.0) >= 0.78
            and easy_res.get("confidence", 0.0) >= fpo_res.get("confidence", 0.0) - 0.10
        ):
            return easy_res

        if fpo_res.get("confidence", 0.0) >= easy_res.get("confidence", 0.0):
            return fpo_res
        return easy_res

    def read_plate(self, image_input: Union[str, np.ndarray]) -> Dict[str, Any]:
        """Process an image file path or numpy array and recognize Kazakhstani license plate."""
        start_time = time.perf_counter()

        if isinstance(image_input, str):
            image = cv2.imread(image_input)
            if image is None:
                return {
                    "success": False,
                    "error": f"Failed to load image from {image_input}",
                    "plate": None,
                    "processing_time_ms": 0.0,
                }
        else:
            image = image_input

        if image is None or getattr(image, "size", 0) == 0:
            return {
                "success": False,
                "error": "Invalid or empty image.",
                "plate": None,
                "processing_time_ms": 0.0,
            }

        best_result: Optional[Dict[str, Any]] = None
        all_raw_tokens: List[str] = []

        # Stage 1: YOLOv9 license plate detection + hybrid OCR
        yolo_crops = self.yolo_detector.detect_crops(image, max_candidates=3) if self.yolo_detector else []
        for crop, bbox, _det_conf in yolo_crops:
            ch, cw = crop.shape[:2]
            aspect = cw / float(max(ch, 1))

            fpo_res = self._run_fast_plate_ocr(crop) if aspect >= 1.7 else None
            if fpo_res:
                all_raw_tokens.extend(fpo_res.get("matched_tokens", []))
                if fpo_res.get("is_valid", False) and fpo_res.get("min_char_conf", 0.0) >= 0.78:
                    best_result = {**fpo_res, "bbox": bbox}
                    break

            easy_res, toks = self._run_easyocr_on_crop(crop)
            all_raw_tokens.extend(toks)
            if easy_res is None:
                enhanced = _enhance_crop(crop)
                easy_res, enh_toks = self._run_easyocr_on_crop(enhanced)
                all_raw_tokens.extend(enh_toks)

            chosen = self._pick_better_candidate(fpo_res, easy_res, aspect)
            if chosen:
                candidate = {**chosen, "bbox": bbox}
                if best_result is None or (
                    candidate.get("is_valid", False) and not best_result.get("is_valid", False)
                ) or (
                    candidate.get("confidence", 0.0) > best_result.get("confidence", 0.0)
                ):
                    best_result = candidate
                if best_result.get("is_valid", False) and best_result.get("confidence", 0.0) >= 0.70:
                    break

        # Stage 2: Close-up / OpenCV morphological fallback if Stage 1 did not succeed
        if best_result is None:
            ih, iw = image.shape[:2]
            if iw / float(max(ih, 1)) >= 2.1:
                fpo_full = self._run_fast_plate_ocr(image)
                if fpo_full and fpo_full.get("is_valid", False) and fpo_full.get("min_char_conf", 0.0) >= 0.80:
                    best_result = {**fpo_full, "bbox": (0, 0, iw, ih)}

        if best_result is None:
            candidates = self.detector.extract_candidates(image)
            crop_only_count = max(0, len(candidates) - 1)
            for idx, (crop, bbox) in enumerate(candidates):
                is_full_fallback = idx >= crop_only_count
                easy_res, toks = self._run_easyocr_on_crop(crop)
                all_raw_tokens.extend(toks)
                if easy_res:
                    # Slight priority penalty for full-image fallback vs dedicated plate crops
                    score_adj = easy_res["confidence"] - (0.10 if is_full_fallback else 0.0)
                    cand = {**easy_res, "bbox": bbox, "_score": score_adj}
                    if best_result is None or cand["_score"] > best_result.get("_score", -1.0):
                        best_result = cand
                    if not is_full_fallback and easy_res.get("is_valid", False) and easy_res["confidence"] >= 0.65:
                        break

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        if best_result:
            return {
                "success": True,
                "plate": best_result["plate"],
                "normalized": best_result["normalized"],
                "format_type": best_result["format_type"],
                "region_code": best_result.get("region_code"),
                "region_name": best_result.get("region_name"),
                "is_valid_format": best_result.get("is_valid", False),
                "confidence": best_result.get("confidence", 0.5),
                "bbox": best_result.get("bbox"),
                "raw_tokens": all_raw_tokens,
                "processing_time_ms": elapsed_ms,
            }

        return {
            "success": False,
            "plate": None,
            "normalized": None,
            "format_type": None,
            "region_code": None,
            "region_name": None,
            "is_valid_format": False,
            "confidence": 0.0,
            "bbox": None,
            "raw_tokens": all_raw_tokens,
            "processing_time_ms": elapsed_ms,
        }
