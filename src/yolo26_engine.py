"""
yolo26_engine.py
Ultralytics YOLO26 Deep Learning Inference Engine for HER2 DISH Analysis.

Implements the two-stage deep learning architecture from Micaraseth et al. (2026),
upgraded from YOLOv11 to Ultralytics YOLO26:
- Stage 1 (`YOLO26CellSegmenter`): End-to-End NMS-Free YOLO26-seg (`yolo26_cell_seg.pt`)
  with Multi-Scale Proto Module for nuclear segmentation and Top-100 confidence ranking.
- Stage 2 (`YOLO26SignalDetector`): End-to-End NMS-Free YOLO26 (`yolo26_signal_det.pt`)
  with STAL (Small-Target-Aware Label Assignment) for intracellular black (HER2) and
  red (CEP17) chromogenic dot detection.
"""

import os
import gc
from typing import List, Dict, Any, Optional, Tuple
import cv2
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    import torch
    torch.set_num_threads(1)
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    torch = None
    HAS_ULTRALYTICS = False


_MODEL_CACHE: Dict[str, Any] = {}


def _get_cached_model(weights_path: str, keep_multiple: bool = False):
    if weights_path not in _MODEL_CACHE:
        # Keep only 1 YOLO26 model resident in RAM during batch runs to stay under low-memory cloud limits
        if not keep_multiple and _MODEL_CACHE:
            _MODEL_CACHE.clear()
            gc.collect()
        _MODEL_CACHE[weights_path] = YOLO(weights_path)
    return _MODEL_CACHE[weights_path]


class YOLO26CellSegmenter:
    """
    Stage 1: Ultralytics YOLO26-seg Cell Nucleus Instance Segmenter.
    """

    def __init__(
        self,
        weights_path: str,
        conf_thresh: float = 0.42,
        imgsz: int = 640,
        min_area: int = 500,
        max_area: int = 16000,
        border_margin: int = 14,
        keep_multiple_cached: bool = False,
    ):
        if not HAS_ULTRALYTICS:
            raise ImportError("ultralytics package is required for YOLO26 inference.")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"YOLO26 segmentation weights not found at: {weights_path}")

        self.weights_path = weights_path
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.min_area = min_area
        self.max_area = max_area
        self.border_margin = border_margin
        self.model = _get_cached_model(weights_path, keep_multiple=keep_multiple_cached)

    def segment_nuclei(
        self,
        img_bgr: np.ndarray,
        top_k: int = 100,
        preprocessed: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Runs YOLO26-seg NMS-free inference and applies pathologist inclusion criteria
        to select the Top-K highest-confidence cell nuclei.
        """
        h, w = img_bgr.shape[:2]
        infer_img = preprocessed["flatfield"] if preprocessed is not None else img_bgr

        # Pre-resize large slides to imgsz so Ultralytics does not allocate full-res mask buffers
        if w > self.imgsz or h > self.imgsz:
            infer_input = cv2.resize(infer_img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_AREA)
            scale_x = float(w) / float(self.imgsz)
            scale_y = float(h) / float(self.imgsz)
        else:
            infer_input = infer_img
            scale_x = 1.0
            scale_y = 1.0

        ctx = torch.inference_mode() if torch is not None else None
        if ctx is not None:
            with ctx:
                results = self.model.predict(
                    source=infer_input,
                    imgsz=self.imgsz,
                    conf=self.conf_thresh,
                    max_det=120,
                    retina_masks=False,
                    verbose=False,
                )
        else:
            results = self.model.predict(
                source=infer_input,
                imgsz=self.imgsz,
                conf=self.conf_thresh,
                max_det=120,
                retina_masks=False,
                verbose=False,
            )

        res = results[0]
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            del results, res
            gc.collect()
            return []

        candidate_cells = []
        polys = res.masks.xy
        confs = res.boxes.conf.cpu().numpy()

        for poly, conf in zip(polys, confs):
            if poly is None or len(poly) < 5:
                continue

            poly_scaled = poly.copy()
            poly_scaled[:, 0] *= scale_x
            poly_scaled[:, 1] *= scale_y
            cnt = np.round(poly_scaled).astype(np.int32).reshape(-1, 1, 2)
            cnt[:, 0, 0] = np.clip(cnt[:, 0, 0], 0, w - 1)
            cnt[:, 0, 1] = np.clip(cnt[:, 0, 1], 0, h - 1)

            area = float(cv2.contourArea(cnt))
            if area < self.min_area or area > self.max_area:
                continue

            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < 10 or ch < 10:
                continue

            # Pathologist inclusion criterion: exclude border-clipped nuclei
            if (
                x <= self.border_margin
                or y <= self.border_margin
                or (x + cw) >= (w - self.border_margin)
                or (y + ch) >= (h - self.border_margin)
            ):
                continue

            perimeter = cv2.arcLength(cnt, True)
            circularity = (4.0 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0.0
            if circularity < 0.35:
                continue

            moments = cv2.moments(cnt)
            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
            else:
                cx, cy = x + cw // 2, y + ch // 2

            local_mask = np.zeros((ch, cw), dtype=np.uint8)
            shifted_cnt = cnt - np.array([x, y])
            cv2.drawContours(local_mask, [shifted_cnt], -1, 255, -1)

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / float(hull_area) if hull_area > 0 else 0.0

            candidate_cells.append({
                "bbox": (x, y, cw, ch),
                "center": (cx, cy),
                "area": int(area),
                "circularity": round(float(circularity), 3),
                "solidity": round(float(solidity), 3),
                "contour": cnt,
                "mask": local_mask,
                "confidence": round(float(conf), 4),
            })

        # Rank by YOLO26 confidence descending, deduplicate overlapping predictions, and retain Top-K
        candidate_cells.sort(key=lambda c: c["confidence"], reverse=True)
        deduped_cells = []
        for cand in candidate_cells:
            cx, cy = cand["center"]
            bx, by, bw, bh = cand["bbox"]
            is_dup = False
            for kept in deduped_cells:
                kx, ky = kept["center"]
                if np.hypot(cx - kx, cy - ky) < 28.0:
                    is_dup = True
                    break
                kbx, kby, kbw, kbh = kept["bbox"]
                xa, ya = max(bx, kbx), max(by, kby)
                xb, yb = min(bx + bw, kbx + kbw), min(by + bh, kby + kbh)
                inter = max(0, xb - xa) * max(0, yb - ya)
                union = bw * bh + kbw * kbh - inter
                if union > 0 and (inter / union) > 0.35:
                    is_dup = True
                    break
            if not is_dup:
                deduped_cells.append(cand)

        selected_cells = deduped_cells[:top_k]

        for idx, cell in enumerate(selected_cells, 1):
            cell["cell_id"] = idx

        del results, res
        gc.collect()
        return selected_cells


class YOLO26SignalDetector:
    """
    Stage 2: Ultralytics YOLO26 Intracellular Signal Detector.
    Detects class 0 (`HER2_black`) and class 1 (`CEP17_red`) inside segmented nuclei.
    """

    def __init__(
        self,
        weights_path: str,
        conf_thresh: float = 0.25,
        imgsz: int = 160,
        crop_pad: int = 6,
        keep_multiple_cached: bool = False,
    ):
        if not HAS_ULTRALYTICS:
            raise ImportError("ultralytics package is required for YOLO26 inference.")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"YOLO26 signal weights not found at: {weights_path}")

        self.weights_path = weights_path
        self.conf_thresh = conf_thresh
        self.imgsz = imgsz
        self.crop_pad = crop_pad
        self.model = _get_cached_model(weights_path, keep_multiple=keep_multiple_cached)

    @staticmethod
    def _dedup_signals(signals: List[Dict[str, Any]], min_sep: float = 4.0) -> List[Dict[str, Any]]:
        """Removes near-duplicate detections while preserving the higher-confidence point."""
        ordered = sorted(signals, key=lambda s: s["confidence"], reverse=True)
        kept = []
        for s in ordered:
            sx, sy = s["local_pos"]
            if all(np.hypot(sx - k["local_pos"][0], sy - k["local_pos"][1]) >= min_sep for k in kept):
                kept.append(s)
        return kept

    def quantify_slide(
        self,
        img_bgr: np.ndarray,
        cells: List[Dict[str, Any]],
        preprocessed: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Runs batched YOLO26 object detection across all segmented cell crops.
        """
        if not cells:
            return cells

        h_img, w_img = img_bgr.shape[:2]
        infer_img = preprocessed["flatfield"] if preprocessed is not None else img_bgr

        crops = []
        crop_offsets: List[Tuple[int, int]] = []

        for cell in cells:
            x, y, w, h = cell["bbox"]
            x0 = max(0, x - self.crop_pad)
            y0 = max(0, y - self.crop_pad)
            x1 = min(w_img, x + w + self.crop_pad)
            y1 = min(h_img, y + h + self.crop_pad)
            crops.append(infer_img[y0:y1, x0:x1])
            crop_offsets.append((x0, y0))

        with (torch.inference_mode() if torch is not None else _nullcontext()):
            results = self.model.predict(
                source=crops,
                imgsz=self.imgsz,
                conf=self.conf_thresh,
                batch=4,
                max_det=40,
                stream=True,
                verbose=False,
            )

            for cell, res, (x0, y0) in zip(cells, results, crop_offsets):
                x, y, bw, bh = cell["bbox"]
                mask_tol = cv2.dilate(cell["mask"], np.ones((3, 3), dtype=np.uint8), iterations=1)

                her2_local = []
                cep17_local = []

                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    clss = res.boxes.cls.cpu().numpy().astype(int)
                    confs = res.boxes.conf.cpu().numpy()

                    for box, cls_id, conf in zip(xyxy, clss, confs):
                        bx1, by1, bx2, by2 = box
                        cx_crop = 0.5 * (bx1 + bx2)
                        cy_crop = 0.5 * (by1 + by2)
                        radius = int(np.clip(round(0.25 * ((bx2 - bx1) + (by2 - by1))), 2, 6))

                        gx = int(round(x0 + cx_crop))
                        gy = int(round(y0 + cy_crop))
                        lx = gx - x
                        ly = gy - y

                        if not (0 <= lx < bw and 0 <= ly < bh):
                            continue
                        if mask_tol[ly, lx] == 0:
                            continue

                        sig_item = {
                            "global_pos": (gx, gy),
                            "local_pos": (lx, ly),
                            "radius": radius,
                            "confidence": round(float(conf), 3),
                        }

                        if cls_id == 0:
                            her2_local.append(sig_item)
                        elif cls_id == 1:
                            cep17_local.append(sig_item)

                her2_local = self._dedup_signals(her2_local, min_sep=4.0)
                cep17_local = self._dedup_signals(cep17_local, min_sep=4.5)

                cell["her2_signals"] = her2_local
                cell["cep17_signals"] = cep17_local
                cell["her2_count"] = len(her2_local)
                cell["cep17_count"] = len(cep17_local)
                cell["cell_ratio"] = (
                    round(len(her2_local) / len(cep17_local), 2)
                    if len(cep17_local) > 0
                    else None
                )

        del crops
        gc.collect()
        return cells


class _nullcontext:
    def __enter__(self):
        return None
    def __exit__(self, *args):
        return False
