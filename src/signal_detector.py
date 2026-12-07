"""
signal_detector.py
High-Accuracy HER2 (Black) and CEP17 (Red) Chromogenic Signal Detection Module.
Upgrades over baseline:
- Operates on flat-field + LAB-CLAHE enhanced brightfield images (Micaraseth et al. Section 4.6)
- Uses CIE-LAB opponent color axis (a*) + RGB chromogen dominance for stain-invariant Red CEP17 detection
- Uses large-kernel Black Top-Hat (13x13) + nuclear-relative local optical contrast for Black HER2 detection
- Uses peak_local_max spatial peak splitting to resolve closely spaced / clustered HER2 & CEP17 dots
  (directly addressing merged-cluster undercounting identified in Section 4.6)
"""

from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np
from skimage.feature import peak_local_max

from preprocessing import ImagePreprocessor


class SignalDetector:
    """
    Detects red (CEP17 centromere) and black (HER2 gene) signal dots
    inside the boundaries of individual cell nuclei with cluster separation.
    """

    def __init__(
        self,
        red_min_distance: int = 6,
        black_min_distance: int = 5,
        red_score_thresh: float = 28.0,
        black_contrast_thresh: float = 38.0,
    ):
        self.red_min_distance = red_min_distance
        self.black_min_distance = black_min_distance
        self.red_score_thresh = red_score_thresh
        self.black_contrast_thresh = black_contrast_thresh
        self.preprocessor = ImagePreprocessor()

    def detect_signals_in_crop(
        self,
        cell_crop_flat: np.ndarray,
        cell_crop_enh: np.ndarray,
        cell_mask: np.ndarray,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Detects HER2 (black) and CEP17 (red) dots inside a single cropped nucleus.
        """
        ch, cw = cell_crop_flat.shape[:2]
        if ch < 7 or cw < 7:
            return [], []

        # Allow 1px tolerance at nuclear membrane so edge signals aren't clipped
        mask_tol = cv2.dilate(cell_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        mask_bool = mask_tol > 0

        # Extract channels from illumination-corrected crop (true stain color)
        bf = cell_crop_flat[:, :, 0].astype(np.float32)
        gf = cell_crop_flat[:, :, 1].astype(np.float32)
        rf = cell_crop_flat[:, :, 2].astype(np.float32)

        # LAB opponent a* channel (a* > 128 indicates red chromogen)
        lab_flat = cv2.cvtColor(cell_crop_flat, cv2.COLOR_BGR2LAB).astype(np.float32)
        a_chan = lab_flat[:, :, 1] - 128.0

        # -------------------------------------------------------------
        # 1. CEP17 Detection (Red Signals) via Color Opponent + Peak Splitting
        # -------------------------------------------------------------
        red_rgb_dom = np.maximum(0.0, rf - np.maximum(gf, bf))
        red_lab_dom = np.maximum(0.0, a_chan - 4.0) * 2.2
        red_resp = np.where(mask_bool, 0.6 * red_rgb_dom + 0.4 * red_lab_dom, 0.0)
        red_resp_smooth = cv2.GaussianBlur(red_resp.astype(np.float32), (3, 3), 0.7)

        red_peaks = peak_local_max(
            red_resp_smooth,
            min_distance=self.red_min_distance,
            threshold_abs=self.red_score_thresh,
            exclude_border=False,
        )

        cep17_signals = []
        for py, px in red_peaks:
            if not mask_bool[py, px]:
                continue

            # Local 3x3 verification of Fast Red chromogen properties
            y0, y1 = max(0, py - 1), min(ch, py + 2)
            x0, x1 = max(0, px - 1), min(cw, px + 2)
            patch_r = float(np.mean(rf[y0:y1, x0:x1]))
            patch_g = float(np.mean(gf[y0:y1, x0:x1]))
            patch_b = float(np.mean(bf[y0:y1, x0:x1]))

            if patch_r > 105.0 and patch_r > max(patch_g, patch_b) * 1.25:
                peak_val = float(red_resp_smooth[py, px])
                # Estimate dot radius from half-maximum extent
                radius = self._estimate_dot_radius(red_resp_smooth, px, py, peak_val * 0.5)
                conf = round(float(min(1.0, peak_val / 120.0)), 3)
                cep17_signals.append({
                    "local_pos": (int(px), int(py)),
                    "radius": radius,
                    "color": "red",
                    "confidence": conf,
                })

        # -------------------------------------------------------------
        # 2. HER2 Detection (Black Signals) via Large-Kernel Black Top-Hat + Peak Splitting
        # -------------------------------------------------------------
        gray_flat = cv2.cvtColor(cell_crop_flat, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_enh = cv2.cvtColor(cell_crop_enh, cv2.COLOR_BGR2GRAY)

        # Estimate nuclear chromatin baseline (upper-median brightness inside nucleus)
        nuc_pixels = gray_flat[mask_bool]
        nuc_baseline = float(np.percentile(nuc_pixels, 65)) if nuc_pixels.size > 0 else 160.0

        # Large 13x13 Black Top-Hat handles 3-5 px radius (6-11 px diameter) dots without self-suppression
        kernel_black = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        black_tophat = cv2.morphologyEx(gray_enh, cv2.MORPH_BLACKHAT, kernel_black).astype(np.float32)
        local_darkness = np.maximum(0.0, nuc_baseline - gray_flat)

        # Combined optical darkness & local contrast dip
        black_resp = np.where(mask_bool, 0.55 * black_tophat + 0.45 * local_darkness, 0.0)

        # Mask out confirmed red CEP17 regions so red dots are never counted as black HER2
        for red_sig in cep17_signals:
            rx, ry = red_sig["local_pos"]
            rr = red_sig["radius"] + 3
            cv2.circle(black_resp, (rx, ry), rr, 0.0, -1)

        black_resp_smooth = cv2.GaussianBlur(black_resp.astype(np.float32), (3, 3), 0.7)

        black_peaks = peak_local_max(
            black_resp_smooth,
            min_distance=self.black_min_distance,
            threshold_abs=self.black_contrast_thresh,
            exclude_border=False,
        )

        her2_signals = []
        for py, px in black_peaks:
            if not mask_bool[py, px]:
                continue

            y0, y1 = max(0, py - 1), min(ch, py + 2)
            x0, x1 = max(0, px - 1), min(cw, px + 2)
            patch_gray = float(np.min(gray_flat[y0:y1, x0:x1]))
            patch_red_dom = float(np.mean(red_rgb_dom[y0:y1, x0:x1]))

            # Verify genuine dark silver chromogen dot vs chromatin mottling or red dot edge
            darkness_drop = nuc_baseline - patch_gray
            if darkness_drop >= 40.0 and patch_gray < 125.0 and patch_red_dom < 35.0:
                peak_val = float(black_resp_smooth[py, px])
                radius = self._estimate_dot_radius(black_resp_smooth, px, py, peak_val * 0.5)
                conf = round(float(min(1.0, darkness_drop / 120.0)), 3)
                her2_signals.append({
                    "local_pos": (int(px), int(py)),
                    "radius": radius,
                    "color": "black",
                    "confidence": conf,
                })

        return her2_signals, cep17_signals

    @staticmethod
    def _estimate_dot_radius(resp_map: np.ndarray, cx: int, cy: int, half_thresh: float) -> int:
        """Estimates dot radius (2..6 px) from local full-width half-maximum."""
        h, w = resp_map.shape
        x0, x1 = max(0, cx - 6), min(w, cx + 7)
        y0, y1 = max(0, cy - 6), min(h, cy + 7)
        patch = resp_map[y0:y1, x0:x1]
        area = float(np.sum(patch >= max(1.0, half_thresh)))
        est_r = int(round(np.sqrt(area / np.pi)))
        return int(np.clip(est_r, 2, 6))

    def quantify_slide(
        self,
        img_bgr: np.ndarray,
        cells: List[Dict[str, Any]],
        preprocessed: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Quantifies HER2 and CEP17 signals across all segmented cells in the image.
        """
        if preprocessed is None:
            preprocessed = self.preprocessor.preprocess(img_bgr)

        flatfield = preprocessed["flatfield"]
        enhanced = preprocessed["enhanced"]

        for cell in cells:
            x, y, w, h = cell["bbox"]
            crop_flat = flatfield[y : y + h, x : x + w]
            crop_enh = enhanced[y : y + h, x : x + w]
            cell_mask = cell["mask"]

            her2_local, cep17_local = self.detect_signals_in_crop(crop_flat, crop_enh, cell_mask)

            her2_global = []
            for sig in her2_local:
                lx, ly = sig["local_pos"]
                her2_global.append({
                    "global_pos": (x + lx, y + ly),
                    "local_pos": (lx, ly),
                    "radius": sig["radius"],
                    "confidence": sig["confidence"],
                })

            cep17_global = []
            for sig in cep17_local:
                lx, ly = sig["local_pos"]
                cep17_global.append({
                    "global_pos": (x + lx, y + ly),
                    "local_pos": (lx, ly),
                    "radius": sig["radius"],
                    "confidence": sig["confidence"],
                })

            cell["her2_signals"] = her2_global
            cell["cep17_signals"] = cep17_global
            cell["her2_count"] = len(her2_global)
            cell["cep17_count"] = len(cep17_global)
            cell["cell_ratio"] = (
                round(len(her2_global) / len(cep17_global), 2)
                if len(cep17_global) > 0
                else None
            )

        return cells
