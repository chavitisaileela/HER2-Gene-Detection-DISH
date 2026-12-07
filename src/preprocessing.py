"""
preprocessing.py
Brightfield DISH Image Preprocessing & Stain Normalization Module.
Implements the image enhancement recommendations from Micaraseth et al. (2026), Section 4.6:
- Brightfield illumination / flat-field correction (eliminates vignetting)
- Color normalization via percentile white-balancing
- Adaptive Histogram Equalization (CLAHE) in CIE-LAB color space to boost signal-background contrast
  without distorting chromogen hue.
"""

from typing import Tuple, Dict
import cv2
import numpy as np


class ImagePreprocessor:
    """
    Preprocesses brightfield DISH histopathology images to improve
    cell boundary clarity and chromogenic dot contrast prior to detection.
    """

    def __init__(
        self,
        clahe_clip_limit: float = 2.2,
        clahe_tile_grid: Tuple[int, int] = (16, 16),
        enable_flatfield: bool = True,
        enable_clahe: bool = True,
    ):
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid = clahe_tile_grid
        self.enable_flatfield = enable_flatfield
        self.enable_clahe = enable_clahe

    @staticmethod
    def estimate_background_white(img_bgr: np.ndarray) -> np.ndarray:
        """Estimates brightfield background white level per channel using 95th percentile."""
        bg_white = np.percentile(img_bgr.reshape(-1, 3), 95, axis=0)
        return np.clip(bg_white, 180.0, 255.0).astype(np.float32)

    def correct_illumination(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Corrects uneven brightfield microscope illumination / vignetting
        using large-kernel morphological closing to estimate smooth background field.
        """
        # Downsample for fast background estimation
        h, w = img_bgr.shape[:2]
        scale = 0.25
        small = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

        # Large morphological closing removes nuclei/dots, leaving smooth background illumination
        ksize = 25
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
        bg_small = cv2.GaussianBlur(bg_small, (21, 21), 0)
        bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        # Normalize to uniform target brightfield intensity (242)
        target_white = np.array([242.0, 241.0, 240.0], dtype=np.float32)
        corrected = (img_bgr.astype(np.float32) / np.maximum(bg_full, 30.0)) * target_white
        return np.clip(corrected, 0, 255).astype(np.uint8)

    def apply_lab_clahe(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Applies CLAHE on the L* (lightness) channel in CIE-LAB space.
        Enhances local contrast between chromogenic signals, chromatin, and cytoplasm
        while preserving original stain colors (Fast Red, Silver Black, Hematoxylin).
        """
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_tile_grid,
        )
        l_enhanced = clahe.apply(l_chan)

        merged_lab = cv2.merge([l_enhanced, a_chan, b_chan])
        return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    @staticmethod
    def compute_optical_density(img_bgr: np.ndarray) -> np.ndarray:
        """
        Converts brightfield RGB transmission image to Beer-Lambert Optical Density (OD):
            OD = -log10((I + 1) / I_0)
        Higher OD values correspond to denser stain absorption.
        """
        bg_white = ImagePreprocessor.estimate_background_white(img_bgr)
        norm = (img_bgr.astype(np.float32) + 1.0) / (bg_white + 1.0)
        norm = np.clip(norm, 1e-3, 1.0)
        od = -np.log10(norm)
        return od

    def preprocess(self, img_bgr: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Runs the complete preprocessing pipeline and returns intermediate maps.

        Returns:
            Dict with:
                - 'raw': Original BGR image
                - 'flatfield': Illumination-corrected BGR image
                - 'enhanced': Flat-field + LAB-CLAHE enhanced BGR image
                - 'od': Optical Density map (H, W, 3) float32
        """
        work = img_bgr.copy()
        if self.enable_flatfield:
            flatfield = self.correct_illumination(work)
        else:
            flatfield = work

        if self.enable_clahe:
            enhanced = self.apply_lab_clahe(flatfield)
        else:
            enhanced = flatfield

        od = self.compute_optical_density(flatfield)

        return {
            "raw": img_bgr,
            "flatfield": flatfield,
            "enhanced": enhanced,
            "od": od,
        }
