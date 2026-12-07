"""
cell_segmentation.py
Enhanced Cell Nucleus Segmentation and Top-Candidate Selection Module.
Upgrades over baseline:
- Illumination-normalized Optical Density (OD) & CIE-LAB hematoxylin extraction
- Morphological hole-filling to keep nuclei intact despite bright regions
- Distance-transform + Peak-Local-Maxima Watershed segmentation to separate touching nuclei
- Multi-factor morphological confidence scoring (circularity, solidity, area, contrast SNR)
"""

from typing import List, Dict, Any, Optional
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from preprocessing import ImagePreprocessor


class CellSegmenter:
    """
    Segments individual nuclei from brightfield DISH histopathology images,
    separates touching nuclei via watershed, applies pathologist inclusion criteria,
    and ranks them by morphological confidence score.
    """

    def __init__(
        self,
        min_area: int = 600,
        max_area: int = 15000,
        min_circularity: float = 0.45,
        min_solidity: float = 0.78,
        max_aspect_ratio: float = 2.2,
        border_margin: int = 16,
        min_nucleus_distance: int = 36,
    ):
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity
        self.min_solidity = min_solidity
        self.max_aspect_ratio = max_aspect_ratio
        self.border_margin = border_margin
        self.min_nucleus_distance = min_nucleus_distance
        self.preprocessor = ImagePreprocessor()

    def segment_nuclei(
        self,
        img_bgr: np.ndarray,
        top_k: int = 100,
        preprocessed: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Segments nuclei from a DISH image and returns the top-ranked cells.
        """
        h, w = img_bgr.shape[:2]

        if preprocessed is None:
            preprocessed = self.preprocessor.preprocess(img_bgr)

        flatfield = preprocessed["flatfield"]
        od = preprocessed["od"]

        # 1. Hematoxylin Optical Density + LAB blue-channel response
        # Hematoxylin absorbs red & green wavelengths strongly while transmitting blue
        hema_od = 0.55 * od[:, :, 2] + 0.35 * od[:, :, 1] + 0.10 * od[:, :, 0]
        hema_norm = cv2.normalize(hema_od, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Smooth to merge internal dots/chromatin into continuous nuclear body
        blurred = cv2.GaussianBlur(hema_norm, (9, 9), 2.0)

        # 2. Otsu thresholding + hole filling + noise opening
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Close small gaps on border and fill internal holes
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        filled = ndi.binary_fill_holes(closed > 0).astype(np.uint8) * 255

        # Remove thin stromal streaks and debris
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        fg_mask = cv2.morphologyEx(filled, cv2.MORPH_OPEN, open_kernel, iterations=1)

        # 3. Distance-Transform Watershed to split touching nuclei
        dist_map = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
        dist_smooth = cv2.GaussianBlur(dist_map, (7, 7), 1.5)

        coords = peak_local_max(
            dist_smooth,
            min_distance=self.min_nucleus_distance,
            threshold_abs=10.0,
            labels=(fg_mask > 0).astype(np.int32),
        )

        markers = np.zeros((h, w), dtype=np.int32)
        for idx, (ry, rx) in enumerate(coords, start=1):
            markers[ry, rx] = idx

        if len(coords) > 0:
            labels = watershed(-dist_smooth, markers, mask=(fg_mask > 0))
        else:
            _, labels = cv2.connectedComponents(fg_mask)

        # 4. Extract & filter individual nuclear regions
        candidate_cells = []
        unique_labels = np.unique(labels)

        for lbl in unique_labels:
            if lbl == 0:
                continue

            obj_mask = (labels == lbl).astype(np.uint8) * 255
            contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)

            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, cw, ch = cv2.boundingRect(cnt)

            # Exclusion Criterion 1: Border-clipped nuclei
            if (
                x <= self.border_margin
                or y <= self.border_margin
                or (x + cw) >= (w - self.border_margin)
                or (y + ch) >= (h - self.border_margin)
            ):
                continue

            # Exclusion Criterion 2: Aspect ratio
            aspect_ratio = max(cw, ch) / (min(cw, ch) + 1e-5)
            if aspect_ratio > self.max_aspect_ratio:
                continue

            # Exclusion Criterion 3: Circularity
            perimeter = cv2.arcLength(cnt, True)
            if perimeter <= 0:
                continue
            circularity = (4.0 * np.pi * area) / (perimeter * perimeter)
            if circularity < self.min_circularity:
                continue

            # Exclusion Criterion 4: Solidity (filters irregular overlapping clumps)
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / float(hull_area) if hull_area > 0 else 0.0
            if solidity < self.min_solidity:
                continue

            # Centroid
            moments = cv2.moments(cnt)
            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
            else:
                cx, cy = x + cw // 2, y + ch // 2

            # Stain contrast check (exclude faint stromal ghosts)
            roi_hema = hema_norm[y : y + ch, x : x + cw]
            local_mask = obj_mask[y : y + ch, x : x + cw]
            mean_stain = float(np.mean(roi_hema[local_mask > 0]))
            if mean_stain < 25.0:
                continue

            # Multi-factor Morphological Confidence Score
            ideal_area = 4600.0
            area_score = np.exp(-0.5 * ((area - ideal_area) / 2800.0) ** 2)
            circularity_score = min(1.0, circularity)
            solidity_score = min(1.0, solidity)
            contrast_score = min(1.0, mean_stain / 110.0)

            confidence = round(
                float(
                    0.35 * circularity_score
                    + 0.25 * solidity_score
                    + 0.25 * area_score
                    + 0.15 * contrast_score
                ),
                4,
            )

            candidate_cells.append({
                "bbox": (x, y, cw, ch),
                "center": (cx, cy),
                "area": int(area),
                "circularity": round(float(circularity), 3),
                "solidity": round(float(solidity), 3),
                "contour": cnt,
                "mask": local_mask,
                "confidence": confidence,
            })

        # Rank cells by confidence descending and assign 1-based IDs
        candidate_cells.sort(key=lambda c: c["confidence"], reverse=True)
        selected_cells = candidate_cells[:top_k]

        for idx, cell in enumerate(selected_cells, 1):
            cell["cell_id"] = idx

        return selected_cells
