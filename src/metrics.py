"""
metrics.py
Comprehensive Quantitative Evaluation & Benchmarking Module.
Computes both:
1. Reference-Free Quality Metrics (always available on any uploaded slide)
2. Ground-Truth Evaluation Metrics (when *_gt.json annotations are available), matching
   the exact evaluation methodology in Micaraseth et al. (Intelligence-Based Medicine 2026):
   - Cell Segmentation Metrics: Precision, Recall, F1-Score, Mean IoU
   - Signal Detection Metrics: Precision, Recall, F1-Score, Overall Accuracy (%)
   - 3x3 Confusion Matrix (Black HER2, Red CEP17, False Positives, False Negatives - Fig. 5)
   - Counting Error Rate (%) per slide (Table 7)
   - Per-Cell Counting Deviation Statistics: Mean, Std Dev, % within +-1, Histogram (Fig. 8)
   - Clinical Ratio & Status Concordance
"""

import json
import os
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


class EvaluationMetrics:
    """Computes segmentation, detection, counting deviation, and clinical accuracy metrics."""

    @staticmethod
    def load_ground_truth(image_path: str) -> Optional[Dict[str, Any]]:
        """
        Auto-discovers matching *_gt.json file alongside the image,
        or matches original sample GT if uploaded via web UI with a patient_id prefix.
        """
        base = os.path.splitext(image_path)[0]
        gt_path = base + "_gt.json"
        if os.path.exists(gt_path):
            with open(gt_path, "r", encoding="utf-8") as f:
                return json.load(f)

        # Check if filename has a prefix before a known sample name (e.g. c-001_sample_...png)
        folder = os.path.dirname(image_path)
        fname = os.path.basename(image_path)
        if os.path.isdir(folder):
            for entry in os.listdir(folder):
                if entry.endswith("_gt.json"):
                    sample_stem = entry[: -len("_gt.json")]
                    if fname.endswith(sample_stem + os.path.splitext(fname)[1]):
                        with open(os.path.join(folder, entry), "r", encoding="utf-8") as f:
                            return json.load(f)
        return None

    @staticmethod
    def compute_unannotated_metrics(img_bgr: np.ndarray, cells: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Computes reference-free quality & confidence metrics for any analyzed slide
        (works on real clinical uploads without ground truth).
        """
        if not cells:
            return {
                "mean_cell_confidence": 0.0,
                "mean_cell_area_px": 0.0,
                "mean_her2_confidence": 0.0,
                "mean_cep17_confidence": 0.0,
                "mean_signal_snr": 0.0,
            }

        cell_confs = [float(c.get("confidence", 0.0)) for c in cells]
        cell_areas = [float(c.get("area", 0.0)) for c in cells]

        her2_confs = []
        cep17_confs = []
        snrs = []

        gray = np.mean(img_bgr.astype(np.float32), axis=2)

        for c in cells:
            x, y, w, h = c["bbox"]
            roi = gray[y : y + h, x : x + w]
            mask = c["mask"] > 0
            bg_pixels = roi[mask]
            nuc_std = float(np.std(bg_pixels)) + 1e-3
            nuc_mean = float(np.mean(bg_pixels))

            for sig in c.get("her2_signals", []):
                her2_confs.append(float(sig.get("confidence", 0.0)))
                lx, ly = sig["local_pos"]
                if 0 <= ly < h and 0 <= lx < w:
                    snrs.append(abs(nuc_mean - float(roi[ly, lx])) / nuc_std)

            for sig in c.get("cep17_signals", []):
                cep17_confs.append(float(sig.get("confidence", 0.0)))
                lx, ly = sig["local_pos"]
                if 0 <= ly < h and 0 <= lx < w:
                    snrs.append(abs(nuc_mean - float(roi[ly, lx])) / nuc_std)

        return {
            "mean_cell_confidence": round(float(np.mean(cell_confs)), 4),
            "mean_cell_area_px": round(float(np.mean(cell_areas)), 1),
            "mean_her2_confidence": round(float(np.mean(her2_confs)) if her2_confs else 0.0, 4),
            "mean_cep17_confidence": round(float(np.mean(cep17_confs)) if cep17_confs else 0.0, 4),
            "mean_signal_snr": round(float(np.mean(snrs)) if snrs else 0.0, 2),
        }

    @staticmethod
    def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xa = max(x1, x2)
        ya = max(y1, y2)
        xb = min(x1 + w1, x2 + w2)
        yb = min(y1 + h1, y2 + h2)
        inter = max(0, xb - xa) * max(0, yb - ya)
        union = w1 * h1 + w2 * h2 - inter
        return float(inter) / float(union) if union > 0 else 0.0

    @staticmethod
    def _match_points(
        gt_pts: List[Tuple[int, int]],
        pred_pts: List[Tuple[int, int]],
        max_dist: float = 8.0,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Optimal bipartite matching between ground-truth points and predicted points.
        Returns (matched_pairs [(gt_idx, pred_idx)], unmatched_gt_indices, unmatched_pred_indices).
        """
        if not gt_pts or not pred_pts:
            return [], list(range(len(gt_pts))), list(range(len(pred_pts)))

        cost = np.zeros((len(gt_pts), len(pred_pts)), dtype=np.float32)
        for i, (gx, gy) in enumerate(gt_pts):
            for j, (px, py) in enumerate(pred_pts):
                cost[i, j] = np.hypot(gx - px, gy - py)

        row_ind, col_ind = linear_sum_assignment(cost)
        matched = []
        matched_gt = set()
        matched_pred = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= max_dist:
                matched.append((int(r), int(c)))
                matched_gt.add(int(r))
                matched_pred.add(int(c))

        unmatched_gt = [i for i in range(len(gt_pts)) if i not in matched_gt]
        unmatched_pred = [j for j in range(len(pred_pts)) if j not in matched_pred]
        return matched, unmatched_gt, unmatched_pred

    @classmethod
    def evaluate_against_gt(
        cls,
        cells: List[Dict[str, Any]],
        report: Dict[str, Any],
        gt_data: Dict[str, Any],
        signal_match_dist: float = 8.5,
    ) -> Dict[str, Any]:
        """
        Evaluates predicted cells, signals, and clinical ratio against ground truth.
        """
        gt_cells = gt_data.get("cells", [])

        # ------------------------------------------------------------------
        # 1. Cell Segmentation Matching (Hungarian assignment on center dist & IoU)
        # ------------------------------------------------------------------
        n_gt_cells = len(gt_cells)
        n_pred_cells = len(cells)
        matched_cell_pairs = []
        ious = []

        if n_gt_cells > 0 and n_pred_cells > 0:
            dist_mat = np.zeros((n_gt_cells, n_pred_cells), dtype=np.float32)
            for i, gc in enumerate(gt_cells):
                gx, gy = gc["center"]
                for j, pc in enumerate(cells):
                    px, py = pc["center"]
                    dist_mat[i, j] = np.hypot(gx - px, gy - py)

            r_ind, c_ind = linear_sum_assignment(dist_mat)
            for r, c in zip(r_ind, c_ind):
                iou = cls._bbox_iou(tuple(gt_cells[r]["bbox"]), tuple(cells[c]["bbox"]))
                if dist_mat[r, c] <= 30.0 or iou >= 0.45:
                    matched_cell_pairs.append((int(r), int(c)))
                    ious.append(iou)

        cell_tp = len(matched_cell_pairs)
        cell_fp = n_pred_cells - cell_tp
        cell_fn = n_gt_cells - cell_tp
        cell_prec = cell_tp / (cell_tp + cell_fp) if (cell_tp + cell_fp) > 0 else 0.0
        cell_rec = cell_tp / (cell_tp + cell_fn) if (cell_tp + cell_fn) > 0 else 0.0
        cell_f1 = (2 * cell_prec * cell_rec / (cell_prec + cell_rec)) if (cell_prec + cell_rec) > 0 else 0.0
        mean_iou = float(np.mean(ious)) if ious else 0.0

        # ------------------------------------------------------------------
        # 2. Signal Detection Evaluation (Black HER2 & Red CEP17 + Cross-class Confusion)
        # ------------------------------------------------------------------
        gt_black_pts = [tuple(s["pos"]) for gc in gt_cells for s in gc.get("her2_signals", [])]
        gt_red_pts = [tuple(s["pos"]) for gc in gt_cells for s in gc.get("cep17_signals", [])]

        pred_black_pts = [tuple(s["global_pos"]) for pc in cells for s in pc.get("her2_signals", [])]
        pred_red_pts = [tuple(s["global_pos"]) for pc in cells for s in pc.get("cep17_signals", [])]

        matched_b, unm_gt_b_idx, unm_pred_b_idx = cls._match_points(gt_black_pts, pred_black_pts, signal_match_dist)
        matched_r, unm_gt_r_idx, unm_pred_r_idx = cls._match_points(gt_red_pts, pred_red_pts, signal_match_dist)

        tp_black = len(matched_b)
        tp_red = len(matched_r)

        # Check cross-class misclassifications among remaining unmatched signals
        rem_gt_b = [gt_black_pts[i] for i in unm_gt_b_idx]
        rem_pred_r = [pred_red_pts[j] for j in unm_pred_r_idx]
        cross_br, _, _ = cls._match_points(rem_gt_b, rem_pred_r, signal_match_dist)
        black_as_red = len(cross_br)

        rem_gt_r = [gt_red_pts[i] for i in unm_gt_r_idx]
        rem_pred_b = [pred_black_pts[j] for j in unm_pred_b_idx]
        cross_rb, _, _ = cls._match_points(rem_gt_r, rem_pred_b, signal_match_dist)
        red_as_black = len(cross_rb)

        fn_black = max(0, len(unm_gt_b_idx) - black_as_red)
        fn_red = max(0, len(unm_gt_r_idx) - red_as_black)
        fp_black = max(0, len(unm_pred_b_idx) - red_as_black)
        fp_red = max(0, len(unm_pred_r_idx) - black_as_red)

        # Precision / Recall / F1 per class
        black_prec = tp_black / (tp_black + fp_black + red_as_black) if (tp_black + fp_black + red_as_black) > 0 else 0.0
        black_rec = tp_black / len(gt_black_pts) if gt_black_pts else 0.0
        black_f1 = (2 * black_prec * black_rec / (black_prec + black_rec)) if (black_prec + black_rec) > 0 else 0.0

        red_prec = tp_red / (tp_red + fp_red + black_as_red) if (tp_red + fp_red + black_as_red) > 0 else 0.0
        red_rec = tp_red / len(gt_red_pts) if gt_red_pts else 0.0
        red_f1 = (2 * red_prec * red_rec / (red_prec + red_rec)) if (red_prec + red_rec) > 0 else 0.0

        total_matrix = tp_black + tp_red + black_as_red + red_as_black + fn_black + fn_red + fp_black + fp_red
        overall_accuracy = ((tp_black + tp_red) / total_matrix) if total_matrix > 0 else 0.0
        overall_precision = (tp_black + tp_red) / max(1, len(pred_black_pts) + len(pred_red_pts))
        overall_recall = (tp_black + tp_red) / max(1, len(gt_black_pts) + len(gt_red_pts))
        overall_f1 = (
            2 * overall_precision * overall_recall / (overall_precision + overall_recall)
            if (overall_precision + overall_recall) > 0
            else 0.0
        )

        # 3x3 Confusion Matrix matching Paper Figure 5:
        # Rows = Prediction [Black, Red, False Pos], Cols = GT [Black, Red, False Neg]
        confusion_matrix = {
            "pred_black_gt_black": tp_black,
            "pred_black_gt_red": red_as_black,
            "pred_black_gt_fn": fn_black,
            "pred_red_gt_black": black_as_red,
            "pred_red_gt_red": tp_red,
            "pred_red_gt_fn": fn_red,
            "pred_fp_gt_black": fp_black,
            "pred_fp_gt_red": fp_red,
            "total_items": total_matrix,
        }

        # ------------------------------------------------------------------
        # 3. Table 7 Count Error Rate (%) & Section 4.7 Per-Cell Deviation
        # ------------------------------------------------------------------
        gt_total_her2 = gt_data["total_her2"]
        gt_total_cep17 = gt_data["total_cep17"]
        pred_total_her2 = report["total_her2"]
        pred_total_cep17 = report["total_cep17"]

        black_error_pct = abs(pred_total_her2 - gt_total_her2) / max(1, gt_total_her2) * 100.0
        red_error_pct = abs(pred_total_cep17 - gt_total_cep17) / max(1, gt_total_cep17) * 100.0

        dev_black_list = []
        dev_red_list = []
        for gi, pi in matched_cell_pairs:
            dev_black_list.append(cells[pi]["her2_count"] - gt_cells[gi]["her2_count"])
            dev_red_list.append(cells[pi]["cep17_count"] - gt_cells[gi]["cep17_count"])

        def _dev_stats(devs: List[int]) -> Dict[str, Any]:
            if not devs:
                return {"mean": 0.0, "std": 0.0, "within_1_pct": 0.0, "exact_pct": 0.0, "histogram": {}}
            arr = np.array(devs, dtype=np.float32)
            hist = {
                "-2": int(np.sum(arr <= -2)),
                "-1": int(np.sum(arr == -1)),
                "0": int(np.sum(arr == 0)),
                "+1": int(np.sum(arr == 1)),
                "+2": int(np.sum(arr >= 2)),
            }
            return {
                "mean": round(float(np.mean(arr)), 4),
                "std": round(float(np.std(arr)), 4),
                "within_1_pct": round(float(np.mean(np.abs(arr) <= 1.0) * 100.0), 2),
                "exact_pct": round(float(np.mean(arr == 0.0) * 100.0), 2),
                "histogram": hist,
            }

        # ------------------------------------------------------------------
        # 4. Clinical Ratio & Status Concordance
        # ------------------------------------------------------------------
        gt_ratio = gt_data["her2_cep17_ratio"]
        pred_ratio = report["her2_cep17_ratio"]
        ratio_abs_error = round(abs(float(pred_ratio) - float(gt_ratio)), 3) if pred_ratio != float("inf") else None
        gt_status_norm = gt_data["status"].split()[0].upper()
        pred_status_norm = report["status"].split()[0].upper()
        status_match = (gt_status_norm == pred_status_norm)

        return {
            "has_ground_truth": True,
            "segmentation": {
                "gt_cells": n_gt_cells,
                "pred_cells": n_pred_cells,
                "tp": cell_tp,
                "fp": cell_fp,
                "fn": cell_fn,
                "precision_pct": round(cell_prec * 100.0, 2),
                "recall_pct": round(cell_rec * 100.0, 2),
                "f1_pct": round(cell_f1 * 100.0, 2),
                "mean_iou": round(mean_iou, 4),
            },
            "signal_detection": {
                "overall_accuracy_pct": round(overall_accuracy * 100.0, 2),
                "overall_precision_pct": round(overall_precision * 100.0, 2),
                "overall_recall_pct": round(overall_recall * 100.0, 2),
                "overall_f1_pct": round(overall_f1 * 100.0, 2),
                "her2_black": {
                    "gt_count": len(gt_black_pts),
                    "pred_count": len(pred_black_pts),
                    "tp": tp_black,
                    "fp": fp_black,
                    "fn": fn_black,
                    "precision_pct": round(black_prec * 100.0, 2),
                    "recall_pct": round(black_rec * 100.0, 2),
                    "f1_pct": round(black_f1 * 100.0, 2),
                    "count_error_pct": round(black_error_pct, 2),
                },
                "cep17_red": {
                    "gt_count": len(gt_red_pts),
                    "pred_count": len(pred_red_pts),
                    "tp": tp_red,
                    "fp": fp_red,
                    "fn": fn_red,
                    "precision_pct": round(red_prec * 100.0, 2),
                    "recall_pct": round(red_rec * 100.0, 2),
                    "f1_pct": round(red_f1 * 100.0, 2),
                    "count_error_pct": round(red_error_pct, 2),
                },
                "confusion_matrix": confusion_matrix,
            },
            "counting_deviations": {
                "her2_black": _dev_stats(dev_black_list),
                "cep17_red": _dev_stats(dev_red_list),
            },
            "clinical_concordance": {
                "gt_ratio": gt_ratio,
                "pred_ratio": pred_ratio,
                "ratio_abs_error": ratio_abs_error,
                "gt_status": gt_data["status"],
                "pred_status": report["status"],
                "status_concordant": status_match,
            },
        }
