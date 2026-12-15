"""
visualizer.py
Visualization and Diagnostic Report Generation Module.
Recreates and extends visualizations from Micaraseth et al. (Intelligence-Based Medicine 2026):
- Figure 4: Annotated slide with green bounding boxes and per-cell signal counts, plus cropped nucleus gallery.
- Figure 5: 3x3 Object Detection Confusion Matrix Heatmap.
- Figure 7: 4-stage pipeline visualization (Segmentation, HER2, CEP17, Final Merged).
- Figure 8: Histogram of Counting Deviations (Red CEP17 vs Black HER2).
"""

from typing import List, Dict, Any, Optional
import cv2
import numpy as np


class DISHVisualizer:
    """Generates visual overlays, confusion matrices, and deviation charts for DISH analysis."""

    @staticmethod
    def _draw_signal_square_and_circle(img: np.ndarray, cx: int, cy: int, radius: int, color: tuple, thickness: int = 1):
        """Draws both a localization circle and a YOLO detection square around a signal dot."""
        cv2.circle(img, (cx, cy), radius + 2, color, thickness, cv2.LINE_AA)
        half = radius + 4
        cv2.rectangle(img, (cx - half, cy - half), (cx + half, cy + half), color, thickness)

    @staticmethod
    def draw_annotated_slide(
        img_bgr: np.ndarray, cells: List[Dict[str, Any]], draw_signals: bool = True
    ) -> np.ndarray:
        """
        Draws green square bounding boxes around detected nuclei and both squares + circles
        around HER2 (blue) and CEP17 (red) signals.
        """
        annotated = img_bgr.copy()

        for cell in cells:
            x, y, w, h = cell["bbox"]
            her2_cnt = cell.get("her2_count", 0)
            cep17_cnt = cell.get("cep17_count", 0)

            # Green square bounding box around cancer cell nucleus
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 2)

            label = f"#{cell.get('cell_id', '')} H:{her2_cnt} C:{cep17_cnt}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(annotated, (x, max(0, y - lh - 6)), (x + lw + 6, y), (0, 175, 0), -1)
            cv2.putText(
                annotated,
                label,
                (x + 3, max(lh + 2, y - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            if draw_signals:
                for sig in cell.get("her2_signals", []):
                    gx, gy = sig["global_pos"]
                    DISHVisualizer._draw_signal_square_and_circle(annotated, gx, gy, sig["radius"], (255, 90, 0), 1)
                for sig in cell.get("cep17_signals", []):
                    gx, gy = sig["global_pos"]
                    DISHVisualizer._draw_signal_square_and_circle(annotated, gx, gy, sig["radius"], (0, 0, 240), 1)

        return annotated

    @staticmethod
    def create_cropped_cell_gallery(
        img_bgr: np.ndarray, cells: List[Dict[str, Any]], max_cells: int = 15, thumb_size: int = 128
    ) -> np.ndarray:
        """
        Generates a horizontal strip gallery of cropped individual cells
        with square boxes and circles around detected signals.
        """
        if not cells:
            return np.ones((thumb_size, thumb_size, 3), dtype=np.uint8) * 255

        display_cells = cells[:max_cells]
        thumbs = []

        for cell in display_cells:
            x, y, w, h = cell["bbox"]
            crop = img_bgr[y : y + h, x : x + w].copy()

            # Draw nuclear segmentation contour outline (matching Fig. 4 Crop Images)
            if "contour" in cell and cell["contour"] is not None:
                shifted = cell["contour"] - np.array([x, y])
                cv2.drawContours(crop, [shifted], -1, (0, 230, 200), 2)

            for sig in cell.get("her2_signals", []):
                lx, ly = sig["local_pos"]
                DISHVisualizer._draw_signal_square_and_circle(crop, lx, ly, sig["radius"], (255, 90, 0), 1)
            for sig in cell.get("cep17_signals", []):
                lx, ly = sig["local_pos"]
                DISHVisualizer._draw_signal_square_and_circle(crop, lx, ly, sig["radius"], (0, 0, 240), 1)

            padded = np.ones((thumb_size, thumb_size, 3), dtype=np.uint8) * 244
            scale = min((thumb_size - 24) / max(w, 1), (thumb_size - 28) / max(h, 1))
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

            ox = (thumb_size - nw) // 2
            oy = (thumb_size - nh - 20) // 2
            padded[oy : oy + nh, ox : ox + nw] = resized

            cv2.rectangle(padded, (0, 0), (thumb_size - 1, thumb_size - 1), (190, 190, 190), 1)
            tag = f"#{cell['cell_id']} H:{cell.get('her2_count', 0)} C:{cell.get('cep17_count', 0)}"
            cv2.putText(padded, tag, (6, thumb_size - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 1, cv2.LINE_AA)
            thumbs.append(padded)

        return np.hstack(thumbs)

    @staticmethod
    def create_figure7_stages(
        img_bgr: np.ndarray, cells: List[Dict[str, Any]], crop_box: Optional[tuple] = None
    ) -> np.ndarray:
        """
        Creates a 4-panel comparison matching Figure 7 in the paper:
        (a) Segmentation results
        (b) HER2 annotation (black signals)
        (c) CEP17 annotation (red signals)
        (d) Final detection output
        """
        h, w = img_bgr.shape[:2]
        if crop_box is None:
            cw, ch = min(560, w), min(560, h)
            # Pick ROI centered on highest local cell density
            best_x0, best_y0, best_cnt = max(0, w // 2 - cw // 2), max(0, h // 2 - ch // 2), -1
            if cells:
                for c in cells[:15]:
                    cx, cy = c["center"]
                    x0 = int(np.clip(cx - cw // 2, 0, max(0, w - cw)))
                    y0 = int(np.clip(cy - ch // 2, 0, max(0, h - ch)))
                    cnt = sum(1 for o in cells if x0 <= o["center"][0] < x0 + cw and y0 <= o["center"][1] < y0 + ch)
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_x0, best_y0 = x0, y0
            crop_box = (best_x0, best_y0, cw, ch)

        x0, y0, cw, ch = crop_box
        base_roi = img_bgr[y0 : y0 + ch, x0 : x0 + cw].copy()

        # Panel A: Nucleus Segmentation
        panel_a = base_roi.copy()
        mask_overlay = base_roi.copy()
        for cell in cells:
            cx, cy = cell["center"]
            if x0 <= cx < x0 + cw and y0 <= cy < y0 + ch:
                shifted_cnt = cell["contour"] - np.array([x0, y0])
                cv2.drawContours(mask_overlay, [shifted_cnt], -1, (0, 230, 0), -1)
                cv2.drawContours(panel_a, [shifted_cnt], -1, (0, 180, 0), 2)
        cv2.addWeighted(mask_overlay, 0.32, panel_a, 0.68, 0, panel_a)
        cv2.putText(panel_a, "(a) Nucleus Segmentation", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 110, 0), 2, cv2.LINE_AA)

        # Panel B: HER2 Black Signal Annotation (Square + Circle)
        panel_b = base_roi.copy()
        for cell in cells:
            for sig in cell.get("her2_signals", []):
                gx, gy = sig["global_pos"]
                if x0 <= gx < x0 + cw and y0 <= gy < y0 + ch:
                    DISHVisualizer._draw_signal_square_and_circle(panel_b, gx - x0, gy - y0, sig["radius"] + 1, (255, 90, 0), 2)
        cv2.putText(panel_b, "(b) HER2 Annotation (Black)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 0, 0), 2, cv2.LINE_AA)

        # Panel C: CEP17 Red Signal Annotation (Square + Circle)
        panel_c = base_roi.copy()
        for cell in cells:
            for sig in cell.get("cep17_signals", []):
                gx, gy = sig["global_pos"]
                if x0 <= gx < x0 + cw and y0 <= gy < y0 + ch:
                    DISHVisualizer._draw_signal_square_and_circle(panel_c, gx - x0, gy - y0, sig["radius"] + 1, (0, 0, 240), 2)
        cv2.putText(panel_c, "(c) CEP17 Annotation (Red)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 210), 2, cv2.LINE_AA)

        # Panel D: Merged Detection Output (Cell Squares + Signal Circles/Squares)
        panel_d = base_roi.copy()
        for cell in cells:
            x, y, bw, bh = cell["bbox"]
            if x0 <= (x + bw // 2) < x0 + cw and y0 <= (y + bh // 2) < y0 + ch:
                cv2.rectangle(panel_d, (x - x0, y - y0), (x - x0 + bw, y - y0 + bh), (0, 200, 0), 2)
                for sig in cell.get("her2_signals", []):
                    gx, gy = sig["global_pos"]
                    DISHVisualizer._draw_signal_square_and_circle(panel_d, gx - x0, gy - y0, sig["radius"], (255, 90, 0), 1)
                for sig in cell.get("cep17_signals", []):
                    gx, gy = sig["global_pos"]
                    DISHVisualizer._draw_signal_square_and_circle(panel_d, gx - x0, gy - y0, sig["radius"], (0, 0, 240), 1)
        cv2.putText(panel_d, "(d) Final Merged Detection", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 120, 0), 2, cv2.LINE_AA)

        top_row = np.hstack([panel_a, panel_b])
        bot_row = np.hstack([panel_c, panel_d])
        return np.vstack([top_row, bot_row])

    @staticmethod
    def create_confusion_matrix_image(cm: Dict[str, int], title: str = "Signal Detection Confusion Matrix") -> np.ndarray:
        """
        Renders a clean 3x3 Confusion Matrix heatmap matching Figure 5 of Micaraseth et al. (2026).
        Rows: Prediction [Black, Red, False Pos]
        Cols: Ground Truth [Black, Red, False Neg]
        """
        W, H = 680, 520
        canvas = np.ones((H, W, 3), dtype=np.uint8) * 255

        cv2.putText(canvas, title, (70, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Ground Truth", (290, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 70), 1, cv2.LINE_AA)

        col_labels = ["Black (HER2)", "Red (CEP17)", "Missed (FN)"]
        row_labels = ["Pred Black", "Pred Red", "False Pos"]

        matrix = [
            [cm.get("pred_black_gt_black", 0), cm.get("pred_black_gt_red", 0), cm.get("pred_black_gt_fn", 0)],
            [cm.get("pred_red_gt_black", 0), cm.get("pred_red_gt_red", 0), cm.get("pred_red_gt_fn", 0)],
            [cm.get("pred_fp_gt_black", 0), cm.get("pred_fp_gt_red", 0), 0],
        ]
        total = max(1, cm.get("total_items", sum(sum(r) for r in matrix)))

        start_x, start_y = 140, 115
        cell_w, cell_h = 160, 115

        for c_idx, c_lbl in enumerate(col_labels):
            tx = start_x + c_idx * cell_w + 20
            cv2.putText(canvas, c_lbl, (tx, start_y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1, cv2.LINE_AA)

        for r_idx, r_lbl in enumerate(row_labels):
            ty = start_y + r_idx * cell_h + cell_h // 2 + 5
            cv2.putText(canvas, r_lbl, (20, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1, cv2.LINE_AA)

            for c_idx in range(3):
                val = matrix[r_idx][c_idx]
                pct = (val / total) * 100.0
                x1 = start_x + c_idx * cell_w
                y1 = start_y + r_idx * cell_h
                x2, y2 = x1 + cell_w, y1 + cell_h

                # Color shading (diagonal green/blue intensity, off-diagonal warm tint)
                ratio = min(1.0, val / max(1, total * 0.6))
                if r_idx == c_idx and r_idx < 2:
                    # True positive cells in rich blue/purple-teal
                    bg_col = (
                        int(245 - ratio * 120),
                        int(248 - ratio * 65),
                        int(235 - ratio * 180),
                    )
                else:
                    bg_col = (
                        int(248 - ratio * 40),
                        int(245 - ratio * 130),
                        int(250 - ratio * 20),
                    )

                cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_col, -1)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (180, 180, 180), 1)

                txt_col = (25, 25, 25)
                cv2.putText(canvas, f"{val}", (x1 + 58, y1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, txt_col, 2, cv2.LINE_AA)
                cv2.putText(canvas, f"({pct:.1f}%)", (x1 + 44, y1 + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 70, 70), 1, cv2.LINE_AA)

        return canvas

    @staticmethod
    def create_deviation_histogram_image(
        dev_black: Dict[str, Any], dev_red: Dict[str, Any]
    ) -> np.ndarray:
        """
        Renders side-by-side per-cell Counting Deviation Histogram matching Figure 8 of the paper.
        """
        W, H = 720, 440
        canvas = np.ones((H, W, 3), dtype=np.uint8) * 255

        cv2.putText(
            canvas,
            "Per-Cell Counting Deviation Distribution (Fig. 8)",
            (110, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )

        bins = ["-2", "-1", "0", "+1", "+2"]
        hist_b = dev_black.get("histogram", {})
        hist_r = dev_red.get("histogram", {})
        max_freq = max(1, max([hist_b.get(b, 0) for b in bins] + [hist_r.get(b, 0) for b in bins]))

        plot_x0, plot_y0 = 80, 80
        plot_w, plot_h = 580, 260
        cv2.rectangle(canvas, (plot_x0, plot_y0), (plot_x0 + plot_w, plot_y0 + plot_h), (248, 249, 251), -1)
        cv2.line(canvas, (plot_x0, plot_y0), (plot_x0, plot_y0 + plot_h), (80, 80, 80), 2)
        cv2.line(canvas, (plot_x0, plot_y0 + plot_h), (plot_x0 + plot_w, plot_y0 + plot_h), (80, 80, 80), 2)

        # Y-axis ticks
        for frac in [0.25, 0.5, 0.75, 1.0]:
            yy = int(plot_y0 + plot_h - frac * (plot_h - 20))
            cv2.line(canvas, (plot_x0, yy), (plot_x0 + plot_w, yy), (225, 225, 225), 1)
            cv2.putText(canvas, f"{int(round(max_freq * frac))}", (35, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1)

        group_w = plot_w // len(bins)
        bar_w = 36

        for i, b_lbl in enumerate(bins):
            gx = plot_x0 + i * group_w + group_w // 2
            val_r = hist_r.get(b_lbl, 0)
            val_b = hist_b.get(b_lbl, 0)

            hr = int((val_r / max_freq) * (plot_h - 25))
            hb = int((val_b / max_freq) * (plot_h - 25))

            # Red bar (CEP17)
            rx1, rx2 = gx - bar_w - 3, gx - 3
            ry1, ry2 = plot_y0 + plot_h - hr, plot_y0 + plot_h
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (90, 90, 225), -1)
            cv2.putText(canvas, str(val_r), (rx1 + 8, max(plot_y0 + 15, ry1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (50, 50, 180), 1)

            # Black/Slate bar (HER2)
            bx1, bx2 = gx + 3, gx + bar_w + 3
            by1, by2 = plot_y0 + plot_h - hb, plot_y0 + plot_h
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (95, 70, 75), -1)
            cv2.putText(canvas, str(val_b), (bx1 + 8, max(plot_y0 + 15, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 40, 40), 1)

            cv2.putText(canvas, b_lbl, (gx - 10, plot_y0 + plot_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)

        cv2.putText(canvas, "Counting Error (Predicted - Ground Truth)", (215, H - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 60), 1, cv2.LINE_AA)

        # Legend + Stats summary at bottom
        cv2.rectangle(canvas, (120, H - 35), (138, H - 20), (90, 90, 225), -1)
        cv2.putText(
            canvas,
            f"CEP17 (Red): Mean={dev_red.get('mean', 0):.3f}, SD={dev_red.get('std', 0):.3f}",
            (145, H - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (40, 40, 40),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (430, H - 35), (448, H - 20), (95, 70, 75), -1)
        cv2.putText(
            canvas,
            f"HER2 (Black): Mean={dev_black.get('mean', 0):.3f}, SD={dev_black.get('std', 0):.3f}",
            (455, H - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (40, 40, 40),
            1,
            cv2.LINE_AA,
        )

        return canvas
