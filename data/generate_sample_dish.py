"""
generate_sample_dish.py
Generates realistic brightfield Dual In Situ Hybridization (DISH) images along with
exact Ground Truth (GT) JSON annotations for objective evaluation of:
- Nucleus segmentation (bounding boxes, centers, radii, areas)
- HER2 (black) and CEP17 (red) intracellular signal localization and counts
- Clinical HER2/CEP17 ratio and amplification status

Simulates realistic pathology conditions described in Micaraseth et al. (2026):
- Variable hematoxylin nuclear staining intensity and internal chromatin texture
- Uneven brightfield illumination and stromal fibers
- Occasional touching nuclei and closely spaced signal clusters
- 4-slide multi-condition benchmark suite (matching Table 7 evaluation protocol)
"""

import os
import json
import numpy as np
import cv2


def _place_signal_in_nucleus(
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    angle_deg: float,
    existing_pts: list,
    min_dist: float = 8.0,
    max_attempts: int = 80,
):
    """Places a signal dot strictly inside the rotated ellipse with minimum spacing."""
    angle_rad = np.deg2rad(angle_deg)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    for _ in range(max_attempts):
        # Keep inside 0.72 of nuclear radius so dots are clearly intracellular
        r_frac = np.sqrt(np.random.uniform(0.0, 0.52))
        theta = np.random.uniform(0, 2 * np.pi)
        lx = r_frac * rx * np.cos(theta)
        ly = r_frac * ry * np.sin(theta)

        # Rotate to image coordinates
        sx = int(round(cx + lx * cos_a - ly * sin_a))
        sy = int(round(cy + lx * sin_a + ly * cos_a))

        too_close = False
        for ex, ey in existing_pts:
            if np.hypot(sx - ex, sy - ey) < min_dist:
                too_close = True
                break
        if not too_close:
            return sx, sy
    return None


def generate_dish_image(
    output_path: str,
    num_cells: int = 35,
    mode: str = "positive",
    img_size: tuple = (1500, 1500),
    seed: int = 42,
    stain_variation: float = 0.0,
    allow_touching_nuclei: bool = True,
):
    """
    Generates a synthetic brightfield DISH image and its Ground Truth JSON file.
    """
    np.random.seed(seed)
    h, w = img_size

    # 1. Realistic brightfield background with subtle illumination gradient (vignetting)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy_img, cx_img = h / 2.0, w / 2.0
    dist_norm = np.sqrt(((xx - cx_img) / (w * 0.7)) ** 2 + ((yy - cy_img) / (h * 0.7)) ** 2)
    vignette = 246.0 - 14.0 * (dist_norm ** 2) - stain_variation * 10.0

    bg = np.stack([vignette, vignette - 1.0, vignette - 2.0], axis=-1)
    noise = np.random.normal(0, 4.0 + stain_variation * 2.0, (h, w, 3))
    bg = np.clip(bg + noise, 200, 255).astype(np.uint8)

    # Subtle stromal collagen / fiber streaks in background
    for _ in range(16):
        pt1 = (np.random.randint(0, w), np.random.randint(0, h))
        pt2 = (pt1[0] + np.random.randint(-240, 240), pt1[1] + np.random.randint(-240, 240))
        streak_col = (
            int(226 - stain_variation * 8),
            int(220 - stain_variation * 8),
            int(232 - stain_variation * 6),
        )
        cv2.line(bg, pt1, pt2, streak_col, thickness=np.random.randint(2, 6))

    # Occasional faint out-of-focus background debris (should be rejected by segmenter)
    for _ in range(5):
        dx = np.random.randint(50, w - 50)
        dy = np.random.randint(50, h - 50)
        cv2.circle(bg, (dx, dy), np.random.randint(6, 12), (205, 200, 210), -1)

    img = bg.copy()
    gt_cells = []
    placed_ellipses = []

    # 2. Place cell nuclei
    attempts = 0
    while len(gt_cells) < num_cells and attempts < 2000:
        attempts += 1
        cx = np.random.randint(90, w - 90)
        cy = np.random.randint(90, h - 90)
        rx = np.random.randint(32, 48)
        ry = np.random.randint(28, 46)
        angle = np.random.randint(0, 180)
        r_max = max(rx, ry)

        # Collision / spacing check
        min_gap = 6 if allow_touching_nuclei else 18
        collision = False
        for ocx, ocy, orad in placed_ellipses:
            if np.hypot(cx - ocx, cy - ocy) < (r_max + orad + min_gap):
                collision = True
                break
        if collision:
            continue

        placed_ellipses.append((cx, cy, r_max))

        # Variable hematoxylin blue/purple nuclear staining
        stain_shift = np.random.uniform(-12, 12) - stain_variation * 10
        nuc_b = int(np.clip(198 + stain_shift, 155, 220))
        nuc_g = int(np.clip(172 + stain_shift, 130, 195))
        nuc_r = int(np.clip(138 + stain_shift, 100, 165))

        border_b = int(max(95, nuc_b - 32))
        border_g = int(max(80, nuc_g - 35))
        border_r = int(max(65, nuc_r - 30))

        # Draw soft hematoxylin nucleus with internal chromatin texture
        nucleus_layer = img.copy()
        cv2.ellipse(nucleus_layer, (cx, cy), (rx, ry), angle, 0, 360, (nuc_b, nuc_g, nuc_r), -1)
        cv2.ellipse(nucleus_layer, (cx, cy), (rx, ry), angle, 0, 360, (border_b, border_g, border_r), 2)

        # Subtle internal chromatin mottling (makes black dot detection realistic!)
        for _ in range(4):
            offset_x = cx + np.random.randint(-rx // 2, rx // 2 + 1)
            offset_y = cy + np.random.randint(-ry // 2, ry // 2 + 1)
            cv2.circle(
                nucleus_layer,
                (offset_x, offset_y),
                np.random.randint(6, 13),
                (nuc_b - 15, nuc_g - 16, nuc_r - 14),
                -1,
            )

        alpha = np.random.uniform(0.72, 0.84)
        cv2.addWeighted(nucleus_layer, alpha, img, 1.0 - alpha, 0, img)

        # 3. Determine biological HER2 & CEP17 counts
        if mode == "positive":
            num_her2 = int(np.random.randint(4, 9))
            num_cep17 = int(np.random.randint(1, 3))
        elif mode == "negative":
            num_her2 = int(np.random.randint(1, 3))
            num_cep17 = int(np.random.randint(1, 3))
        elif mode == "borderline":
            num_her2 = int(np.random.choice([3, 4]))
            num_cep17 = 2
        else:  # varied_positive (high copy number + uneven staining)
            num_her2 = int(np.random.randint(5, 10))
            num_cep17 = int(np.random.randint(1, 3))

        existing_pts = []
        gt_cep17 = []
        gt_her2 = []

        # 4. Draw Red CEP17 signals (Fast Red chromogen)
        for _ in range(num_cep17):
            pt = _place_signal_in_nucleus(cx, cy, rx, ry, angle, existing_pts, min_dist=9.0)
            if pt is None:
                continue
            sx, sy = pt
            existing_pts.append((sx, sy))
            dot_r = int(np.random.randint(3, 5))

            # Fast Red hue with slight biological intensity variation
            red_val = int(np.clip(215 - stain_variation * 18 + np.random.randint(-12, 12), 165, 240))
            cv2.circle(img, (sx, sy), dot_r + 1, (55, 45, red_val - 30), 1)
            cv2.circle(img, (sx, sy), dot_r, (38, 28, red_val), -1)
            gt_cep17.append({"pos": [sx, sy], "radius": dot_r})

        # 5. Draw Black HER2 signals (Silver acetate chromogen)
        # Allow slightly tighter spacing (7.5px) to test close-dot cluster resolution
        for _ in range(num_her2):
            pt = _place_signal_in_nucleus(cx, cy, rx, ry, angle, existing_pts, min_dist=7.5)
            if pt is None:
                continue
            sx, sy = pt
            existing_pts.append((sx, sy))
            dot_r = int(np.random.randint(3, 5))

            dark_val = int(np.clip(26 + stain_variation * 14 + np.random.randint(-8, 10), 12, 55))
            cv2.circle(img, (sx, sy), dot_r + 1, (dark_val + 25, dark_val + 22, dark_val + 20), 1)
            cv2.circle(img, (sx, sy), dot_r, (dark_val, dark_val, dark_val), -1)
            gt_her2.append({"pos": [sx, sy], "radius": dot_r})

        # Compute exact rotated ellipse bbox
        mask_tmp = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask_tmp, (cx, cy), (rx, ry), angle, 0, 360, 255, -1)
        ys, xs = np.where(mask_tmp > 0)
        bx, by = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - bx + 1), int(ys.max() - by + 1)

        gt_cells.append({
            "gt_cell_id": len(gt_cells) + 1,
            "center": [cx, cy],
            "bbox": [bx, by, bw, bh],
            "rx": int(rx),
            "ry": int(ry),
            "angle": int(angle),
            "area": int(np.sum(mask_tmp > 0)),
            "her2_signals": gt_her2,
            "cep17_signals": gt_cep17,
            "her2_count": len(gt_her2),
            "cep17_count": len(gt_cep17),
        })

    # Optical point-spread function blur for microscopy realism
    img = cv2.GaussianBlur(img, (3, 3), 0.55)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img)

    # Compute GT slide summary
    total_her2 = sum(c["her2_count"] for c in gt_cells)
    total_cep17 = sum(c["cep17_count"] for c in gt_cells)
    ratio = round(total_her2 / total_cep17, 2) if total_cep17 > 0 else 0.0
    avg_her2 = round(total_her2 / len(gt_cells), 2) if gt_cells else 0.0

    if ratio >= 2.0 and avg_her2 >= 4.0:
        gt_status = "POSITIVE"
    elif ratio < 2.0 and avg_her2 < 4.0:
        gt_status = "NEGATIVE"
    else:
        gt_status = "EQUIVOCAL"

    gt_data = {
        "image_file": os.path.basename(output_path),
        "mode": mode,
        "image_size": [w, h],
        "total_cells": len(gt_cells),
        "total_her2": total_her2,
        "total_cep17": total_cep17,
        "her2_cep17_ratio": ratio,
        "avg_her2_per_cell": avg_her2,
        "status": gt_status,
        "cells": gt_cells,
    }

    gt_path = os.path.splitext(output_path)[0] + "_gt.json"
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(gt_data, f, indent=2)

    print(
        f"Generated {mode:<15} | Cells: {len(gt_cells):2d} | HER2: {total_her2:3d} | CEP17: {total_cep17:2d} "
        f"| Ratio: {ratio:.2f} | Status: {gt_status} -> {output_path}"
    )
    return gt_data


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    generate_dish_image(
        os.path.join(out_dir, "sample_positive_patient_c001.png"),
        num_cells=30,
        mode="positive",
        seed=101,
        stain_variation=0.0,
    )
    generate_dish_image(
        os.path.join(out_dir, "sample_negative_patient_c002.png"),
        num_cells=28,
        mode="negative",
        seed=202,
        stain_variation=0.1,
    )
    generate_dish_image(
        os.path.join(out_dir, "sample_borderline_patient_c003.png"),
        num_cells=25,
        mode="borderline",
        seed=303,
        stain_variation=0.2,
    )
    generate_dish_image(
        os.path.join(out_dir, "sample_varied_stain_c004.png"),
        num_cells=32,
        mode="varied_positive",
        seed=404,
        stain_variation=0.6,
    )
