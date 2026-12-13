"""
prepare_yolo26_dataset.py
Generates and exports a 70:20:10 (train / val / test) dataset in official Ultralytics YOLO26 format:
1. Stage 1 (`dataset_yolo/cell_seg/`): Full 1500x1500 DISH slides with YOLO instance-segmentation
   polygon labels (`class 0: nucleus`).
2. Stage 2 (`dataset_yolo/signal_det/`): Cropped individual nucleus patches (padded/resized to 160x160
   or native crop) with YOLO object-detection bounding boxes (`class 0: HER2_black`, `class 1: CEP17_red`).

Matches the two-stage pipeline and 70:20:10 data split protocol from Micaraseth et al. (2026), Section 3.5.
"""

import os
import sys
import json
import math
import shutil
import cv2
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
data_dir = os.path.join(project_root, "data")
if data_dir not in sys.path:
    sys.path.insert(0, data_dir)

from generate_sample_dish import generate_dish_image


def _ellipse_to_yolo_polygon(cx: int, cy: int, rx: int, ry: int, angle_deg: float, img_w: int, img_h: int, num_pts: int = 24):
    """Converts a rotated ellipse into a normalized YOLO segmentation polygon."""
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    coords = []
    for k in range(num_pts):
        t = 2.0 * math.pi * k / num_pts
        lx = rx * math.cos(t)
        ly = ry * math.sin(t)
        px = cx + lx * cos_a - ly * sin_a
        py = cy + lx * sin_a + ly * cos_a
        nx = min(1.0, max(0.0, px / float(img_w)))
        ny = min(1.0, max(0.0, py / float(img_h)))
        coords.append(f"{nx:.6f} {ny:.6f}")
    return "0 " + " ".join(coords)


def build_yolo26_datasets(
    out_root: str = None,
    num_train_slides: int = 16,
    num_val_slides: int = 5,
    num_test_slides: int = 3,
):
    if out_root is None:
        out_root = os.path.join(project_root, "dataset_yolo")

    if os.path.exists(out_root):
        shutil.rmtree(out_root)

    seg_root = os.path.join(out_root, "cell_seg")
    det_root = os.path.join(out_root, "signal_det")

    for root in (seg_root, det_root):
        for split in ("train", "val", "test"):
            os.makedirs(os.path.join(root, "images", split), exist_ok=True)
            os.makedirs(os.path.join(root, "labels", split), exist_ok=True)

    splits = (
        [("train", num_train_slides, 1000)]
        + [("val", num_val_slides, 2000)]
        + [("test", num_test_slides, 3000)]
    )
    modes = ["positive", "negative", "borderline", "varied_positive"]

    total_nuclei = 0
    total_her2 = 0
    total_cep17 = 0

    for split_name, count, seed_base in splits:
        for i in range(count):
            mode = modes[i % len(modes)]
            seed = seed_base + i * 17
            stain_var = float((i % 5) * 0.15)
            slide_name = f"dish_{split_name}_{i:03d}"

            seg_img_path = os.path.join(seg_root, "images", split_name, f"{slide_name}.png")
            seg_lbl_path = os.path.join(seg_root, "labels", split_name, f"{slide_name}.txt")

            gt_data = generate_dish_image(
                seg_img_path,
                num_cells=28,
                mode=mode,
                img_size=(1500, 1500),
                seed=seed,
                stain_variation=stain_var,
                allow_touching_nuclei=True,
            )

            # Remove temporary _gt.json created inside images/split/ so YOLO image folder stays clean
            gt_sidecar = os.path.splitext(seg_img_path)[0] + "_gt.json"
            if os.path.exists(gt_sidecar):
                os.remove(gt_sidecar)

            img_w, img_h = gt_data["image_size"]
            img_bgr = cv2.imread(seg_img_path)

            # 1. Write Stage 1 Cell Segmentation polygon labels
            seg_lines = []
            for cell in gt_data["cells"]:
                poly_line = _ellipse_to_yolo_polygon(
                    cell["center"][0],
                    cell["center"][1],
                    cell["rx"],
                    cell["ry"],
                    cell["angle"],
                    img_w,
                    img_h,
                )
                seg_lines.append(poly_line)

                # 2. Export Stage 2 Signal Detection cropped nucleus patch
                bx, by, bw, bh = cell["bbox"]
                pad = 6
                x0 = max(0, bx - pad)
                y0 = max(0, by - pad)
                x1 = min(img_w, bx + bw + pad)
                y1 = min(img_h, by + bh + pad)
                crop = img_bgr[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                if ch < 12 or cw < 12:
                    continue

                crop_name = f"{slide_name}_cell_{cell['gt_cell_id']:03d}"
                det_img_path = os.path.join(det_root, "images", split_name, f"{crop_name}.png")
                det_lbl_path = os.path.join(det_root, "labels", split_name, f"{crop_name}.txt")
                cv2.imwrite(det_img_path, crop)

                det_lines = []
                # Class 0: HER2 (Black)
                for sig in cell["her2_signals"]:
                    sx, sy = sig["pos"]
                    r = max(3, sig["radius"] + 1)
                    lx = (sx - x0) / float(cw)
                    ly = (sy - y0) / float(ch)
                    nw = min(1.0, (2.0 * r) / float(cw))
                    nh = min(1.0, (2.0 * r) / float(ch))
                    if 0.0 < lx < 1.0 and 0.0 < ly < 1.0:
                        det_lines.append(f"0 {lx:.6f} {ly:.6f} {nw:.6f} {nh:.6f}")
                        total_her2 += 1

                # Class 1: CEP17 (Red)
                for sig in cell["cep17_signals"]:
                    sx, sy = sig["pos"]
                    r = max(3, sig["radius"] + 1)
                    lx = (sx - x0) / float(cw)
                    ly = (sy - y0) / float(ch)
                    nw = min(1.0, (2.0 * r) / float(cw))
                    nh = min(1.0, (2.0 * r) / float(ch))
                    if 0.0 < lx < 1.0 and 0.0 < ly < 1.0:
                        det_lines.append(f"1 {lx:.6f} {ly:.6f} {nw:.6f} {nh:.6f}")
                        total_cep17 += 1

                with open(det_lbl_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(det_lines))
                total_nuclei += 1

            with open(seg_lbl_path, "w", encoding="utf-8") as f:
                f.write("\n".join(seg_lines))

    # Write Ultralytics data.yaml files
    seg_yaml = (
        f"path: {seg_root.replace(os.sep, '/')}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: nucleus\n"
    )
    with open(os.path.join(seg_root, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(seg_yaml)

    det_yaml = (
        f"path: {det_root.replace(os.sep, '/')}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 2\n"
        "names:\n"
        "  0: HER2_black\n"
        "  1: CEP17_red\n"
    )
    with open(os.path.join(det_root, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(det_yaml)

    summary = {
        "seg_yaml": os.path.join(seg_root, "data.yaml"),
        "det_yaml": os.path.join(det_root, "data.yaml"),
        "splits": {"train": num_train_slides, "val": num_val_slides, "test": num_test_slides},
        "total_nuclei_patches": total_nuclei,
        "total_her2_boxes": total_her2,
        "total_cep17_boxes": total_cep17,
    }
    print("\n[YOLO26 Dataset Ready]", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_yolo26_datasets()
