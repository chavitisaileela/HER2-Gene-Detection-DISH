"""
train_yolo26.py
Trains the two-stage Ultralytics YOLO26 pipeline for HER2 DISH analysis:
1. Stage 1: YOLO26 Instance Segmentation (`yolo26n-seg.pt`) for cell nucleus localization
2. Stage 2: YOLO26 Object Detection (`yolo26n.pt`) for intracellular HER2 (black) & CEP17 (red) signals

Leverages YOLO26 innovations:
- DFL-free unconstrained regression & Native End-to-End NMS-Free inference
- Multi-Scale Proto Module for nuclear boundary masks
- MuSGD optimizer, ProgLoss, and Small-Target-Aware Label Assignment (STAL)
- Augmentation hyperparameters aligned with Tables 4 & 5 of Micaraseth et al. (2026)
"""

import os
import sys
import json
import shutil
import time
import torch
from ultralytics import YOLO

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)


def train_pipeline(
    seg_epochs: int = 25,
    det_epochs: int = 30,
    seg_imgsz: int = 640,
    det_imgsz: int = 160,
    seg_model_base: str = "yolo26n-seg.pt",
    det_model_base: str = "yolo26n.pt",
):
    device = "0" if torch.cuda.is_available() else "cpu"
    dataset_root = os.path.join(project_root, "dataset_yolo")
    seg_yaml = os.path.join(dataset_root, "cell_seg", "data.yaml")
    det_yaml = os.path.join(dataset_root, "signal_det", "data.yaml")

    if not os.path.exists(seg_yaml) or not os.path.exists(det_yaml):
        raise FileNotFoundError("YOLO26 dataset not found. Run training/prepare_yolo26_dataset.py first.")

    models_dir = os.path.join(project_root, "models")
    runs_dir = os.path.join(project_root, "runs", "yolo26")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(runs_dir, exist_ok=True)

    print("=" * 76)
    print("       TRAINING STAGE 1: YOLO26 CELL NUCLEUS SEGMENTATION MODEL        ")
    print("=" * 76)
    t0 = time.perf_counter()
    seg_model = YOLO(seg_model_base)
    seg_train_res = seg_model.train(
        data=seg_yaml,
        epochs=seg_epochs,
        imgsz=seg_imgsz,
        batch=4,
        device=device,
        workers=0,
        project=runs_dir,
        name="cell_seg",
        exist_ok=True,
        # Augmentations matching Micaraseth et al. Table 4
        fliplr=0.5,
        flipud=0.5,
        degrees=15.0,
        shear=10.0,
        translate=0.1,
        scale=0.2,
        hsv_h=0.04,
        hsv_s=0.2,
        hsv_v=0.2,
        erasing=0.2,
        mosaic=0.5,
        patience=15,
        verbose=True,
    )
    seg_train_time = round(time.perf_counter() - t0, 2)

    seg_best_src = os.path.join(runs_dir, "cell_seg", "weights", "best.pt")
    seg_best_dst = os.path.join(models_dir, "yolo26_cell_seg.pt")
    shutil.copy2(seg_best_src, seg_best_dst)
    print(f"[*] Saved Stage 1 YOLO26-seg weights -> {seg_best_dst}")

    # Validate Stage 1 on test split
    seg_eval_model = YOLO(seg_best_dst)
    seg_test_metrics = seg_eval_model.val(data=seg_yaml, split="test", imgsz=seg_imgsz, device=device, workers=0, verbose=False)

    print("\n" + "=" * 76)
    print("       TRAINING STAGE 2: YOLO26 HER2 & CEP17 SIGNAL DETECTION MODEL    ")
    print("=" * 76)
    t1 = time.perf_counter()
    det_model = YOLO(det_model_base)
    det_train_res = det_model.train(
        data=det_yaml,
        epochs=det_epochs,
        imgsz=det_imgsz,
        batch=32,
        device=device,
        workers=0,
        project=runs_dir,
        name="signal_det",
        exist_ok=True,
        # Augmentations matching Micaraseth et al. Table 5
        fliplr=0.5,
        flipud=0.5,
        degrees=15.0,
        shear=10.0,
        translate=0.1,
        scale=0.15,
        hsv_h=0.04,
        hsv_s=0.2,
        hsv_v=0.2,
        erasing=0.1,
        mosaic=0.0,
        patience=15,
        verbose=True,
    )
    det_train_time = round(time.perf_counter() - t1, 2)

    det_best_src = os.path.join(runs_dir, "signal_det", "weights", "best.pt")
    det_best_dst = os.path.join(models_dir, "yolo26_signal_det.pt")
    shutil.copy2(det_best_src, det_best_dst)
    print(f"[*] Saved Stage 2 YOLO26-det weights -> {det_best_dst}")

    # Validate Stage 2 on test split
    det_eval_model = YOLO(det_best_dst)
    det_test_metrics = det_eval_model.val(data=det_yaml, split="test", imgsz=det_imgsz, device=device, workers=0, verbose=False)

    # Collect genuine test metrics
    seg_box_res = seg_test_metrics.results_dict
    det_box_res = det_test_metrics.results_dict

    training_summary = {
        "architecture": "Ultralytics YOLO26 (End-to-End NMS-Free, DFL-Free, STAL, ProgLoss)",
        "device": device,
        "stage1_cell_segmentation": {
            "base_model": seg_model_base,
            "weights_path": "models/yolo26_cell_seg.pt",
            "epochs": seg_epochs,
            "imgsz": seg_imgsz,
            "train_time_sec": seg_train_time,
            "test_box_precision": round(float(seg_box_res.get("metrics/precision(B)", 0.0)), 4),
            "test_box_recall": round(float(seg_box_res.get("metrics/recall(B)", 0.0)), 4),
            "test_box_map50": round(float(seg_box_res.get("metrics/mAP50(B)", 0.0)), 4),
            "test_mask_map50": round(float(seg_box_res.get("metrics/mAP50(M)", 0.0)), 4),
            "test_mask_map50_95": round(float(seg_box_res.get("metrics/mAP50-95(M)", 0.0)), 4),
        },
        "stage2_signal_detection": {
            "base_model": det_model_base,
            "weights_path": "models/yolo26_signal_det.pt",
            "epochs": det_epochs,
            "imgsz": det_imgsz,
            "train_time_sec": det_train_time,
            "test_precision": round(float(det_box_res.get("metrics/precision(B)", 0.0)), 4),
            "test_recall": round(float(det_box_res.get("metrics/recall(B)", 0.0)), 4),
            "test_map50": round(float(det_box_res.get("metrics/mAP50(B)", 0.0)), 4),
            "test_map50_95": round(float(det_box_res.get("metrics/mAP50-95(B)", 0.0)), 4),
        },
    }

    metrics_path = os.path.join(models_dir, "yolo26_training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=4)

    print("\n" + "=" * 76)
    print("               YOLO26 TRAINING & TEST EVALUATION SUMMARY               ")
    print("=" * 76)
    print(json.dumps(training_summary, indent=2))
    return training_summary


if __name__ == "__main__":
    train_pipeline()
