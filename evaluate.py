"""
evaluate.py
Comprehensive Benchmark & Quantitative Evaluation Suite.
Evaluates the enhanced HER2/CEP17 pipeline across all ground-truth annotated slides
in `data/`, generating aggregate metrics matching Micaraseth et al. (2026):
- Table 7: Per-WSI and overall error rates (%) for Red (CEP17) and Black (HER2)
- Figure 5: Aggregate 3x3 Object Detection Confusion Matrix
- Figure 8: Aggregate Per-Cell Counting Deviation Histogram & Mean/SD stats
- Segmentation Metrics (Precision, Recall, F1, Mean IoU)
- Signal Detection Metrics (Accuracy, Precision, Recall, F1)
- Clinical Diagnosis Concordance (%)
"""

import os
import sys
import glob
import json
import time
import cv2
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from data_loader import DISHDataLoader
from preprocessing import ImagePreprocessor
from ratio_analyzer import RatioAnalyzer
from metrics import EvaluationMetrics
from visualizer import DISHVisualizer
from main import resolve_engine


def run_benchmark(
    data_dir: str = None,
    output_dir: str = None,
    engine: str = "auto",
    verbose: bool = True,
) -> dict:
    if data_dir is None:
        data_dir = os.path.join(current_dir, "data")
    if output_dir is None:
        output_dir = os.path.join(current_dir, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    active_engine = resolve_engine(engine)
    engine_label = (
        "Ultralytics YOLO26 (yolo26n-seg + yolo26n, NMS-Free E2E)"
        if active_engine == "yolo26"
        else "Adaptive CV Pipeline (OD Watershed + Peak Splitting)"
    )

    log_lines = []

    def log(msg: str = ""):
        log_lines.append(msg)
        if verbose:
            print(msg)

    gt_files = sorted(glob.glob(os.path.join(data_dir, "*_gt.json")))
    if not gt_files:
        raise FileNotFoundError(f"No ground-truth *_gt.json files found in {data_dir}. Run data/generate_sample_dish.py first.")

    preprocessor = ImagePreprocessor()
    if active_engine == "yolo26":
        from yolo26_engine import YOLO26CellSegmenter, YOLO26SignalDetector
        segmenter = YOLO26CellSegmenter(os.path.join(current_dir, "models", "yolo26_cell_seg.pt"))
        detector = YOLO26SignalDetector(os.path.join(current_dir, "models", "yolo26_signal_det.pt"))
    else:
        from cell_segmentation import CellSegmenter
        from signal_detector import SignalDetector
        segmenter = CellSegmenter()
        detector = SignalDetector()

    slide_results = []
    agg_cm = {
        "pred_black_gt_black": 0,
        "pred_black_gt_red": 0,
        "pred_black_gt_fn": 0,
        "pred_red_gt_black": 0,
        "pred_red_gt_red": 0,
        "pred_red_gt_fn": 0,
        "pred_fp_gt_black": 0,
        "pred_fp_gt_red": 0,
        "total_items": 0,
    }
    agg_hist_black = {"-2": 0, "-1": 0, "0": 0, "+1": 0, "+2": 0}
    agg_hist_red = {"-2": 0, "-1": 0, "0": 0, "+1": 0, "+2": 0}

    all_dev_black = []
    all_dev_red = []

    log("=" * 84)
    log("         HER2 DISH PIPELINE BENCHMARK & ACCURACY EVALUATION SUITE          ")
    log(f" Engine: {engine_label}")
    log("=" * 84)

    for idx, gt_path in enumerate(gt_files, 1):
        with open(gt_path, "r", encoding="utf-8") as f:
            gt_data = json.load(f)

        img_path = os.path.join(data_dir, gt_data["image_file"])
        if not os.path.exists(img_path):
            continue

        t0 = time.perf_counter()
        img = DISHDataLoader.load_image(img_path)
        pp = preprocessor.preprocess(img)
        cells = segmenter.segment_nuclei(img, top_k=100, preprocessed=pp)
        cells = detector.quantify_slide(img, cells, preprocessed=pp)
        report = RatioAnalyzer.analyze(cells, patient_id=f"WSI-{idx}")
        elapsed = round(time.perf_counter() - t0, 3)

        ev = EvaluationMetrics.evaluate_against_gt(cells, report, gt_data)
        sm = ev["segmentation"]
        sd = ev["signal_detection"]
        cm = sd["confusion_matrix"]

        for k in agg_cm:
            agg_cm[k] += cm.get(k, 0)

        for b_key in agg_hist_black:
            agg_hist_black[b_key] += ev["counting_deviations"]["her2_black"]["histogram"].get(b_key, 0)
            agg_hist_red[b_key] += ev["counting_deviations"]["cep17_red"]["histogram"].get(b_key, 0)

        # Collect per-cell signed deviations for exact aggregate mean/SD
        # Re-match cells to collect exact signed diffs
        gt_cells = gt_data["cells"]
        from scipy.optimize import linear_sum_assignment
        dist_mat = np.zeros((len(gt_cells), len(cells)), dtype=np.float32)
        for i, gc in enumerate(gt_cells):
            for j, pc in enumerate(cells):
                dist_mat[i, j] = np.hypot(gc["center"][0] - pc["center"][0], gc["center"][1] - pc["center"][1])
        r_ind, c_ind = linear_sum_assignment(dist_mat)
        for r, c in zip(r_ind, c_ind):
            if dist_mat[r, c] <= 30.0:
                all_dev_black.append(cells[c]["her2_count"] - gt_cells[r]["her2_count"])
                all_dev_red.append(cells[c]["cep17_count"] - gt_cells[r]["cep17_count"])

        slide_results.append({
            "wsi_id": idx,
            "file": gt_data["image_file"],
            "mode": gt_data["mode"],
            "time_sec": elapsed,
            "segmentation": sm,
            "signal_detection": sd,
            "clinical_concordance": ev["clinical_concordance"],
        })

        log(
            f"WSI {idx} ({gt_data['mode']:<15}) | "
            f"Cell F1: {sm['f1_pct']:6.2f}% (IoU {sm['mean_iou']:.3f}) | "
            f"Sig Acc: {sd['overall_accuracy_pct']:6.2f}% | "
            f"Red Err: {sd['cep17_red']['count_error_pct']:5.2f}% | "
            f"Black Err: {sd['her2_black']['count_error_pct']:5.2f}% | "
            f"Time: {elapsed:.2f}s"
        )

    # Aggregate statistics
    tp_b = agg_cm["pred_black_gt_black"]
    tp_r = agg_cm["pred_red_gt_red"]
    total_items = max(1, agg_cm["total_items"])
    total_gt_b = sum(s["signal_detection"]["her2_black"]["gt_count"] for s in slide_results)
    total_pred_b = sum(s["signal_detection"]["her2_black"]["pred_count"] for s in slide_results)
    total_gt_r = sum(s["signal_detection"]["cep17_red"]["gt_count"] for s in slide_results)
    total_pred_r = sum(s["signal_detection"]["cep17_red"]["pred_count"] for s in slide_results)

    agg_acc = round((tp_b + tp_r) / total_items * 100.0, 2)
    agg_b_prec = round(tp_b / max(1, total_pred_b) * 100.0, 2)
    agg_b_rec = round(tp_b / max(1, total_gt_b) * 100.0, 2)
    agg_b_f1 = round(2 * agg_b_prec * agg_b_rec / max(1e-5, agg_b_prec + agg_b_rec), 2)
    agg_b_err = round(abs(total_pred_b - total_gt_b) / max(1, total_gt_b) * 100.0, 2)

    agg_r_prec = round(tp_r / max(1, total_pred_r) * 100.0, 2)
    agg_r_rec = round(tp_r / max(1, total_gt_r) * 100.0, 2)
    agg_r_f1 = round(2 * agg_r_prec * agg_r_rec / max(1e-5, agg_r_prec + agg_r_rec), 2)
    agg_r_err = round(abs(total_pred_r - total_gt_r) / max(1, total_gt_r) * 100.0, 2)

    mean_cell_f1 = round(float(np.mean([s["segmentation"]["f1_pct"] for s in slide_results])), 2)
    mean_cell_iou = round(float(np.mean([s["segmentation"]["mean_iou"] for s in slide_results])), 4)
    concordant_slides = sum(1 for s in slide_results if s["clinical_concordance"]["status_concordant"])
    concordance_pct = round(concordant_slides / max(1, len(slide_results)) * 100.0, 2)

    dev_b_arr = np.array(all_dev_black, dtype=np.float32) if all_dev_black else np.array([0.0])
    dev_r_arr = np.array(all_dev_red, dtype=np.float32) if all_dev_red else np.array([0.0])

    agg_dev_black = {
        "mean": round(float(np.mean(dev_b_arr)), 4),
        "std": round(float(np.std(dev_b_arr)), 4),
        "within_1_pct": round(float(np.mean(np.abs(dev_b_arr) <= 1.0) * 100.0), 2),
        "exact_pct": round(float(np.mean(dev_b_arr == 0.0) * 100.0), 2),
        "histogram": agg_hist_black,
    }
    agg_dev_red = {
        "mean": round(float(np.mean(dev_r_arr)), 4),
        "std": round(float(np.std(dev_r_arr)), 4),
        "within_1_pct": round(float(np.mean(np.abs(dev_r_arr) <= 1.0) * 100.0), 2),
        "exact_pct": round(float(np.mean(dev_r_arr == 0.0) * 100.0), 2),
        "histogram": agg_hist_red,
    }

    summary = {
        "engine": active_engine,
        "engine_label": engine_label,
        "num_slides": len(slide_results),
        "total_cells_evaluated": int(sum(s["segmentation"]["gt_cells"] for s in slide_results)),
        "aggregate_metrics": {
            "segmentation_f1_pct": mean_cell_f1,
            "segmentation_mean_iou": mean_cell_iou,
            "overall_signal_accuracy_pct": agg_acc,
            "her2_black_precision_pct": agg_b_prec,
            "her2_black_recall_pct": agg_b_rec,
            "her2_black_f1_pct": agg_b_f1,
            "her2_black_count_error_pct": agg_b_err,
            "cep17_red_precision_pct": agg_r_prec,
            "cep17_red_recall_pct": agg_r_rec,
            "cep17_red_f1_pct": agg_r_f1,
            "cep17_red_count_error_pct": agg_r_err,
            "clinical_status_concordance_pct": concordance_pct,
            "avg_time_per_slide_sec": round(float(np.mean([s["time_sec"] for s in slide_results])), 3),
        },
        "aggregate_confusion_matrix": agg_cm,
        "aggregate_counting_deviations": {
            "her2_black": agg_dev_black,
            "cep17_red": agg_dev_red,
        },
        "per_slide_results": slide_results,
    }

    # Generate benchmark visual charts
    cm_img = DISHVisualizer.create_confusion_matrix_image(agg_cm, title="Aggregate Confusion Matrix (4 Benchmark WSIs)")
    cv2.imwrite(os.path.join(output_dir, "benchmark_confusion_matrix.png"), cm_img)

    dev_img = DISHVisualizer.create_deviation_histogram_image(agg_dev_black, agg_dev_red)
    cv2.imwrite(os.path.join(output_dir, "benchmark_deviation_histogram.png"), dev_img)

    log("-" * 84)
    log("                         AGGREGATE BENCHMARK METRICS                          ")
    log("-" * 84)
    am = summary["aggregate_metrics"]
    log(f" Slides Evaluated           : {summary['num_slides']} ({summary['total_cells_evaluated']} nuclei)")
    log(f" Cell Segmentation          : F1 = {am['segmentation_f1_pct']}% | Mean IoU = {am['segmentation_mean_iou']}")
    log(f" Overall Signal Accuracy    : {am['overall_signal_accuracy_pct']}%")
    log(f" HER2 (Black) Detection     : P = {am['her2_black_precision_pct']}% | R = {am['her2_black_recall_pct']}% | F1 = {am['her2_black_f1_pct']}% | Err = {am['her2_black_count_error_pct']}%")
    log(f" CEP17 (Red) Detection      : P = {am['cep17_red_precision_pct']}% | R = {am['cep17_red_recall_pct']}% | F1 = {am['cep17_red_f1_pct']}% | Err = {am['cep17_red_count_error_pct']}%")
    log(f" Per-Cell Dev (HER2 Black)  : Mean = {agg_dev_black['mean']} | SD = {agg_dev_black['std']} | Within +-1 = {agg_dev_black['within_1_pct']}%")
    log(f" Per-Cell Dev (CEP17 Red)   : Mean = {agg_dev_red['mean']} | SD = {agg_dev_red['std']} | Within +-1 = {agg_dev_red['within_1_pct']}%")
    log(f" Clinical Status Concordance: {am['clinical_status_concordance_pct']}%")
    log(f" Avg Inference Speed        : {am['avg_time_per_slide_sec']} sec / 1500x1500 slide")
    log("=" * 84)

    yolo_metrics_path = os.path.join(current_dir, "models", "yolo26_training_metrics.json")
    if active_engine == "yolo26" and os.path.exists(yolo_metrics_path):
        with open(yolo_metrics_path, "r", encoding="utf-8") as f:
            summary["yolo26_model_metrics"] = json.load(f)

    summary["execution_log"] = "\n".join(log_lines)
    with open(os.path.join(output_dir, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark HER2 DISH Pipeline")
    parser.add_argument("--engine", type=str, default="auto", choices=["auto", "yolo26", "cv"])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_benchmark(engine=args.engine, verbose=not args.quiet)
