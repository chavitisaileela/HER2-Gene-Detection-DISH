"""
main.py
End-to-End Automated HER2 Gene Copy Number Detection & Evaluation System (YOLO26 Edition).
Implements the two-stage deep learning pipeline from Micaraseth et al. (Intelligence-Based Medicine 2026),
upgraded to Ultralytics YOLO26 (End-to-End NMS-Free, DFL-Free, Multi-Scale Proto, STAL):
- Stage 1: YOLO26-seg (`models/yolo26_cell_seg.pt`) for cell nucleus instance segmentation
- Stage 2: YOLO26 (`models/yolo26_signal_det.pt`) for HER2 (black) & CEP17 (red) signal detection
- Includes Adaptive CV fallback/comparison engine (`cv`).
"""

import os
import sys
import gc
import json
import time
import argparse
import importlib.util
import cv2

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from data_loader import DISHDataLoader
from preprocessing import ImagePreprocessor
from ratio_analyzer import RatioAnalyzer
from metrics import EvaluationMetrics
from visualizer import DISHVisualizer


def resolve_engine(requested_engine: str = "auto") -> str:
    seg_w = os.path.join(current_dir, "models", "yolo26_cell_seg.pt")
    det_w = os.path.join(current_dir, "models", "yolo26_signal_det.pt")
    has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    has_weights = has_ultralytics and os.path.exists(seg_w) and os.path.exists(det_w)

    if requested_engine == "yolo26":
        if not has_weights:
            raise FileNotFoundError(
                "YOLO26 weights not found in models/. Run `python training/train_yolo26.py` first."
            )
        return "yolo26"
    if requested_engine == "cv":
        return "cv"
    return "yolo26" if has_weights else "cv"


def run_pipeline(
    image_path: str,
    patient_id: str = "c-001",
    top_cells: int = 100,
    output_dir: str = "outputs",
    engine: str = "auto",
    verbose: bool = True,
) -> dict:
    """
    Executes the full automated DISH analysis & evaluation pipeline and records
    structured metadata + a formatted execution/diagnostic log in the returned report.
    """
    t0 = time.perf_counter()
    active_engine = resolve_engine(engine)
    log_lines = []

    def log(msg: str = ""):
        log_lines.append(msg)
        if verbose:
            print(msg)

    engine_label = (
        "Ultralytics YOLO26 (yolo26n-seg + yolo26n, NMS-Free E2E)"
        if active_engine == "yolo26"
        else "Adaptive CV Pipeline (OD Watershed + Peak Splitting)"
    )

    log("=" * 74)
    log("      HER2 GENE COPY NUMBER AUTOMATED QUANTIFICATION SYSTEM (YOLO26)      ")
    log("     Two-Stage Deep Learning Pipeline & Quantitative Evaluation (v3.0)    ")
    log("=" * 74)
    log(f"[*] Patient ID     : {patient_id}")
    log(f"[*] Input Image    : {image_path}")
    log(f"[*] Active Engine  : {engine_label}")

    # 1. Load Image
    log("\n[Step 1/6] Loading and inspecting image...")
    img = DISHDataLoader.load_image(image_path)
    metadata = DISHDataLoader.inspect_image(img)
    log(f"    - Dimensions    : {metadata['width']} x {metadata['height']} px")
    log(f"    - Channels      : {metadata['channels']}")
    log(f"    - Mean Intensity: {metadata['mean_intensity']}")

    # 2. Preprocessing (only compute heavy LAB/OD maps for CV engine)
    log("\n[Step 2/6] Preprocessing (illumination normalization)...")
    preprocessor = ImagePreprocessor()
    need_cv_maps = (active_engine != "yolo26")
    preprocessed = preprocessor.preprocess(img, compute_enhanced=need_cv_maps, compute_od=need_cv_maps)

    # 3. Stage 1: Cell Segmentation
    if active_engine == "yolo26":
        from yolo26_engine import YOLO26CellSegmenter, YOLO26SignalDetector, _MODEL_CACHE
        log(f"\n[Step 3/6] Stage 1 YOLO26-seg nucleus segmentation (Top-{top_cells} cells)...")
        seg_weights = os.path.join(current_dir, "models", "yolo26_cell_seg.pt")
        segmenter = YOLO26CellSegmenter(weights_path=seg_weights)
    else:
        from cell_segmentation import CellSegmenter
        from signal_detector import SignalDetector
        log(f"\n[Step 3/6] Segmenting nuclei (OD + Watershed) and selecting Top-{top_cells} cells...")
        segmenter = CellSegmenter()

    cells = segmenter.segment_nuclei(img, top_k=top_cells, preprocessed=preprocessed)
    del segmenter
    gc.collect()
    log(f"    - Valid Diagnostically Relevant Nuclei Found: {len(cells)}")

    # 4. Stage 2: Dual-Color Signal Quantification (HER2 & CEP17)
    if active_engine == "yolo26":
        log("\n[Step 4/6] Stage 2 YOLO26 batched HER2 (black) & CEP17 (red) detection...")
        det_weights = os.path.join(current_dir, "models", "yolo26_signal_det.pt")
        detector = YOLO26SignalDetector(weights_path=det_weights)
    else:
        log("\n[Step 4/6] Quantifying intracellular chromogenic signals (peak splitting)...")
        detector = SignalDetector()

    cells = detector.quantify_slide(img, cells, preprocessed=preprocessed)
    del detector
    if active_engine == "yolo26":
        _MODEL_CACHE.clear()
    gc.collect()
    log(f"    - Finished signal detection across {len(cells)} cells.")

    # 5. Clinical Ratio & Evaluation Metrics
    log("\n[Step 5/6] Computing HER2/CEP17 ratio & performance metrics...")
    report = RatioAnalyzer.analyze(cells, patient_id=patient_id)
    report["engine"] = active_engine
    report["engine_label"] = engine_label
    report["processing_time_sec"] = round(time.perf_counter() - t0, 3)
    report["image_metadata"] = metadata
    report["input_image"] = os.path.basename(image_path)
    report["quality_metrics"] = EvaluationMetrics.compute_unannotated_metrics(preprocessed["flatfield"], cells)

    yolo_metrics_path = os.path.join(current_dir, "models", "yolo26_training_metrics.json")
    if active_engine == "yolo26" and os.path.exists(yolo_metrics_path):
        with open(yolo_metrics_path, "r", encoding="utf-8") as f:
            report["yolo26_model_metrics"] = json.load(f)

    gt_data = EvaluationMetrics.load_ground_truth(image_path)
    if gt_data is not None:
        eval_metrics = EvaluationMetrics.evaluate_against_gt(cells, report, gt_data)
        report["evaluation_metrics"] = eval_metrics
    else:
        report["evaluation_metrics"] = {"has_ground_truth": False}

    # 6. Visual Output Generation
    log("\n[Step 6/6] Generating visual diagnostic & metric outputs...")
    os.makedirs(output_dir, exist_ok=True)

    annotated_img = DISHVisualizer.draw_annotated_slide(preprocessed["flatfield"], cells)
    annotated_path = os.path.join(output_dir, f"{patient_id}_annotated_slide.png")
    cv2.imwrite(annotated_path, annotated_img)
    del annotated_img
    log(f"    - Saved Annotated Slide   : {annotated_path}")

    gallery_img = DISHVisualizer.create_cropped_cell_gallery(preprocessed["flatfield"], cells, max_cells=12)
    gallery_path = os.path.join(output_dir, f"{patient_id}_cell_gallery.png")
    cv2.imwrite(gallery_path, gallery_img)
    del gallery_img
    log(f"    - Saved Cropped Gallery   : {gallery_path}")

    figure7_img = DISHVisualizer.create_figure7_stages(preprocessed["flatfield"], cells)
    fig7_path = os.path.join(output_dir, f"{patient_id}_figure7_stages.png")
    cv2.imwrite(fig7_path, figure7_img)
    del figure7_img, preprocessed, img
    gc.collect()
    log(f"    - Saved Figure 7 Stages   : {fig7_path}")

    graphs_path = os.path.join(output_dir, f"{patient_id}_analysis_graphs.png")
    DISHVisualizer.create_slide_analysis_graphs(cells, report, graphs_path)
    log(f"    - Saved Analysis Graphs   : {graphs_path}")

    if report["evaluation_metrics"].get("has_ground_truth"):
        cm = report["evaluation_metrics"]["signal_detection"]["confusion_matrix"]
        cm_img = DISHVisualizer.create_confusion_matrix_image(cm, title=f"Confusion Matrix ({active_engine.upper()}) - {patient_id}")
        cm_path = os.path.join(output_dir, f"{patient_id}_confusion_matrix.png")
        cv2.imwrite(cm_path, cm_img)
        log(f"    - Saved Confusion Matrix  : {cm_path}")

        devs = report["evaluation_metrics"]["counting_deviations"]
        dev_img = DISHVisualizer.create_deviation_histogram_image(devs["her2_black"], devs["cep17_red"])
        dev_path = os.path.join(output_dir, f"{patient_id}_deviation_histogram.png")
        cv2.imwrite(dev_path, dev_img)
        log(f"    - Saved Deviation Chart   : {dev_path}")

    json_path = os.path.join(output_dir, f"{patient_id}_clinical_report.json")
    log(f"    - Saved Clinical JSON     : {json_path}")

    # Summary block
    log("\n" + "=" * 74)
    log("                    CLINICAL DIAGNOSTIC REPORT                        ")
    log("=" * 74)
    log(f" Patient ID            : {report['patient_id']}")
    log(f" Detection Engine      : {report['engine_label']}")
    log(f" Total Analyzed Cells  : {report['total_cells']}")
    log(f" Sum HER2 (Black Dots) : {report['total_her2']}")
    log(f" Sum CEP17 (Red Dots)  : {report['total_cep17']}")
    log(f" HER2 / CEP17 Ratio    : {report['her2_cep17_ratio']}")
    log(f" Avg HER2 Copy / Cell  : {report['avg_her2_per_cell']}")
    log(f" Diagnostic Status     : >>> {report['status']} <<< ({report.get('asco_cap_group', '')})")
    log(f" Cancer Classification : {report.get('cancer_type', '')}")
    log(f" Processing Time       : {report['processing_time_sec']} s")
    qm = report["quality_metrics"]
    log(f" Mean Cell Confidence  : {qm['mean_cell_confidence']} | Mean Signal SNR: {qm['mean_signal_snr']}")

    if report["evaluation_metrics"].get("has_ground_truth"):
        em = report["evaluation_metrics"]
        seg_m = em["segmentation"]
        sig_m = em["signal_detection"]
        log("-" * 74)
        log("                    QUANTITATIVE ACCURACY METRICS                     ")
        log("-" * 74)
        log(f" Cell Segmentation     : Precision={seg_m['precision_pct']}% | Recall={seg_m['recall_pct']}% | F1={seg_m['f1_pct']}% | IoU={seg_m['mean_iou']}")
        log(f" Overall Signal Acc    : {sig_m['overall_accuracy_pct']}% (Precision={sig_m['overall_precision_pct']}%, Recall={sig_m['overall_recall_pct']}%, F1={sig_m['overall_f1_pct']}%)")
        log(f" HER2 (Black) Signals  : P={sig_m['her2_black']['precision_pct']}% | R={sig_m['her2_black']['recall_pct']}% | F1={sig_m['her2_black']['f1_pct']}% | Count Err={sig_m['her2_black']['count_error_pct']}%")
        log(f" CEP17 (Red) Signals   : P={sig_m['cep17_red']['precision_pct']}% | R={sig_m['cep17_red']['recall_pct']}% | F1={sig_m['cep17_red']['f1_pct']}% | Count Err={sig_m['cep17_red']['count_error_pct']}%")
        log(f" Clinical Concordance  : GT={em['clinical_concordance']['gt_status']} (Ratio {em['clinical_concordance']['gt_ratio']}) vs Pred={em['clinical_concordance']['pred_status']} (Ratio {em['clinical_concordance']['pred_ratio']}) -> Match={em['clinical_concordance']['status_concordant']}")

    log("=" * 74)

    report["execution_log"] = "\n".join(log_lines)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HER2 DISH Signal Quantification & Evaluation (YOLO26)")
    default_img = os.path.join(current_dir, "data", "sample_positive_patient_c001.png")
    parser.add_argument("--image", type=str, default=default_img, help="Path to input DISH image")
    parser.add_argument("--patient_id", type=str, default="c-001", help="Patient Identifier")
    parser.add_argument("--top_cells", type=int, default=100, help="Maximum number of top cells to analyze")
    parser.add_argument("--engine", type=str, default="auto", choices=["auto", "yolo26", "cv"], help="Inference engine")
    parser.add_argument("--output_dir", type=str, default=os.path.join(current_dir, "outputs"), help="Output directory")
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout logging")

    args = parser.parse_args()
    run_pipeline(
        image_path=args.image,
        patient_id=args.patient_id,
        top_cells=args.top_cells,
        output_dir=args.output_dir,
        engine=args.engine,
        verbose=not args.quiet,
    )
