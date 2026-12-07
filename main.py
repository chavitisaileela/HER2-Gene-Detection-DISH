"""
main.py
End-to-End Automated HER2 Gene Copy Number Detection & Evaluation System.
Implements the enhanced multi-stage pipeline based on:
Micaraseth et al., 'Automated detection of HER2 gene copy number in breast cancer
using deep learning techniques', Intelligence-Based Medicine 13 (2026) 100333.
"""

import os
import sys
import json
import time
import argparse
import cv2

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from data_loader import DISHDataLoader
from preprocessing import ImagePreprocessor
from cell_segmentation import CellSegmenter
from signal_detector import SignalDetector
from ratio_analyzer import RatioAnalyzer
from metrics import EvaluationMetrics
from visualizer import DISHVisualizer


def run_pipeline(
    image_path: str,
    patient_id: str = "c-001",
    top_cells: int = 100,
    output_dir: str = "outputs",
) -> dict:
    """
    Executes the full automated DISH analysis & evaluation pipeline:
    1. Loads and inspects DISH brightfield image.
    2. Applies flat-field illumination correction & LAB-CLAHE enhancement.
    3. Segments nuclei via Optical Density + Watershed and selects Top-K cells.
    4. Quantifies black HER2 and red CEP17 chromogenic signals with peak splitting.
    5. Computes HER2/CEP17 ratio, clinical status, and quantitative metrics.
    6. Generates Figure 4, Figure 5, Figure 7, and Figure 8 visual outputs.
    """
    t0 = time.perf_counter()

    print("=" * 72)
    print("      HER2 GENE COPY NUMBER AUTOMATED QUANTIFICATION SYSTEM         ")
    print("     Enhanced Pipeline + Quantitative Evaluation Metrics (v2.0)     ")
    print("=" * 72)
    print(f"[*] Patient ID     : {patient_id}")
    print(f"[*] Input Image    : {image_path}")

    # 1. Load Image
    print("\n[Step 1/6] Loading and inspecting image...")
    img = DISHDataLoader.load_image(image_path)
    metadata = DISHDataLoader.inspect_image(img)
    print(f"    - Dimensions    : {metadata['width']} x {metadata['height']} px")
    print(f"    - Channels      : {metadata['channels']}")
    print(f"    - Mean Intensity: {metadata['mean_intensity']}")

    # 2. Preprocessing (Flat-Field + LAB-CLAHE + Optical Density)
    print("\n[Step 2/6] Preprocessing (illumination normalization + LAB-CLAHE)...")
    preprocessor = ImagePreprocessor()
    preprocessed = preprocessor.preprocess(img)

    # 3. Cell Segmentation (Optical Density + Distance Watershed)
    print(f"\n[Step 3/6] Segmenting nuclei (Watershed) and selecting Top-{top_cells} cells...")
    segmenter = CellSegmenter()
    cells = segmenter.segment_nuclei(img, top_k=top_cells, preprocessed=preprocessed)
    print(f"    - Valid Diagnostically Relevant Nuclei Found: {len(cells)}")

    # 4. Dual-Color Signal Quantification (HER2 & CEP17)
    print("\n[Step 4/6] Quantifying intracellular chromogenic signals (peak splitting)...")
    detector = SignalDetector()
    cells = detector.quantify_slide(img, cells, preprocessed=preprocessed)
    print(f"    - Finished signal detection across {len(cells)} cells.")

    # 5. Clinical Ratio & Evaluation Metrics
    print("\n[Step 5/6] Computing HER2/CEP17 ratio & performance metrics...")
    report = RatioAnalyzer.analyze(cells, patient_id=patient_id)
    report["processing_time_sec"] = round(time.perf_counter() - t0, 3)
    report["quality_metrics"] = EvaluationMetrics.compute_unannotated_metrics(preprocessed["flatfield"], cells)

    gt_data = EvaluationMetrics.load_ground_truth(image_path)
    if gt_data is not None:
        eval_metrics = EvaluationMetrics.evaluate_against_gt(cells, report, gt_data)
        report["evaluation_metrics"] = eval_metrics
    else:
        report["evaluation_metrics"] = {"has_ground_truth": False}

    # 6. Visual Output Generation
    print("\n[Step 6/6] Generating visual diagnostic & metric outputs...")
    os.makedirs(output_dir, exist_ok=True)

    annotated_img = DISHVisualizer.draw_annotated_slide(preprocessed["flatfield"], cells)
    annotated_path = os.path.join(output_dir, f"{patient_id}_annotated_slide.png")
    cv2.imwrite(annotated_path, annotated_img)
    print(f"    - Saved Annotated Slide   : {annotated_path}")

    gallery_img = DISHVisualizer.create_cropped_cell_gallery(preprocessed["flatfield"], cells, max_cells=12)
    gallery_path = os.path.join(output_dir, f"{patient_id}_cell_gallery.png")
    cv2.imwrite(gallery_path, gallery_img)
    print(f"    - Saved Cropped Gallery   : {gallery_path}")

    figure7_img = DISHVisualizer.create_figure7_stages(preprocessed["flatfield"], cells)
    fig7_path = os.path.join(output_dir, f"{patient_id}_figure7_stages.png")
    cv2.imwrite(fig7_path, figure7_img)
    print(f"    - Saved Figure 7 Stages   : {fig7_path}")

    if report["evaluation_metrics"].get("has_ground_truth"):
        cm = report["evaluation_metrics"]["signal_detection"]["confusion_matrix"]
        cm_img = DISHVisualizer.create_confusion_matrix_image(cm, title=f"Confusion Matrix - {patient_id}")
        cm_path = os.path.join(output_dir, f"{patient_id}_confusion_matrix.png")
        cv2.imwrite(cm_path, cm_img)
        print(f"    - Saved Confusion Matrix  : {cm_path}")

        devs = report["evaluation_metrics"]["counting_deviations"]
        dev_img = DISHVisualizer.create_deviation_histogram_image(devs["her2_black"], devs["cep17_red"])
        dev_path = os.path.join(output_dir, f"{patient_id}_deviation_histogram.png")
        cv2.imwrite(dev_path, dev_img)
        print(f"    - Saved Deviation Chart   : {dev_path}")

    json_path = os.path.join(output_dir, f"{patient_id}_clinical_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    print(f"    - Saved Clinical JSON     : {json_path}")

    # Terminal summary display
    print("\n" + "=" * 72)
    print("                    CLINICAL DIAGNOSTIC REPORT                      ")
    print("=" * 72)
    print(f" Patient ID            : {report['patient_id']}")
    print(f" Total Analyzed Cells  : {report['total_cells']}")
    print(f" Sum HER2 (Black Dots) : {report['total_her2']}")
    print(f" Sum CEP17 (Red Dots)  : {report['total_cep17']}")
    print(f" HER2 / CEP17 Ratio    : {report['her2_cep17_ratio']}")
    print(f" Avg HER2 Copy / Cell  : {report['avg_her2_per_cell']}")
    print(f" Diagnostic Status     : >>> {report['status']} <<<")
    print(f" Processing Time       : {report['processing_time_sec']} s")
    qm = report["quality_metrics"]
    print(f" Mean Cell Confidence  : {qm['mean_cell_confidence']} | Mean Signal SNR: {qm['mean_signal_snr']}")

    if report["evaluation_metrics"].get("has_ground_truth"):
        em = report["evaluation_metrics"]
        seg_m = em["segmentation"]
        sig_m = em["signal_detection"]
        print("-" * 72)
        print("                    QUANTITATIVE ACCURACY METRICS                   ")
        print("-" * 72)
        print(f" Cell Segmentation     : Precision={seg_m['precision_pct']}% | Recall={seg_m['recall_pct']}% | F1={seg_m['f1_pct']}% | IoU={seg_m['mean_iou']}")
        print(f" Overall Signal Acc    : {sig_m['overall_accuracy_pct']}% (Precision={sig_m['overall_precision_pct']}%, Recall={sig_m['overall_recall_pct']}%, F1={sig_m['overall_f1_pct']}%)")
        print(f" HER2 (Black) Signals  : P={sig_m['her2_black']['precision_pct']}% | R={sig_m['her2_black']['recall_pct']}% | F1={sig_m['her2_black']['f1_pct']}% | Count Err={sig_m['her2_black']['count_error_pct']}%")
        print(f" CEP17 (Red) Signals   : P={sig_m['cep17_red']['precision_pct']}% | R={sig_m['cep17_red']['recall_pct']}% | F1={sig_m['cep17_red']['f1_pct']}% | Count Err={sig_m['cep17_red']['count_error_pct']}%")
        print(f" Clinical Concordance  : GT={em['clinical_concordance']['gt_status']} (Ratio {em['clinical_concordance']['gt_ratio']}) vs Pred={em['clinical_concordance']['pred_status']} (Ratio {em['clinical_concordance']['pred_ratio']}) -> Match={em['clinical_concordance']['status_concordant']}")

    print("=" * 72)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HER2 DISH Signal Quantification & Evaluation")
    default_img = os.path.join(current_dir, "data", "sample_positive_patient_c001.png")
    parser.add_argument("--image", type=str, default=default_img, help="Path to input DISH image")
    parser.add_argument("--patient_id", type=str, default="c-001", help="Patient Identifier")
    parser.add_argument("--top_cells", type=int, default=100, help="Maximum number of top cells to analyze")
    parser.add_argument("--output_dir", type=str, default=os.path.join(current_dir, "outputs"), help="Output directory")

    args = parser.parse_args()
    run_pipeline(
        image_path=args.image,
        patient_id=args.patient_id,
        top_cells=args.top_cells,
        output_dir=args.output_dir,
    )
