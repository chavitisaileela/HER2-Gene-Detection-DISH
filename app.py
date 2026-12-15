"""
app.py
Clinical Web Application for HER2 DISH Image Analysis, Model Comparison & Live Scanner.
- Page 1 (`/`): Slide Analysis, Quantitative Evaluation & Paper (YOLOv11/RF-DETR) vs. YOLO26 Comparison
- Page 2 (`/live-scan`): Real-Time Doctor Breast Tissue Scanner (Live Camera Stream ONLY;
  photo/PDF/file uploads are intentionally disabled on Page 2).
"""

import os
import sys
import json
import time
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, send_from_directory, jsonify
from werkzeug.utils import secure_filename

# Ensure project root and src are importable
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "src")
for p in (current_dir, src_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from main import run_pipeline, resolve_engine
from evaluate import run_benchmark
from preprocessing import ImagePreprocessor
from yolo26_engine import YOLO26CellSegmenter, YOLO26SignalDetector
from cell_segmentation import CellSegmenter
from signal_detector import SignalDetector
from ratio_analyzer import RatioAnalyzer

app = Flask(__name__, template_folder="templates")

DATA_DIR = os.path.join(current_dir, "data")
OUTPUT_DIR = os.path.join(current_dir, "outputs")
MODELS_DIR = os.path.join(current_dir, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _load_yolo26_metrics():
    path = os.path.join(MODELS_DIR, "yolo26_training_metrics.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _load_benchmark_summary():
    path = os.path.join(OUTPUT_DIR, "benchmark_summary.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        report=None,
        benchmark=None,
        selected_engine=resolve_engine("auto"),
        yolo26_metrics=_load_yolo26_metrics(),
        saved_benchmark=_load_benchmark_summary(),
        cache_bust=int(time.time()),
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    patient_id = request.form.get("patient_id", "c-001").strip() or "c-001"
    engine = request.form.get("engine", "auto")
    uploaded_file = request.files.get("slide_file")
    sample_select = request.form.get("sample_select")

    if uploaded_file and uploaded_file.filename:
        filename = secure_filename(uploaded_file.filename)
        save_path = os.path.join(DATA_DIR, f"{patient_id}_{filename}")
        uploaded_file.save(save_path)
        img_path = save_path
    elif sample_select:
        img_path = os.path.join(DATA_DIR, sample_select)
    else:
        img_path = os.path.join(DATA_DIR, "sample_positive_patient_c001.png")

    report = run_pipeline(
        image_path=img_path,
        patient_id=patient_id,
        top_cells=100,
        output_dir=OUTPUT_DIR,
        engine=engine,
        verbose=False,
    )

    return render_template(
        "index.html",
        report=report,
        benchmark=None,
        selected_sample=sample_select or "",
        selected_engine=report.get("engine", "auto"),
        yolo26_metrics=_load_yolo26_metrics(),
        saved_benchmark=_load_benchmark_summary(),
        cache_bust=int(time.time()),
    )


@app.route("/benchmark", methods=["POST"])
def benchmark():
    engine = request.form.get("engine", "auto")
    summary = run_benchmark(data_dir=DATA_DIR, output_dir=OUTPUT_DIR, engine=engine, verbose=False)
    return render_template(
        "index.html",
        report=None,
        benchmark=summary,
        selected_sample="",
        selected_engine=summary.get("engine", "auto"),
        yolo26_metrics=_load_yolo26_metrics(),
        saved_benchmark=summary,
        cache_bust=int(time.time()),
    )


@app.route("/search", methods=["GET"])
def search_patient():
    query_id = secure_filename(request.args.get("search_id", "").strip())
    report = None
    search_error = None
    if query_id:
        json_path = os.path.join(OUTPUT_DIR, f"{query_id}_clinical_report.json")
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                report = json.load(f)
        else:
            search_error = f"No saved scan found for Patient ID '{query_id}'."
    return render_template(
        "index.html",
        report=report,
        benchmark=None,
        search_error=search_error,
        selected_engine=(report.get("engine") if report else resolve_engine("auto")),
        yolo26_metrics=_load_yolo26_metrics(),
        saved_benchmark=_load_benchmark_summary(),
        cache_bust=int(time.time()),
    )


# =========================================================================
# PAGE 2: REAL-TIME DOCTOR BREAST TISSUE SCANNER (LIVE CAMERA STREAM ONLY)
# =========================================================================
@app.route("/live-scan", methods=["GET"])
def live_scan():
    return render_template(
        "live_scan.html",
        active_engine=resolve_engine("auto"),
        yolo26_metrics=_load_yolo26_metrics(),
    )


@app.route("/api/live_scan_frame", methods=["POST"])
def api_live_scan_frame():
    """
    Processes a single live camera frame captured directly from the doctor's
    microscope / webcam stream. Rejects non-camera payloads.
    """
    payload = request.get_json(silent=True) or {}
    if payload.get("source_type") != "live_camera":
        return jsonify({"error": "Only live camera stream frames are accepted on Page 2."}), 400

    frame_data = payload.get("frame", "")
    if not frame_data or "," not in frame_data:
        return jsonify({"error": "Invalid live camera frame payload."}), 400

    t0 = time.perf_counter()
    try:
        encoded = frame_data.split(",", 1)[1]
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return jsonify({"error": "Unable to decode live camera frame."}), 400
    except Exception as exc:
        return jsonify({"error": f"Frame decode failed: {exc}"}), 400

    h, w = frame_bgr.shape[:2]
    area_scale = max(0.18, float(h * w) / float(1500 * 1500))
    scaled_min_area = max(140, int(500 * area_scale))

    active_engine = resolve_engine(payload.get("engine", "auto"))
    preprocessor = ImagePreprocessor(enable_flatfield=True, enable_clahe=False)
    pp = preprocessor.preprocess(frame_bgr)

    if active_engine == "yolo26":
        segmenter = YOLO26CellSegmenter(
            os.path.join(MODELS_DIR, "yolo26_cell_seg.pt"),
            conf_thresh=0.38,
            min_area=scaled_min_area,
        )
        detector = YOLO26SignalDetector(
            os.path.join(MODELS_DIR, "yolo26_signal_det.pt"),
            conf_thresh=0.25,
        )
    else:
        segmenter = CellSegmenter(min_area=scaled_min_area)
        detector = SignalDetector()

    cells = segmenter.segment_nuclei(frame_bgr, top_k=100, preprocessed=pp)
    cells = detector.quantify_slide(frame_bgr, cells, preprocessed=pp)
    report = RatioAnalyzer.analyze(cells, patient_id="LIVE-SCAN")

    detections = []
    for c in cells:
        bx, by, bw, bh = c["bbox"]
        detections.append({
            "cell_id": c["cell_id"],
            "bbox": [int(bx), int(by), int(bw), int(bh)],
            "confidence": float(c["confidence"]),
            "her2_count": int(c.get("her2_count", 0)),
            "cep17_count": int(c.get("cep17_count", 0)),
            "her2_signals": [
                {"pos": [int(s["global_pos"][0]), int(s["global_pos"][1])], "radius": int(s["radius"])}
                for s in c.get("her2_signals", [])
            ],
            "cep17_signals": [
                {"pos": [int(s["global_pos"][0]), int(s["global_pos"][1])], "radius": int(s["radius"])}
                for s in c.get("cep17_signals", [])
            ],
        })

    inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return jsonify({
        "engine": active_engine,
        "frame_width": w,
        "frame_height": h,
        "inference_ms": inference_ms,
        "total_cells": report["total_cells"],
        "total_her2": report["total_her2"],
        "total_cep17": report["total_cep17"],
        "her2_cep17_ratio": report["her2_cep17_ratio"],
        "avg_her2_per_cell": report["avg_her2_per_cell"],
        "status": report["status"],
        "asco_cap_group": report["asco_cap_group"],
        "cancer_type": report["cancer_type"],
        "clinical_interpretation": report["clinical_interpretation"],
        "detections": detections,
    })


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)


@app.route("/data/<path:filename>")
def serve_data(filename):
    return send_from_directory(DATA_DIR, filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"[*] Starting Clinical Web Server at http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
