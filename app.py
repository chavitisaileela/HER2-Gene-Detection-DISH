"""
app.py
Standalone Clinical Web Application for HER2 DISH Image Analysis & Quantitative Benchmarking.
Recreates and extends the clinical UI detailed in Section 3.6 and Figure 4 of:
Micaraseth et al., 'Automated detection of HER2 gene copy number in breast cancer
using deep learning techniques', Intelligence-Based Medicine 13 (2026) 100333.
"""

import os
import sys
import json
import time
from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

# Ensure project root and src are importable
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "src")
for p in (current_dir, src_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from main import run_pipeline, resolve_engine
from evaluate import run_benchmark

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


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        report=None,
        benchmark=None,
        selected_engine=resolve_engine("auto"),
        yolo26_metrics=_load_yolo26_metrics(),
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
        cache_bust=int(time.time()),
    )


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
