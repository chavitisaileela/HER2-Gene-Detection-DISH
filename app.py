"""
app.py
Clinical Web Application for HER2 DISH Image Analysis & Live Microscope Scanner.
- Optimized for low-memory cloud deployment (e.g. Render 512 MB free tier):
  heavy deep-learning & Matplotlib graph generation run in isolated subprocesses
  so peak RAM stays bounded and 100% of PyTorch memory is released after each run.
- Page 1 (`/`): Slide Analysis, Real Post-Analysis Matplotlib Graphs & Model Comparison
- Page 2 (`/live-scan`): Real-Time Doctor Breast Tissue Scanner
  Supports both Browser WebRTC Camera and Direct USB/System Microscope Camera (OpenCV).
  Photo, file, and PDF uploads are strictly disabled on Page 2.
"""

import os
import sys
import gc
import json
import time
import base64
import threading
import subprocess
import importlib.util
import cv2
import numpy as np
from flask import Flask, render_template, request, send_from_directory, jsonify
from werkzeug.utils import secure_filename

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

# Ensure project root and src are importable
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "src")
for p in (current_dir, src_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

app = Flask(__name__, template_folder="templates")

DATA_DIR = os.path.join(current_dir, "data")
OUTPUT_DIR = os.path.join(current_dir, "outputs")
MODELS_DIR = os.path.join(current_dir, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

_CAMERA_LOCK = threading.Lock()
_CAMERA_CAP = None
_CAMERA_INDEX = None


def _resolve_engine_fast(requested_engine: str = "auto") -> str:
    seg_w = os.path.join(MODELS_DIR, "yolo26_cell_seg.pt")
    det_w = os.path.join(MODELS_DIR, "yolo26_signal_det.pt")
    has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    has_weights = has_ultralytics and os.path.exists(seg_w) and os.path.exists(det_w)
    if requested_engine == "cv":
        return "cv"
    if requested_engine == "yolo26":
        return "yolo26" if has_weights else "cv"
    return "yolo26" if has_weights else "cv"


def _subprocess_env() -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MALLOC_ARENA_MAX"] = "2"
    return env


def _get_or_open_camera(cam_index: int = 0):
    global _CAMERA_CAP, _CAMERA_INDEX
    if _CAMERA_CAP is not None and _CAMERA_CAP.isOpened() and _CAMERA_INDEX == cam_index:
        return _CAMERA_CAP
    if _CAMERA_CAP is not None:
        try:
            _CAMERA_CAP.release()
        except Exception:
            pass
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        _CAMERA_CAP = cap
        _CAMERA_INDEX = cam_index
        return _CAMERA_CAP
    _CAMERA_CAP = None
    _CAMERA_INDEX = None
    return None


def _release_camera():
    global _CAMERA_CAP, _CAMERA_INDEX
    with _CAMERA_LOCK:
        if _CAMERA_CAP is not None:
            try:
                _CAMERA_CAP.release()
            except Exception:
                pass
        _CAMERA_CAP = None
        _CAMERA_INDEX = None


def _analyze_live_frame_bgr(frame_bgr: np.ndarray, requested_engine: str = "auto") -> dict:
    from preprocessing import ImagePreprocessor
    from ratio_analyzer import RatioAnalyzer

    t0 = time.perf_counter()
    h, w = frame_bgr.shape[:2]
    area_scale = max(0.18, float(h * w) / float(1500 * 1500))
    scaled_min_area = max(140, int(500 * area_scale))

    active_engine = _resolve_engine_fast(requested_engine)
    preprocessor = ImagePreprocessor(enable_flatfield=True, enable_clahe=False)
    pp = preprocessor.preprocess(frame_bgr, compute_enhanced=(active_engine != "yolo26"), compute_od=(active_engine != "yolo26"))

    if active_engine == "yolo26":
        from yolo26_engine import YOLO26CellSegmenter, YOLO26SignalDetector
        segmenter = YOLO26CellSegmenter(
            os.path.join(MODELS_DIR, "yolo26_cell_seg.pt"),
            conf_thresh=0.38,
            min_area=scaled_min_area,
        )
        cells = segmenter.segment_nuclei(frame_bgr, top_k=100, preprocessed=pp)
        del segmenter
        detector = YOLO26SignalDetector(
            os.path.join(MODELS_DIR, "yolo26_signal_det.pt"),
            conf_thresh=0.25,
        )
        cells = detector.quantify_slide(frame_bgr, cells, preprocessed=pp)
        del detector
    else:
        from cell_segmentation import CellSegmenter
        from signal_detector import SignalDetector
        segmenter = CellSegmenter(min_area=scaled_min_area)
        cells = segmenter.segment_nuclei(frame_bgr, top_k=100, preprocessed=pp)
        detector = SignalDetector()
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

    gc.collect()
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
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
    }


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "engine": _resolve_engine_fast("auto")})


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        report=None,
        benchmark=None,
        selected_engine=_resolve_engine_fast("auto"),
        cache_bust=int(time.time()),
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    patient_id = secure_filename(request.form.get("patient_id", "c-001").strip()) or "c-001"
    requested_engine = _resolve_engine_fast(request.form.get("engine", "auto"))
    uploaded_file = request.files.get("slide_file")
    sample_select = request.form.get("sample_select")

    if uploaded_file and uploaded_file.filename:
        filename = secure_filename(uploaded_file.filename)
        save_path = os.path.join(DATA_DIR, f"{patient_id}_{filename}")
        uploaded_file.save(save_path)
        img_path = save_path
    elif sample_select:
        img_path = os.path.join(DATA_DIR, secure_filename(sample_select))
    else:
        img_path = os.path.join(DATA_DIR, "sample_positive_patient_c001.png")

    main_script = os.path.join(current_dir, "main.py")
    json_path = os.path.join(OUTPUT_DIR, f"{patient_id}_clinical_report.json")
    analysis_error = None
    fallback_note = None

    cmd = [
        sys.executable,
        main_script,
        "--image", img_path,
        "--patient_id", patient_id,
        "--top_cells", "100",
        "--engine", requested_engine,
        "--output_dir", OUTPUT_DIR,
        "--quiet",
    ]
    proc = subprocess.run(cmd, cwd=current_dir, env=_subprocess_env(), capture_output=True, text=True, timeout=160)

    # Automatic low-memory fallback if YOLO26 subprocess was terminated by cloud RAM limit (SIGKILL / OOM)
    if proc.returncode != 0 and requested_engine == "yolo26":
        fallback_note = (
            f"YOLO26 subprocess exited (code {proc.returncode}) on host resource limit; "
            "automatically completed analysis using the low-memory Adaptive CV Engine."
        )
        cmd_cv = [
            sys.executable,
            main_script,
            "--image", img_path,
            "--patient_id", patient_id,
            "--top_cells", "100",
            "--engine", "cv",
            "--output_dir", OUTPUT_DIR,
            "--quiet",
        ]
        proc = subprocess.run(cmd_cv, cwd=current_dir, env=_subprocess_env(), capture_output=True, text=True, timeout=160)

    report = None
    if proc.returncode == 0 and os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        if fallback_note:
            report["execution_log"] = f"[Notice] {fallback_note}\n\n" + report.get("execution_log", "")
    else:
        err_detail = (proc.stderr or proc.stdout or f"Process exited with code {proc.returncode}").strip()
        analysis_error = f"Analysis failed: {err_detail[-400:]}"

    return render_template(
        "index.html",
        report=report,
        benchmark=None,
        analysis_error=analysis_error,
        selected_sample=sample_select or "",
        selected_engine=(report.get("engine") if report else requested_engine),
        cache_bust=int(time.time()),
    )


@app.route("/benchmark", methods=["POST"])
def benchmark():
    requested_engine = _resolve_engine_fast(request.form.get("engine", "auto"))
    eval_script = os.path.join(current_dir, "evaluate.py")
    summary_path = os.path.join(OUTPUT_DIR, "benchmark_summary.json")
    analysis_error = None

    cmd = [sys.executable, eval_script, "--engine", requested_engine, "--quiet"]
    proc = subprocess.run(cmd, cwd=current_dir, env=_subprocess_env(), capture_output=True, text=True, timeout=175)

    if proc.returncode != 0 and requested_engine == "yolo26":
        cmd_cv = [sys.executable, eval_script, "--engine", "cv", "--quiet"]
        proc = subprocess.run(cmd_cv, cwd=current_dir, env=_subprocess_env(), capture_output=True, text=True, timeout=175)

    summary = None
    if proc.returncode == 0 and os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        err_detail = (proc.stderr or proc.stdout or f"Process exited with code {proc.returncode}").strip()
        analysis_error = f"Benchmark failed: {err_detail[-400:]}"

    return render_template(
        "index.html",
        report=None,
        benchmark=summary,
        analysis_error=analysis_error,
        selected_sample="",
        selected_engine=(summary.get("engine") if summary else requested_engine),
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
        selected_engine=(report.get("engine") if report else _resolve_engine_fast("auto")),
        cache_bust=int(time.time()),
    )


# =========================================================================
# PAGE 2: REAL-TIME DOCTOR BREAST TISSUE SCANNER (LIVE CAMERA STREAM ONLY)
# =========================================================================
@app.route("/live-scan", methods=["GET"])
def live_scan():
    return render_template(
        "live_scan.html",
        active_engine=_resolve_engine_fast("auto"),
    )


@app.route("/api/live_scan_frame", methods=["POST"])
def api_live_scan_frame():
    """
    Processes a live camera frame captured from the browser WebRTC camera stream.
    Rejects non-camera payloads.
    """
    payload = request.get_json(silent=True) or {}
    if payload.get("source_type") != "live_camera":
        return jsonify({"error": "Only live camera stream frames are accepted on Page 2."}), 400

    frame_data = payload.get("frame", "")
    if not frame_data or "," not in frame_data:
        return jsonify({"error": "Invalid live camera frame payload."}), 400

    try:
        encoded = frame_data.split(",", 1)[1]
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return jsonify({"error": "Unable to decode live camera frame."}), 400
    except Exception as exc:
        return jsonify({"error": f"Frame decode failed: {exc}"}), 400

    result = _analyze_live_frame_bgr(frame_bgr, payload.get("engine", "auto"))
    return jsonify(result)


@app.route("/api/server_camera_frame", methods=["POST"])
def api_server_camera_frame():
    """
    Direct USB/System Microscope Camera capture via OpenCV (no browser WebRTC required).
    """
    payload = request.get_json(silent=True) or {}
    if payload.get("source_type") != "live_camera":
        return jsonify({"error": "Only live camera requests are allowed on Page 2."}), 400

    cam_index = int(payload.get("camera_index", 0))
    engine = payload.get("engine", "auto")

    with _CAMERA_LOCK:
        cap = _get_or_open_camera(cam_index)
        if cap is None:
            return jsonify({"error": f"No hardware USB/system camera detected at index {cam_index}."}), 404
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            return jsonify({"error": "Failed to read frame from USB/system camera."}), 500

    result = _analyze_live_frame_bgr(frame_bgr, engine)
    ok_jpg, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if ok_jpg:
        result["frame_image"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return jsonify(result)


@app.route("/api/server_camera_stop", methods=["POST"])
def api_server_camera_stop():
    _release_camera()
    return jsonify({"stopped": True})


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)


@app.route("/data/<path:filename>")
def serve_data(filename):
    return send_from_directory(DATA_DIR, filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"[*] Starting Clinical Web Server at http://127.0.0.1:{port} (also http://localhost:{port})")
    app.run(host=host, port=port, debug=False)
