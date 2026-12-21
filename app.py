"""
app.py
Clinical Web Application for HER2 DISH Image Analysis & Live Microscope Scanner.
- Optimized for both local workstations (full Ultralytics YOLO26 + OpenCV USB/WebRTC)
  and 512 MB cloud deployments (Render Free Tier: lightweight Gunicorn worker,
  isolated subprocess execution, automatic low-memory CV fallback under 512 MB).
- Page 1 (`/`): Slide Analysis, Real Post-Analysis Matplotlib Graphs & Model Comparison
- Page 2 (`/live-scan`): Real-Time Doctor Breast Tissue Scanner
  (Browser WebRTC Camera + Local USB/System OpenCV Camera; no photo/PDF uploads allowed).
"""

import os
import sys
import gc
import json
import time
import base64
import tempfile
import traceback
import threading
import subprocess
import importlib.util
from flask import Flask, render_template, request, send_from_directory, jsonify
from werkzeug.utils import secure_filename

_TMP_ROOT = tempfile.gettempdir()
_YOLO_CFG_DIR = os.path.join(_TMP_ROOT, "ultralytics")
_MPL_CFG_DIR = os.path.join(_TMP_ROOT, "matplotlib")
_TORCH_CACHE_DIR = os.path.join(_TMP_ROOT, "torch")
for _d in (_YOLO_CFG_DIR, _MPL_CFG_DIR, _TORCH_CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")
os.environ.setdefault("YOLO_CONFIG_DIR", _YOLO_CFG_DIR)
os.environ.setdefault("MPLCONFIGDIR", _MPL_CFG_DIR)
os.environ.setdefault("TORCH_HOME", _TORCH_CACHE_DIR)
os.environ.setdefault("ULTRALYTICS_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

# Ensure project root and src are importable
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(current_dir, "src")
for p in (current_dir, src_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload cap

DATA_DIR = os.path.join(current_dir, "data")
OUTPUT_DIR = os.path.join(current_dir, "outputs")
MODELS_DIR = os.path.join(current_dir, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

_CAMERA_LOCK = threading.Lock()
_CAMERA_CAP = None
_CAMERA_INDEX = None


def _is_render_cloud() -> bool:
    return str(os.environ.get("RENDER", "")).strip().lower() in {"1", "true", "yes"}


def _get_container_memory_mb() -> int | None:
    """Reads Linux cgroup memory limit in MB if running inside a container."""
    for cgroup_path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            if os.path.exists(cgroup_path):
                with open(cgroup_path, "r", encoding="utf-8") as f:
                    raw = f.read().strip()
                if raw.isdigit():
                    val_mb = int(raw) // (1024 * 1024)
                    if 0 < val_mb < 1024 * 1024:
                        return val_mb
        except Exception:
            pass
    return None


def _is_low_memory_cloud() -> bool:
    """
    True when running on a constrained cloud container (<= 768 MB RAM, e.g. Render 512 MB Free Tier)
    where loading PyTorch + Ultralytics (~486 MB) alongside Gunicorn (~50 MB) triggers Linux cgroup OOM.
    """
    mem_mb = _get_container_memory_mb()
    if mem_mb is not None:
        return mem_mb <= 768
    return _is_render_cloud()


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
    env["YOLO_CONFIG_DIR"] = _YOLO_CFG_DIR
    env["MPLCONFIGDIR"] = _MPL_CFG_DIR
    env["TORCH_HOME"] = _TORCH_CACHE_DIR
    env["ULTRALYTICS_OFFLINE"] = "true"
    env["YOLO_AUTOINSTALL"] = "false"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run_subprocess_with_fallback(
    cmd_primary: list,
    cmd_fallback: list | None,
    primary_timeout: int,
    fallback_timeout: int,
    requested_engine: str,
) -> tuple[int, str, str, str | None]:
    """
    Runs inference/benchmark in an isolated subprocess with bounded timeouts and automatic
    CV fallback so Gunicorn never hits Render's 100s proxy timeout or OOMs the worker.
    """
    env = _subprocess_env()
    fallback_note = None
    primary_reason = None

    try:
        proc = subprocess.run(
            cmd_primary,
            cwd=current_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=primary_timeout,
        )
        if proc.returncode == 0:
            return proc.returncode, proc.stdout or "", proc.stderr or "", None
        primary_reason = f"exited with code {proc.returncode}"
    except subprocess.TimeoutExpired:
        primary_reason = f"exceeded {primary_timeout}s cloud CPU limit"
    except Exception as exc:
        primary_reason = f"{type(exc).__name__}: {exc}"

    if cmd_fallback and requested_engine == "yolo26":
        fallback_note = (
            f"YOLO26 subprocess {primary_reason} on host resource limits; "
            "automatically completed analysis using the low-memory Adaptive CV Engine."
        )
        try:
            proc_fb = subprocess.run(
                cmd_fallback,
                cwd=current_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=fallback_timeout,
            )
            return proc_fb.returncode, proc_fb.stdout or "", proc_fb.stderr or "", fallback_note
        except subprocess.TimeoutExpired:
            return (
                124,
                "",
                f"Fallback Adaptive CV subprocess exceeded {fallback_timeout}s timeout.",
                fallback_note,
            )
        except Exception as exc_fb:
            return 1, "", f"Fallback Adaptive CV failed: {exc_fb}", fallback_note

    return 1, "", f"Subprocess failed ({primary_reason or 'unknown error'}).", None


def _get_or_open_camera(cam_index: int = 0):
    import cv2

    global _CAMERA_CAP, _CAMERA_INDEX
    if _CAMERA_CAP is not None and _CAMERA_CAP.isOpened() and _CAMERA_INDEX == cam_index:
        return _CAMERA_CAP
    if _CAMERA_CAP is not None:
        try:
            _CAMERA_CAP.release()
        except Exception:
            pass

    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(cam_index)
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


def _analyze_live_frame_bgr(frame_bgr, requested_engine: str = "auto") -> dict:
    from preprocessing import ImagePreprocessor
    from ratio_analyzer import RatioAnalyzer

    t0 = time.perf_counter()
    h, w = frame_bgr.shape[:2]
    area_scale = max(0.18, float(h * w) / float(1500 * 1500))
    scaled_min_area = max(140, int(500 * area_scale))

    active_engine = _resolve_engine_fast(requested_engine)
    fallback_note = None
    if _is_low_memory_cloud() and active_engine == "yolo26":
        # Render Free Tier provides 512 MB RAM total; running PyTorch weights inside the live
        # Gunicorn worker exceeds 512 MB and triggers OOM (HTTP 500/502). Route live frames to CV.
        active_engine = "cv"
        fallback_note = "Cloud 512 MB RAM mode: live camera streaming uses Adaptive CV Engine."

    preprocessor = ImagePreprocessor(enable_flatfield=True, enable_clahe=False)
    pp = preprocessor.preprocess(
        frame_bgr,
        compute_enhanced=(active_engine != "yolo26"),
        compute_od=(active_engine != "yolo26"),
    )

    cells = None
    if active_engine == "yolo26":
        try:
            from yolo26_engine import YOLO26CellSegmenter, YOLO26SignalDetector

            segmenter = YOLO26CellSegmenter(
                os.path.join(MODELS_DIR, "yolo26_cell_seg.pt"),
                conf_thresh=0.38,
                min_area=scaled_min_area,
                keep_multiple_cached=True,
            )
            cells = segmenter.segment_nuclei(frame_bgr, top_k=100, preprocessed=pp)
            detector = YOLO26SignalDetector(
                os.path.join(MODELS_DIR, "yolo26_signal_det.pt"),
                conf_thresh=0.25,
                keep_multiple_cached=True,
            )
            cells = detector.quantify_slide(frame_bgr, cells, preprocessed=pp)
        except Exception as exc:
            print(f"[WARN] Live-scan YOLO26 fallback to CV: {exc}", file=sys.stderr, flush=True)
            active_engine = "cv"
            fallback_note = f"YOLO26 live inference fallback ({type(exc).__name__}); used Adaptive CV Engine."
            pp = preprocessor.preprocess(frame_bgr, compute_enhanced=True, compute_od=True)
            cells = None

    if cells is None:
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

    if _is_low_memory_cloud():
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
        "fallback_note": fallback_note,
        "detections": detections,
    }


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "engine": _resolve_engine_fast("auto"),
        "low_memory_cloud": _is_low_memory_cloud(),
        "cgroup_memory_mb": _get_container_memory_mb(),
    })


@app.route("/", methods=["GET"])
def index():
    default_engine = "cv" if _is_low_memory_cloud() else _resolve_engine_fast("auto")
    return render_template(
        "index.html",
        report=None,
        benchmark=None,
        selected_engine=default_engine,
        cache_bust=int(time.time()),
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    patient_id = secure_filename(request.form.get("patient_id", "c-001").strip()) or "c-001"
    requested_engine = _resolve_engine_fast(request.form.get("engine", "auto"))
    uploaded_file = request.files.get("slide_file")
    sample_select = request.form.get("sample_select")

    if uploaded_file and uploaded_file.filename:
        filename = secure_filename(uploaded_file.filename) or "uploaded_slide.png"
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
    report = None

    if not os.path.exists(img_path):
        analysis_error = f"Selected slide file was not found: {os.path.basename(img_path)}"
    else:
        low_mem = _is_low_memory_cloud()
        effective_engine = requested_engine
        pre_note = None
        if low_mem and requested_engine == "yolo26":
            effective_engine = "cv"
            pre_note = (
                "Cloud 512 MB RAM Tier detected: automatically switched from PyTorch YOLO26 (~486 MB RAM) "
                "to Adaptive CV Engine (~262 MB RAM) to prevent cloud Out-Of-Memory (500/502) errors."
            )

        cmd_primary = [
            sys.executable,
            main_script,
            "--image", img_path,
            "--patient_id", patient_id,
            "--top_cells", "100",
            "--engine", effective_engine,
            "--output_dir", OUTPUT_DIR,
            "--quiet",
        ]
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

        rc, out_txt, err_txt, fallback_note = _run_subprocess_with_fallback(
            cmd_primary=cmd_primary,
            cmd_fallback=cmd_cv if effective_engine == "yolo26" else None,
            primary_timeout=45 if _is_render_cloud() else 155,
            fallback_timeout=35 if _is_render_cloud() else 120,
            requested_engine=effective_engine,
        )
        combined_note = pre_note or fallback_note

        if rc == 0 and os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    report = json.load(f)
                if combined_note:
                    report["execution_log"] = f"[Notice] {combined_note}\n\n" + report.get("execution_log", "")
            except Exception as exc:
                analysis_error = f"Analysis output read error: {exc}"
        else:
            err_detail = (err_txt or out_txt or f"Process exited with code {rc}").strip()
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

    low_mem = _is_low_memory_cloud()
    effective_engine = requested_engine
    pre_note = None
    if low_mem and requested_engine == "yolo26":
        effective_engine = "cv"
        pre_note = (
            "Cloud 512 MB RAM Tier detected: running 4-slide benchmark on Adaptive CV Engine "
            "to keep memory safely under 512 MB."
        )

    cmd_primary = [sys.executable, eval_script, "--engine", effective_engine, "--quiet"]
    cmd_cv = [sys.executable, eval_script, "--engine", "cv", "--quiet"]
    rc, out_txt, err_txt, fallback_note = _run_subprocess_with_fallback(
        cmd_primary=cmd_primary,
        cmd_fallback=cmd_cv if effective_engine == "yolo26" else None,
        primary_timeout=45 if _is_render_cloud() else 170,
        fallback_timeout=40 if _is_render_cloud() else 120,
        requested_engine=effective_engine,
    )
    combined_note = pre_note or fallback_note

    summary = None
    if rc == 0 and os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
            if combined_note:
                summary["notice"] = combined_note
        except Exception as exc:
            analysis_error = f"Benchmark output read error: {exc}"
    else:
        err_detail = (err_txt or out_txt or f"Process exited with code {rc}").strip()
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
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    report = json.load(f)
            except Exception as exc:
                search_error = f"Unable to read saved report for '{query_id}': {exc}"
        else:
            search_error = f"No saved scan found for Patient ID '{query_id}'."
    return render_template(
        "index.html",
        report=report,
        benchmark=None,
        search_error=search_error,
        selected_engine=(report.get("engine") if report else ("cv" if _is_low_memory_cloud() else _resolve_engine_fast("auto"))),
        cache_bust=int(time.time()),
    )


# =========================================================================
# PAGE 2: REAL-TIME DOCTOR BREAST TISSUE SCANNER (LIVE CAMERA STREAM ONLY)
# =========================================================================
@app.route("/live-scan", methods=["GET"])
def live_scan():
    active_engine = "cv" if _is_low_memory_cloud() else _resolve_engine_fast("auto")
    return render_template(
        "live_scan.html",
        active_engine=active_engine,
        is_cloud=_is_render_cloud(),
    )


@app.route("/api/live_scan_frame", methods=["POST"])
def api_live_scan_frame():
    """
    Processes a live camera frame captured from the browser WebRTC camera stream.
    Rejects non-camera payloads.
    """
    import cv2
    import numpy as np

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

    try:
        result = _analyze_live_frame_bgr(frame_bgr, payload.get("engine", "auto"))
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"Live scan inference failed: {exc}"}), 500


@app.route("/api/server_camera_frame", methods=["POST"])
def api_server_camera_frame():
    """
    Direct USB/System Microscope Camera capture via OpenCV (for local desktop execution).
    """
    import cv2

    if _is_render_cloud():
        return jsonify({
            "error": "Cloud server has no physical USB microscope camera. Use Browser Camera (WebRTC) on your device and grant camera permission."
        }), 400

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

    try:
        result = _analyze_live_frame_bgr(frame_bgr, engine)
        ok_jpg, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok_jpg:
            result["frame_image"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"error": f"Server camera inference failed: {exc}"}), 500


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


@app.errorhandler(413)
def handle_file_too_large(_exc):
    if request.path.startswith("/api/"):
        return jsonify({"error": "Uploaded payload exceeds the 50 MB server limit."}), 413
    return render_template(
        "index.html",
        report=None,
        benchmark=None,
        analysis_error="Uploaded file exceeds the 50 MB cloud limit. Please upload a smaller tile or PNG/TIFF crop.",
        selected_sample="",
        selected_engine="cv" if _is_low_memory_cloud() else _resolve_engine_fast("auto"),
        cache_bust=int(time.time()),
    ), 413


@app.errorhandler(Exception)
def handle_unexpected_error(exc):
    traceback.print_exc()
    if request.path.startswith("/api/"):
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    try:
        return render_template(
            "index.html",
            report=None,
            benchmark=None,
            analysis_error=f"Server notice ({type(exc).__name__}): {exc}",
            selected_sample="",
            selected_engine="cv" if _is_low_memory_cloud() else _resolve_engine_fast("auto"),
            cache_bust=int(time.time()),
        ), 500
    except Exception:
        return f"Server error ({type(exc).__name__}): {exc}", 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"[*] Starting Clinical Web Server at http://127.0.0.1:{port} (also http://localhost:{port})")
    app.run(host=host, port=port, debug=False)
