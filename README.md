# Dual-Signal Histopathology Analytics for Automated HER2/CEP17 Gene Amplification Scoring in Breast Cancer (YOLO26 Edition)

**CSIR-Fourth Paradigm Institute (CSIR-4PI) Internship Project**  
*Author:* Chaviti Sai Leela  
*Repository:* [https://github.com/chavitisaileela/HER2-Gene-Detection-DISH](https://github.com/chavitisaileela/HER2-Gene-Detection-DISH)

---

## 1. Project Overview & Clinical Objective

Accurate evaluation of **HER2** (*Human Epidermal Growth Factor Receptor 2*) gene amplification is a critical diagnostic milestone in breast cancer management, directly determining patient eligibility for targeted therapies such as **Trastuzumab (Herceptin)**.

This project implements a two-stage **Ultralytics YOLO26** deep learning pipeline for automated brightfield **Dual In Situ Hybridization (DISH)** microscopy analysis, inspired by *Micaraseth et al. (Intelligence-Based Medicine, 2026)* and upgraded to **YOLO26**:
* **Black Signals**: Chromogenic silver precipitation marking the **HER2 oncogene** on Chromosome 17.
* **Red Signals**: Fast Red chromogen marking the **CEP17 centromeric region** of Chromosome 17 (reference probe).
* **Nuclei**: Counterstained with pale blue/purple hematoxylin.

### Why Ultralytics YOLO26?
Compared to YOLOv11, **YOLO26** (`yolo26n-seg` & `yolo26n`) introduces four major advances ideal for computational pathology:
1. **Native End-to-End NMS-Free Inference**: Dual-head design eliminates post-processing Non-Maximum Suppression bottlenecks.
2. **DFL-Free Unconstrained Regression**: Removes Distribution Focal Loss for lighter, faster detection and segmentation heads.
3. **Multi-Scale Proto Module (`-seg`)**: Generates high-resolution nuclear boundary masks from multi-scale neck/backbone features.
4. **STAL (Small-Target-Aware Label Assignment) + ProgLoss + MuSGD**: Specifically boosts recall and localization accuracy on tiny $3\text{--}5\text{ px}$ intracellular HER2 and CEP17 dots.

---

## 2. Two-Stage System Architecture

1. **Multimodal Image Ingestion (`src/data_loader.py`)**: High-resolution loading of brightfield microscopy crops and tiled TIFF/PNG slides ($1500 \times 1500$ px).
2. **Illumination & Stain Preprocessing (`src/preprocessing.py`)**: Flat-field background correction, CIE-LAB CLAHE contrast enhancement, and Beer-Lambert Optical Density (OD) conversion.
3. **Stage 1 — YOLO26 Cell Nucleus Segmentation (`src/yolo26_engine.py`, `models/yolo26_cell_seg.pt`)**:
   - Uses trained **`yolo26n-seg`** to segment nuclei, applies pathologist inclusion criteria (excluding border-clipped cells and debris), and ranks the **Top-100** highest-confidence cells.
4. **Stage 2 — YOLO26 Dual-Color Signal Detection (`src/yolo26_engine.py`, `models/yolo26_signal_det.pt`)**:
   - Batches all cropped nucleus patches through trained **`yolo26n`** to detect `class 0: HER2_black` and `class 1: CEP17_red` strictly inside each nuclear mask.
   - *(Also retains the Adaptive CV Engine in `src/cell_segmentation.py` & `src/signal_detector.py` for comparative evaluation.)*
5. **Clinical Ratio Scoring (`src/ratio_analyzer.py`)**: Computes $\text{HER2/CEP17}$ ratio and average HER2 copy number per cell using ASCO/CAP criteria:
   - **POSITIVE:** $\text{Ratio} \ge 2.0$ AND $\text{Avg HER2} \ge 4.0$
   - **NEGATIVE:** $\text{Ratio} < 2.0$ AND $\text{Avg HER2} < 4.0$
6. **Quantitative Evaluation (`src/metrics.py`, `evaluate.py`) & Clinical Dashboard (`app.py`)**:
   - Computes Segmentation F1 & Mean IoU, Signal Accuracy / Precision / Recall / F1, 3×3 Confusion Matrix (Fig. 5), Table 7 count error rates, and Per-Cell Counting Deviations (Fig. 8).
   - Displays all pipeline logs, metrics, charts, and annotated overlays directly in the web interface with an illuminated **`⋮`** Print / Save-as-PDF / Offline HTML download menu.

---

## 3. Verified Benchmark & YOLO26 Test Results

### A. YOLO26 Held-Out Test Split Performance (`models/yolo26_training_metrics.json`)
* **Stage 1 (`yolo26n-seg`, 25 epochs, 640px):** Box Precision = **85.08%**, Box Recall = **95.07%**, Box mAP@50 = **94.91%**, Mask mAP@50 = **94.91%**, Mask mAP@50-95 = **72.42%**.
* **Stage 2 (`yolo26n`, 30 epochs, 160px):** Precision = **99.75%**, Recall = **100.0%**, mAP@50 = **100.0%**, mAP@50-95 = **76.82%**.

### B. End-to-End 4-Slide Benchmark Comparison (115 Nuclei)

| Metric | Baseline (v1.0) | Adaptive CV (v2.0) | **YOLO26 Pipeline (v3.0)** |
| :--- | :---: | :---: | :---: |
| **Cell Segmentation F1** | 100.0% | 100.0% | **99.14%** |
| **Overall Signal Accuracy** | 75.31% – 78.95% | 97.53% | **99.45%** |
| **HER2 (Black) Precision / Recall / F1** | ~99.1% / ~88.6% / ~93.5% | 100.0% / 96.70% / 98.32% | **99.45% / 100.0% / 99.72%** |
| **HER2 (Black) Count Error Rate** | 2.38% – 18.18% | 3.30% | **0.55%** |
| **CEP17 (Red) Precision / Recall / F1** | ~99.1% / ~55.6% / ~71.2% | 100.0% / 100.0% / 100.0% | **99.46% / 100.0% / 99.73%** |
| **CEP17 (Red) Count Error Rate** | 37.78% – 48.72% | 0.00% | **0.55%** |
| **Per-Cell Dev (HER2 / CEP17)** | — | Mean -0.1565 / 0.0000 | **Mean 0.0000 / 0.0000 (SD 0.0)** |
| **Clinical Status Concordance** | — | 100.0% | **100.0%** |
| **Avg Speed ($1500 \times 1500$ slide)** | — | 0.64 s | **0.94 s (0.51–0.57 s warm)** |

---

## 4. Execution Instructions

### 1. Prepare YOLO26 Training Dataset (70:20:10 Split) & Train Models
```powershell
python training/prepare_yolo26_dataset.py
python training/train_yolo26.py
```

### 2. Run Single-Slide Analysis (YOLO26 Default)
```powershell
python main.py --image "data/sample_positive_patient_c001.png" --patient_id "csir-c001" --engine yolo26
```

### 3. Run 4-Slide Benchmark & Accuracy Evaluation
```powershell
python evaluate.py --engine yolo26
```

### 4. Launch Interactive Clinical Web Application
```powershell
python app.py
```
Open `http://127.0.0.1:5000` in your browser to analyze slides, compare **YOLO26** vs. **Adaptive CV**, inspect metrics, and print or download the complete report.
