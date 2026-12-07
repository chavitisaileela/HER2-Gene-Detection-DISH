# Dual-Signal Histopathology Analytics for Automated HER2/CEP17 Gene Amplification Scoring in Breast Cancer

**CSIR-Fourth Paradigm Institute (CSIR-4PI) Internship Project**  
*Author:* Chaviti Sai Leela  
*Repository:* [https://github.com/chavitisaileela/HER2-Gene-Detection-DISH](https://github.com/chavitisaileela/HER2-Gene-Detection-DISH)

---

## 1. Project Overview & Clinical Objective

Accurate evaluation of **HER2** (*Human Epidermal Growth Factor Receptor 2*) gene amplification is a critical diagnostic milestone in breast cancer management, directly determining patient eligibility for targeted therapies such as **Trastuzumab (Herceptin)**.

This project implements an automated digital pathology system designed to analyze brightfield **Dual In Situ Hybridization (DISH)** microscopy images:
* **Black Signals**: Chromogenic silver precipitation marking the **HER2 oncogene** on Chromosome 17.
* **Red Signals**: Fast Red chromogen marking the **CEP17 centromeric region** of Chromosome 17 (reference probe).
* **Nuclei**: Counterstained with pale blue/purple hematoxylin.

### Clinical Diagnostic Guidelines (ASCO / CAP & Paper Table 2):
* **HER2 Positive (Amplification Detected):**
  $$\text{HER2 / CEP17 Ratio} \ge 2.0 \quad \text{AND} \quad \text{Average HER2 Copy Number} \ge 4.0 \text{ per cell}$$
* **HER2 Negative (No Significant Amplification):**
  $$\text{HER2 / CEP17 Ratio} < 2.0 \quad \text{AND} \quad \text{Average HER2 Copy Number} < 4.0 \text{ per cell}$$

---

## 2. System Architecture & Improvements (v2.0)

1. **Multimodal Image Ingestion (`src/data_loader.py`)**: High-resolution loading and validation of brightfield microscopy crops and tiled TIFF/PNG slides ($1500 \times 1500$ px).
2. **Illumination & Stain Preprocessing (`src/preprocessing.py`)**: Flat-field background correction (eliminates microscope vignetting), CIE-LAB CLAHE contrast enhancement, and Beer-Lambert Optical Density conversion.
3. **Watershed Nucleus Segmentation (`src/cell_segmentation.py`)**: Hematoxylin OD deconvolution, hole-filling, and distance-transform Watershed to split touching nuclei, followed by circularity/solidity/contrast filtering and Top-100 ranking.
4. **Peak-Splitting Dual-Color Signal Detector (`src/signal_detector.py`)**:
   - **CEP17 (Red)**: CIE-LAB $a^*$ opponent axis + RGB dominance with `peak_local_max` separation.
   - **HER2 (Black)**: Large-kernel ($13\times 13$) Black Top-Hat + nuclear-relative contrast dip with `peak_local_max` cluster splitting.
5. **Clinical Ratio Scoring (`src/ratio_analyzer.py`)**: Computes total probe counts, $\text{HER2/CEP17}$ ratio, average HER2 copy number per cell, and ASCO/CAP status.
6. **Quantitative Evaluation Engine (`src/metrics.py` & `evaluate.py`)**: Computes Segmentation F1 & Mean IoU, Signal Detection Accuracy, Precision, Recall, F1, 3×3 Confusion Matrix (Fig. 5), Table 7 count error rates, and Per-Cell Counting Deviations (Fig. 8).
7. **Multi-Scale Visualization (`src/visualizer.py`) & Clinical Web App (`app.py`)**: Interactive web interface with real-time metrics, confusion matrix, deviation histogram, 4-stage pipeline view, and annotated slides.

---

## 3. Benchmark Results (4-Slide Ground Truth Suite, 115 Nuclei)

| Metric | Baseline (v1.0) | Enhanced Pipeline (v2.0) |
| :--- | :---: | :---: |
| **Cell Segmentation F1 / Mean IoU** | 100.0% / 0.9421 | **100.0% / 0.9516** |
| **Overall Signal Detection Accuracy** | ~77.4% | **97.53%** |
| **HER2 (Black) Precision / Recall / F1** | 99.1% / ~88.6% / ~93.5% | **100.0% / 96.70% / 98.32%** |
| **HER2 (Black) Count Error Rate** | ~11.3% | **3.30%** |
| **CEP17 (Red) Precision / Recall / F1** | ~99.1% / ~55.6% / ~71.2% | **100.0% / 100.0% / 100.0%** |
| **CEP17 (Red) Count Error Rate** | ~43.8% | **0.00%** |
| **Clinical Status Concordance** | — | **100.0%** |
| **Avg Inference Speed ($1500 \times 1500$)** | — | **0.62 – 0.88 sec / slide** |

---

## 4. Execution Instructions

### 1. Generate Benchmark Dataset & Ground Truth
```powershell
python data/generate_sample_dish.py
```

### 2. Run Single-Slide Analysis & Metrics
```powershell
python main.py --image "data/sample_positive_patient_c001.png" --patient_id "csir-c001"
```

### 3. Run Full 4-Slide Evaluation Benchmark
```powershell
python evaluate.py
```

### 4. Launch Interactive Clinical Web Application
```powershell
python app.py
```
Open `http://127.0.0.1:5000` in your browser to analyze slides or click **"Run 4-Slide Benchmark & Metrics"**.
