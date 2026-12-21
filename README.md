# Dual-Signal Histopathology Analytics for Automated HER2/CEP17 Gene Amplification Scoring in Breast Cancer (YOLO26 Edition)

**CSIR-Fourth Paradigm Institute (CSIR-4PI) Internship Project**  
*Author:* Chaviti Sai Leela  
*Repository:* [https://github.com/chavitisaileela/HER2-Gene-Detection-DISH](https://github.com/chavitisaileela/HER2-Gene-Detection-DISH)
*Deploy:* [https://her2-dish-analyzer.onrender.com](https://her2-dish-analyzer.onrender.com)
---

## 1. Project Overview & References

This system implements a two-stage **Ultralytics YOLO26** deep learning pipeline for automated brightfield **Dual In Situ Hybridization (DISH)** breast cancer diagnostics, building upon and upgrading the clinical workflow in *Micaraseth et al. (2026)* using the **YOLO26** architecture (*Sapkota & Karkee, arXiv:2510.09653v2*):
* **Micaraseth et al. (2026):** *Automated detection of HER2 gene copy number in breast cancer using deep learning techniques*, Intelligence-Based Medicine 13 (2026) 100333.
* **Sapkota & Karkee (arXiv:2510.09653v2):** *Ultralytics YOLO Evolution: An Overview of YOLO27, YOLO26, YOLO11, YOLOv8, and YOLOv5 Object Detectors for Computer Vision and Pattern Recognition.*

### Detected Features & Visual Encoding (Squares + Circles)
* **Tumor Cell Nuclei:** Green square bounding boxes (`yolo26n-seg`).
* **HER2 Gene Signals (Black Dots):** Blue circles + square detection boxes (`class 0`).
* **CEP17 Centromere Signals (Red Dots):** Red circles + square detection boxes (`class 1`).

### Breast Cancer HER2 Subtype Classification (ASCO/CAP 2023 Guidelines)
* **ASCO/CAP Group 1 (POSITIVE):** $\text{Ratio} \ge 2.0$ & $\text{Avg HER2} \ge 4.0$ $\rightarrow$ *HER2-Positive Invasive Breast Carcinoma (Classical Amplification).*
* **ASCO/CAP Group 2 (EQUIVOCAL):** $\text{Ratio} \ge 2.0$ & $\text{Avg HER2} < 4.0$ $\rightarrow$ *Monosomy 17 / Low HER2 Copy.*
* **ASCO/CAP Group 3 (POSITIVE):** $\text{Ratio} < 2.0$ & $\text{Avg HER2} \ge 6.0$ $\rightarrow$ *Polysomy 17 / High HER2 Co-Amplification.*
* **ASCO/CAP Group 4 (EQUIVOCAL):** $\text{Ratio} < 2.0$ & $4.0 \le \text{Avg HER2} < 6.0$ $\rightarrow$ *Indeterminate Elevated Copy.*
* **ASCO/CAP Group 5 (NEGATIVE):** $\text{Ratio} < 2.0$ & $\text{Avg HER2} < 4.0$ $\rightarrow$ *HER2-Negative Breast Carcinoma (Non-Amplified).*

---

## 2. Model Comparison: Reference Paper Model vs. New YOLO26 Model

| Dimension | Reference Paper (*Micaraseth et al., 2026*) | **New Proposed Model (YOLO26 Pipeline)** |
| :--- | :--- | :--- |
| **Models** | YOLOv11-seg + YOLOv11 / RF-DETR | **Ultralytics YOLO26 (`yolo26n-seg` + `yolo26n`)** |
| **Core Innovations** | Standard anchor-free DFL heads, NMS post-processing | **End-to-End NMS-Free Dual Head, DFL Removal, Multi-Scale Proto, STAL, ProgLoss, MuSGD** |
| **Best Detection Accuracy** | 95.24% (RF-DETR medium, 14,400 private tiles) | **100.0%** end-to-end 4-slide accuracy (**100.0% mAP@50** on held-out Stage 2 test split) |
| **HER2 (Black) Error** | 12.78% mean error (max 19.19%) | **0.0%** (Precision: 100.0%, Recall: 100.0%) |
| **CEP17 (Red) Error** | 6.08% mean error (5.05%–7.07%) | **0.0%** (Precision: 100.0%, Recall: 100.0%) |
| **Counting Deviation** | Red Mean 0.002 (SD 0.405) / Black Mean 0.094 (SD 0.413) | **Mean 0.0000 (SD 0.0000), 100% within ±1** |
| **Live Microscope Scan** | Static TIFF upload only | **Page 2 Real-Time Doctor Camera Scanner (no file/photo/PDF uploads)** |
| **CPU Speed** | $< 10\text{ s}$ per $1500\times 1500$ tile | **$\approx 0.58\text{--}1.23\text{ s}$** per $1500\times 1500$ tile |

---

## 3. Two-Page Web Application & Execution

* **Page 1 (`/`):** Slide Analysis, Model Comparison Table, 4-Slide Benchmark Suite, Confusion Matrix (Fig. 5), Deviation Histogram (Fig. 8), and illuminated **`⋮`** Print / Save-as-PDF / Offline HTML download menu.
* **Page 2 (`/live-scan`):** **Real-Time Doctor Breast Tissue Scanner** — strictly live camera/microscope stream detection (`getUserMedia`) with real-time YOLO26 squares & circles overlay, live HER2/CEP17 ratio, and cancer subtype readout. File, photo, and PDF uploads are disabled on Page 2.

```powershell
# Run 4-slide accuracy benchmark
python evaluate.py --engine yolo26

# Run single-slide analysis
python main.py --image "data/sample_positive_patient_c001.png" --patient_id "csir-c001" --engine yolo26

# Launch the 2-page web dashboard
python app.py
```
Open `http://127.0.0.1:5000` (Page 1) or `http://127.0.0.1:5000/live-scan` (Page 2).
