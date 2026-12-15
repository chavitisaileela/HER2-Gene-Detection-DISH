"""
ratio_analyzer.py
Clinical Interpretation, Breast Cancer Subtype Classification & Ratio Module.
Applies official ASCO/CAP 2023 ISH guidelines (Wolff et al., J Clin Oncol 2023; Ref [29]
in Micaraseth et al., Intelligence-Based Medicine 2026) to classify HER2 status and
determine breast cancer molecular subtype (ASCO/CAP Groups 1–5):
- Group 1 (HER2+ Amplified): Ratio >= 2.0 and Avg HER2 >= 4.0
- Group 2 (Equivocal / Monosomy 17): Ratio >= 2.0 and Avg HER2 < 4.0
- Group 3 (HER2+ Polysomy / Co-Amplified): Ratio < 2.0 and Avg HER2 >= 6.0
- Group 4 (Equivocal / Indeterminate): Ratio < 2.0 and 4.0 <= Avg HER2 < 6.0
- Group 5 (HER2- Non-Amplified): Ratio < 2.0 and Avg HER2 < 4.0
"""

from typing import List, Dict, Any


class RatioAnalyzer:
    """
    Computes clinical diagnostic metrics, HER2/CEP17 ratio, and breast cancer
    HER2 molecular subtype classification from quantified DISH nuclei.
    """

    @staticmethod
    def analyze(cells: List[Dict[str, Any]], patient_id: str = "Unknown") -> Dict[str, Any]:
        """
        Analyzes quantified cells and produces clinical diagnostic conclusions.
        """
        total_cells = len(cells)
        if total_cells == 0:
            return {
                "patient_id": patient_id,
                "total_cells": 0,
                "total_her2": 0,
                "total_cep17": 0,
                "her2_cep17_ratio": 0.0,
                "avg_her2_per_cell": 0.0,
                "avg_cep17_per_cell": 0.0,
                "status": "INCONCLUSIVE",
                "cancer_type": "Inconclusive — No Diagnostically Eligible Tumor Nuclei Detected",
                "asco_cap_group": "Unclassified",
                "clinical_interpretation": "No diagnostically acceptable nuclei detected in the current field of view.",
                "cell_breakdown": [],
            }

        total_her2 = sum(c.get("her2_count", 0) for c in cells)
        total_cep17 = sum(c.get("cep17_count", 0) for c in cells)

        if total_cep17 > 0:
            ratio = round(float(total_her2) / float(total_cep17), 2)
        else:
            ratio = float(total_her2) if total_her2 > 0 else 0.0

        avg_her2 = round(float(total_her2) / float(total_cells), 2)
        avg_cep17 = round(float(total_cep17) / float(total_cells), 2)

        # Official ASCO/CAP 2023 HER2 ISH Diagnostic Classification (Groups 1–5)
        if ratio >= 2.0 and avg_her2 >= 4.0:
            status = "POSITIVE"
            asco_group = "ASCO/CAP Group 1"
            cancer_type = "HER2-Positive Invasive Breast Carcinoma (Classical HER2 Gene Amplification)"
            interpretation = (
                "Classical HER2 gene amplification confirmed (Ratio >= 2.0 and Avg HER2 >= 4.0/cell). "
                "Aggressive HER2-overexpressing subtype; eligible for anti-HER2 targeted therapy (e.g., Trastuzumab)."
            )
        elif ratio >= 2.0 and avg_her2 < 4.0:
            status = "EQUIVOCAL"
            asco_group = "ASCO/CAP Group 2"
            cancer_type = "HER2-Equivocal Breast Carcinoma (Monosomy 17 / Low HER2 Copy Number)"
            interpretation = (
                "Borderline/Equivocal result: Ratio >= 2.0 but average HER2 copy number < 4.0 per cell. "
                "Requires concurrent IHC correlation and expanded 40–60 cell recount."
            )
        elif ratio < 2.0 and avg_her2 >= 6.0:
            status = "POSITIVE"
            asco_group = "ASCO/CAP Group 3"
            cancer_type = "HER2-Positive Breast Carcinoma (Polysomy 17 / High HER2 Copy Co-Amplification)"
            interpretation = (
                "HER2-Positive by high copy number (>= 6.0 HER2 signals/cell despite Ratio < 2.0 due to CEP17 co-amplification). "
                "Requires IHC concordance check; eligible for HER2-targeted therapy if IHC 2+/3+."
            )
        elif ratio < 2.0 and avg_her2 >= 4.0:
            status = "EQUIVOCAL"
            asco_group = "ASCO/CAP Group 4"
            cancer_type = "HER2-Equivocal Breast Carcinoma (Borderline Elevated HER2 Copy 4.0–5.9)"
            interpretation = (
                "Indeterminate/Equivocal result: Ratio < 2.0 with 4.0–5.99 HER2 signals/cell. "
                "Recommend IHC review and additional observer scoring."
            )
        else:
            status = "NEGATIVE"
            asco_group = "ASCO/CAP Group 5"
            cancer_type = "HER2-Negative Breast Carcinoma (Non-Amplified; Luminal or Triple-Negative pending ER/PR IHC)"
            interpretation = (
                "No significant HER2 gene amplification detected (Ratio < 2.0 and Avg HER2 < 4.0/cell). "
                "Not eligible for classical anti-HER2 monotherapy; correlate with ER/PR receptor IHC to distinguish Luminal vs. Triple-Negative subtype."
            )

        cell_breakdown = []
        for c in cells:
            cell_breakdown.append({
                "cell_id": c["cell_id"],
                "center": c["center"],
                "her2_count": c.get("her2_count", 0),
                "cep17_count": c.get("cep17_count", 0),
                "ratio": c.get("cell_ratio"),
                "confidence": c.get("confidence", 0.0),
            })

        return {
            "patient_id": patient_id,
            "total_cells": total_cells,
            "total_her2": total_her2,
            "total_cep17": total_cep17,
            "her2_cep17_ratio": ratio,
            "avg_her2_per_cell": avg_her2,
            "avg_cep17_per_cell": avg_cep17,
            "status": status,
            "asco_cap_group": asco_group,
            "cancer_type": cancer_type,
            "clinical_interpretation": interpretation,
            "cell_breakdown": cell_breakdown,
        }
