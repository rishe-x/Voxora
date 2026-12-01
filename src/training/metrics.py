"""
Evaluation Metrics for Audio Anti-Spoofing:
- Equal Error Rate (EER %)
- Minimum Tandem Detection Cost Function (min-tDCF)
- ROC-AUC and Partial AUC (low FPR regime)
"""

from typing import Dict, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def calculate_eer(
    scores: Union[np.ndarray, list],
    labels: Union[np.ndarray, list],
    score_is_spoof_prob: bool = True,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Equal Error Rate (EER %) where False Acceptance Rate (FAR) == False Rejection Rate (FRR).

    Args:
        scores: Predicted scores (1D array)
        labels: Ground truth binary labels (0: Bonafide, 1: Spoof)
        score_is_spoof_prob: If True, higher score means more likely Spoof.
                             If False, higher score means more likely Bonafide (ASV standard).

    Returns:
        eer: Equal Error Rate expressed as percentage (e.g. 1.45%)
        threshold: Optimal decision threshold at EER
        thresholds: Array of evaluation thresholds
        far: False Acceptance Rate curve
        frr: False Rejection Rate curve
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length.")

    # Bonafide scores and Spoof scores
    bonafide_scores = scores[labels == 0]
    spoof_scores = scores[labels == 1]

    if len(bonafide_scores) == 0 or len(spoof_scores) == 0:
        return 0.0, 0.0, np.array([]), np.array([]), np.array([])

    if score_is_spoof_prob:
        # Higher score = Spoof (Decision: score >= tau -> classify as Spoof)
        # False Rejection (FRR): Bonafide classified as Spoof (bonafide score >= tau)
        # False Acceptance (FAR): Spoof classified as Bonafide (spoof score < tau)
        thresholds = np.sort(np.unique(scores))
        if len(thresholds) > 10000:
            thresholds = np.linspace(thresholds[0], thresholds[-1], 10000)

        # Vectorized searchsorted for fast computation
        bonafide_sorted = np.sort(bonafide_scores)
        spoof_sorted = np.sort(spoof_scores)

        # frr: proportion of bonafide >= tau
        frr = 1.0 - (np.searchsorted(bonafide_sorted, thresholds, side="left") / len(bonafide_scores))
        # far: proportion of spoof < tau
        far = np.searchsorted(spoof_sorted, thresholds, side="left") / len(spoof_scores)
    else:
        # Standard ASV convention: Higher score = Bonafide
        thresholds = np.sort(np.unique(scores))
        if len(thresholds) > 10000:
            thresholds = np.linspace(thresholds[0], thresholds[-1], 10000)

        bonafide_sorted = np.sort(bonafide_scores)
        spoof_sorted = np.sort(spoof_scores)

        # frr: proportion of bonafide < tau
        frr = np.searchsorted(bonafide_sorted, thresholds, side="left") / len(bonafide_scores)
        # far: proportion of spoof >= tau
        far = 1.0 - (np.searchsorted(spoof_sorted, thresholds, side="left") / len(spoof_scores))

    # Find the index where FAR and FRR intersect
    diff = far - frr
    abs_diff = np.abs(diff)
    min_idx = np.argmin(abs_diff)

    # Linear interpolation for high precision
    if min_idx < len(diff) - 1 and diff[min_idx] * diff[min_idx + 1] < 0:
        # Crosses zero between min_idx and min_idx + 1
        t1, t2 = thresholds[min_idx], thresholds[min_idx + 1]
        far1, far2 = far[min_idx], far[min_idx + 1]
        frr1, frr2 = frr[min_idx], frr[min_idx + 1]
        # (far1 - frr1) + slope * delta = 0
        slope = (far2 - frr2) - (far1 - frr1)
        if abs(slope) > 1e-12:
            alpha = -(far1 - frr1) / slope
            best_thresh = t1 + alpha * (t2 - t1)
            eer_val = far1 + alpha * (far2 - far1)
        else:
            best_thresh = thresholds[min_idx]
            eer_val = (far[min_idx] + frr[min_idx]) / 2.0
    else:
        best_thresh = thresholds[min_idx]
        eer_val = (far[min_idx] + frr[min_idx]) / 2.0

    eer_percentage = float(eer_val * 100.0)
    return eer_percentage, float(best_thresh), thresholds, far, frr


def calculate_min_tdcf(
    scores: Union[np.ndarray, list],
    labels: Union[np.ndarray, list],
    p_spoof: float = 0.05,
    p_tar: float = 0.90,
    p_non: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    c_miss_asv: float = 1.0,
    c_fa_asv: float = 10.0,
    p_miss_asv: float = 0.01,
    p_fa_asv: float = 0.01,
    p_spoof_asv: float = 0.005,
) -> float:
    """
    Computes normalized minimum tandem Detection Cost Function (min-tDCF) as defined
    in the ASVspoof 2019/2021 evaluation guidelines.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    bonafide_scores = scores[labels == 0]
    spoof_scores = scores[labels == 1]

    if len(bonafide_scores) == 0 or len(spoof_scores) == 0:
        return 0.0

    thresholds = np.sort(np.unique(scores))
    if len(thresholds) > 5000:
        thresholds = np.linspace(thresholds[0], thresholds[-1], 5000)

    # Cost parameters
    c1 = (
        c_miss * p_tar * p_miss_asv
        - c_fa * p_non * (1.0 - p_fa_asv)
    )
    c2 = c_fa * p_spoof * (1.0 - p_spoof_asv)

    # Normalized weights
    c_cm_miss = c_miss * p_tar * (1.0 - p_miss_asv)
    c_cm_fa = c_fa * p_spoof * p_spoof_asv

    bonafide_sorted = np.sort(bonafide_scores)
    spoof_sorted = np.sort(spoof_scores)

    # P_miss_cm: bonafide rejected as spoof
    p_miss_cm = 1.0 - (np.searchsorted(bonafide_sorted, thresholds, side="left") / len(bonafide_scores))
    # P_fa_cm: spoof accepted as bonafide
    p_fa_cm = np.searchsorted(spoof_sorted, thresholds, side="left") / len(spoof_scores)

    t_dcf = c_cm_miss * p_miss_cm + c_cm_fa * p_fa_cm
    # Default baseline cost
    c_default = min(c_cm_miss, c_cm_fa)
    min_tdcf_val = np.min(t_dcf) / max(1e-8, c_default)
    return float(min_tdcf_val)


def calculate_auc(
    scores: Union[np.ndarray, list],
    labels: Union[np.ndarray, list],
    max_fpr: float = 0.05,
) -> Tuple[float, float]:
    """
    Computes standard ROC-AUC and Partial AUC in low False Alarm regime [0.0, max_fpr].
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)

    if len(np.unique(labels)) < 2:
        return 1.0, 1.0

    auc = float(roc_auc_score(labels, scores))
    try:
        p_auc = float(roc_auc_score(labels, scores, max_fpr=max_fpr))
    except Exception:
        p_auc = auc

    return auc, p_auc


def compute_all_metrics(
    scores: Union[np.ndarray, list],
    labels: Union[np.ndarray, list],
    score_is_spoof_prob: bool = True,
) -> Dict[str, float]:
    """
    Aggregates all anti-spoofing benchmark metrics in a clean dictionary.
    """
    eer, thresh, _, _, _ = calculate_eer(scores, labels, score_is_spoof_prob=score_is_spoof_prob)
    min_tdcf = calculate_min_tdcf(scores, labels)
    auc, p_auc = calculate_auc(scores, labels, max_fpr=0.05)

    return {
        "eer_pct": eer,
        "eer_threshold": thresh,
        "min_tdcf": min_tdcf,
        "roc_auc": auc,
        "partial_auc_005": p_auc,
    }

