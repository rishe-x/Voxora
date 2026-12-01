"""
Unit tests for anti-spoofing metrics:
- Equal Error Rate (EER %) calculation
- Minimum Tandem Detection Cost Function (min-tDCF)
- ROC-AUC and partial AUC
"""

import numpy as np
import pytest

from src.training.metrics import (
    calculate_eer,
    calculate_min_tdcf,
    calculate_auc,
    compute_all_metrics,
)


def test_calculate_eer_perfect_separation():
    # Bonafide scores: low spoof probability (0.0 to 0.2)
    # Spoof scores: high spoof probability (0.8 to 1.0)
    bonafide = np.linspace(0.0, 0.2, 50)
    spoof = np.linspace(0.8, 1.0, 50)

    scores = np.concatenate([bonafide, spoof])
    labels = np.array([0] * 50 + [1] * 50)

    eer, threshold, _, far, frr = calculate_eer(scores, labels, score_is_spoof_prob=True)

    # Perfect separation must yield 0.0% EER
    assert eer == pytest.approx(0.0, abs=1e-3)
    assert 0.2 <= threshold <= 0.8


def test_calculate_eer_random_overlap():
    np.random.seed(42)
    # Uniformly distributed scores across both classes
    scores = np.random.uniform(0.0, 1.0, 200)
    labels = np.random.randint(0, 2, 200)

    eer, threshold, _, _, _ = calculate_eer(scores, labels)
    # Random guessing EER should be around ~50%
    assert 35.0 <= eer <= 65.0


def test_calculate_min_tdcf_bounded():
    scores = np.linspace(0.0, 1.0, 100)
    labels = np.array([0] * 50 + [1] * 50)

    min_tdcf = calculate_min_tdcf(scores, labels)
    assert min_tdcf >= 0.0
    assert not np.isnan(min_tdcf)


def test_compute_all_metrics():
    bonafide = np.array([0.1, 0.2, 0.15, 0.25])
    spoof = np.array([0.8, 0.9, 0.85, 0.95])
    scores = np.concatenate([bonafide, spoof])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    metrics = compute_all_metrics(scores, labels)
    assert "eer_pct" in metrics
    assert "eer_threshold" in metrics
    assert "min_tdcf" in metrics
    assert "roc_auc" in metrics
    assert metrics["roc_auc"] == 1.0

