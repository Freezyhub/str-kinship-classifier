"""Measured top-label expected calibration error for multiclass scores."""
from __future__ import annotations
import numpy as np


def top_label_ece(y_true, y_pred, probabilities, n_bins: int = 10) -> float:
    """Weighted absolute confidence–accuracy difference in equal-width bins.

    This is a descriptive finite-sample estimate, not proof of calibration.
    Labels and probability columns must use a consistent model class ordering.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    probs = np.asarray(probabilities, dtype=float)
    truth, pred = np.asarray(y_true), np.asarray(y_pred)
    if probs.ndim != 2 or len(probs) == 0 or len(probs) != len(truth) or len(truth) != len(pred):
        raise ValueError("truth, predictions and probabilities must align")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("invalid probability distribution")
    conf = probs.max(axis=1)
    correct = truth == pred
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(mask.sum() / len(conf) * abs(correct[mask].mean() - conf[mask].mean())
                     for i in range(n_bins) if (mask := idx == i).any()))
