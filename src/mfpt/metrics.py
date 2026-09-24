"""Detection metrics shared by training and offline scoring."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from sklearn.metrics import roc_curve


def equal_error_rate(labels: list[int], scores: list[float]) -> float:
    """Return EER by linearly interpolating the ROC operating points."""
    if set(labels) != {0, 1}:
        raise ValueError("EER requires both spoof (0) and bona-fide (1) examples.")
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    unique_fpr, inverse = np.unique(fpr, return_inverse=True)
    best_tpr = np.zeros_like(unique_fpr)
    np.maximum.at(best_tpr, inverse, tpr)

    def difference(false_positive_rate: float) -> float:
        true_positive_rate = float(np.interp(false_positive_rate, unique_fpr, best_tpr))
        return 1.0 - false_positive_rate - true_positive_rate

    return float(brentq(difference, 0.0, 1.0))
