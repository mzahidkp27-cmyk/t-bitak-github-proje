from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


class DistanceBaseline:
    """Naive rule-based baseline predicting explosion when nearest neighbor is too close."""

    def __init__(self, dist_idx: int) -> None:
        self.dist_idx = dist_idx
        self.threshold = 1.0

    def fit(self, X_val: np.ndarray, y_val: np.ndarray) -> "DistanceBaseline":
        dists = X_val[:, self.dist_idx]
        grid = np.linspace(0.4, 2.2, 361)
        best_f1 = -1.0
        best_t = 1.0
        for t in grid:
            preds = (dists < t).astype(np.uint8)
            score = f1_score(y_val, preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        self.threshold = best_t
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """Continuous risk score (higher = more likely to explode)."""
        return -X[:, self.dist_idx]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X[:, self.dist_idx] < self.threshold).astype(np.uint8)


class StaticT0Baseline:
    """Physics rule baseline: predicts explosion when max(F/F_s, tau/tau_s) > 1.0."""

    def __init__(self, max_combined_idx: int) -> None:
        self.max_combined_idx = max_combined_idx
        self.threshold = 1.0

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.max_combined_idx]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X[:, self.max_combined_idx] > self.threshold).astype(np.uint8)
