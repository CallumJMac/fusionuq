"""OOD detection using Mahalanobis distance."""
from __future__ import annotations
import numpy as np
from sklearn.covariance import EmpiricalCovariance


class OODDetector:
    def __init__(self):
        self._cov_estimator: EmpiricalCovariance | None = None

    def fit(self, X: np.ndarray) -> "OODDetector":
        X = np.asarray(X, dtype=float)
        self._cov_estimator = EmpiricalCovariance()
        self._cov_estimator.fit(X)
        return self

    def mahalanobis_distance(self, X: np.ndarray) -> float:
        if self._cov_estimator is None:
            raise RuntimeError("Call fit() first")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[0] != 1:
            raise ValueError(
                f"mahalanobis_distance expects a single sample with shape (1, n_features), "
                f"got shape {X.shape}"
            )
        distances = self._cov_estimator.mahalanobis(X)
        return float(np.sqrt(distances[0]))

    def is_ood(self, X: np.ndarray, threshold_sigma: float = 3.0) -> bool:
        return self.mahalanobis_distance(X) > threshold_sigma

    def sigma_distance(self, X: np.ndarray) -> float:
        return self.mahalanobis_distance(X)
