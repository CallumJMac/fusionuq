"""Calibrate ML potential UQ against experimental data using scale factor."""
from __future__ import annotations
import numpy as np


class ExperimentalCalibrator:
    """Learn recalibration from (prediction, std, truth) triples.

    Computes a scale factor via MLE: if residuals normalized by predicted std
    have empirical std > 1, our predicted stds are too small. Scale factor corrects this.
    """

    def __init__(self):
        self.scale_factor_: float | None = None

    def fit(self, pred_means: np.ndarray, pred_stds: np.ndarray, true_values: np.ndarray) -> "ExperimentalCalibrator":
        pred_means = np.asarray(pred_means)
        pred_stds = np.asarray(pred_stds)
        true_values = np.asarray(true_values)
        residuals = (true_values - pred_means) / (pred_stds + 1e-10)
        self.scale_factor_ = float(np.std(residuals))
        return self

    def transform(self, pred_stds: np.ndarray) -> np.ndarray:
        if self.scale_factor_ is None:
            raise RuntimeError("Call fit() before transform()")
        return np.asarray(pred_stds) * self.scale_factor_

    def fit_transform(self, pred_means, pred_stds, true_values) -> np.ndarray:
        return self.fit(pred_means, pred_stds, true_values).transform(pred_stds)

    def coverage_report(self, pred_means, pred_stds, true_values) -> dict:
        from fusionuq.calibration.coverage_checker import check_coverage
        cal_stds = self.transform(pred_stds)
        return {
            "coverage_before_95": check_coverage(pred_means, pred_stds, true_values, 0.95),
            "coverage_after_95": check_coverage(pred_means, cal_stds, true_values, 0.95),
            "scale_factor": self.scale_factor_,
            "n_calibration_points": len(pred_means),
        }
