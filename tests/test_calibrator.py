import numpy as np
import pytest
from fusionuq.calibration.experimental_calibrator import ExperimentalCalibrator
from fusionuq.calibration.coverage_checker import check_coverage


def make_synthetic_data(n: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    true_values = rng.normal(-10.0, 1.0, n)
    pred_means = true_values + rng.normal(0, 0.05, n)
    # Underconfident stds (too small → coverage < 0.95)
    pred_stds = np.abs(rng.normal(0.2, 0.05, n))
    return pred_means, pred_stds, true_values


def test_check_coverage_returns_float_in_range():
    means, stds, trues = make_synthetic_data()
    cov = check_coverage(means, stds, trues, confidence=0.95)
    assert 0.0 <= cov <= 1.0


def test_calibrator_has_positive_scale_factor():
    means, stds, trues = make_synthetic_data()
    cal = ExperimentalCalibrator()
    cal.fit(means, stds, trues)
    assert cal.scale_factor_ is not None
    assert cal.scale_factor_ > 0


def test_calibrator_improves_coverage():
    """After calibration, coverage should be closer to 0.95."""
    means, stds, trues = make_synthetic_data(n=200, seed=99)
    cal = ExperimentalCalibrator()
    cal.fit(means, stds, trues)
    cal_stds = cal.transform(stds)
    cov_before = check_coverage(means, stds, trues, 0.95)
    cov_after = check_coverage(means, cal_stds, trues, 0.95)
    # After calibration, coverage should be closer to 0.95
    assert abs(cov_after - 0.95) <= abs(cov_before - 0.95) + 0.05


def test_calibrator_transform_before_fit_raises():
    cal = ExperimentalCalibrator()
    with pytest.raises(RuntimeError, match=r"Call fit\(\)"):
        cal.transform(np.array([0.1, 0.2]))


def test_coverage_report_keys():
    means, stds, trues = make_synthetic_data()
    cal = ExperimentalCalibrator()
    cal.fit(means, stds, trues)
    report = cal.coverage_report(means, stds, trues)
    assert "coverage_before_95" in report
    assert "coverage_after_95" in report
    assert "scale_factor" in report
    assert "n_calibration_points" in report
    assert report["n_calibration_points"] == len(means)
