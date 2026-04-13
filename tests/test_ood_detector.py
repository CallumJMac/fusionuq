import numpy as np
import pytest
from fusionuq.uncertainty.ood_detector import OODDetector


def test_ood_detector_flags_distant_point():
    training_X = np.array([[float(i), float(j)] for i in range(5) for j in range(5)])
    detector = OODDetector()
    detector.fit(training_X)
    far_point = np.array([[100.0, 100.0]])
    assert detector.is_ood(far_point, threshold_sigma=3.0)


def test_ood_detector_does_not_flag_nearby_point():
    training_X = np.array([[float(i), float(j)] for i in range(5) for j in range(5)])
    detector = OODDetector()
    detector.fit(training_X)
    near_point = np.array([[2.0, 2.0]])
    assert not detector.is_ood(near_point, threshold_sigma=3.0)


def test_ood_detector_returns_nonneg_distance():
    training_X = np.random.default_rng(42).standard_normal((50, 3))
    detector = OODDetector()
    detector.fit(training_X)
    dist = detector.mahalanobis_distance(np.array([[0.0, 0.0, 0.0]]))
    assert dist >= 0


def test_ood_detector_raises_before_fit():
    detector = OODDetector()
    with pytest.raises(RuntimeError, match="Call fit()"):
        detector.mahalanobis_distance(np.array([[1.0, 2.0]]))


def test_ood_detector_raises_for_multi_row_input():
    training_X = np.random.default_rng(0).standard_normal((20, 2))
    detector = OODDetector()
    detector.fit(training_X)
    with pytest.raises(ValueError, match="single sample"):
        detector.mahalanobis_distance(np.array([[1.0, 2.0], [3.0, 4.0]]))
