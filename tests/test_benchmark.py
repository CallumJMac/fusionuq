import json
import numpy as np
import pytest
import warnings
from unittest.mock import MagicMock, patch
from fusionuq.benchmark import run_benchmark
from fusionuq.models.mhc_ensemble import EnsemblePrediction


def make_mock_ensemble(energies: list[float], stds: list[float]):
    """Create a mock ensemble that returns predetermined predictions."""
    ensemble = MagicMock()
    preds = [
        EnsemblePrediction(
            energy_mean=e, energy_std=s,
            forces_mean=np.zeros((4, 3)),
            forces_std=np.zeros((4, 3)),
            n_heads=2,
        )
        for e, s in zip(energies, stds)
    ]
    ensemble.predict.side_effect = preds
    return ensemble


def test_run_benchmark_returns_all_keys():
    n = 10
    true_e = np.linspace(-10.5, -9.5, n)
    pred_e = true_e + np.random.default_rng(0).normal(0, 0.01, n)
    pred_s = np.abs(np.random.default_rng(1).normal(0.3, 0.05, n))
    mock_ensemble = make_mock_ensemble(pred_e.tolist(), pred_s.tolist())
    structures = [object()] * n  # dummy structures
    metrics = run_benchmark(mock_ensemble, structures, true_e.tolist())
    assert "n_structures" in metrics
    assert "coverage_95" in metrics
    assert "mae_eV_per_atom" in metrics
    assert "rmse_eV_per_atom" in metrics
    assert "mean_predicted_std" in metrics
    assert "calibration_error_95" in metrics
    assert metrics["n_structures"] == n


def test_run_benchmark_perfect_predictions():
    """With perfect predictions (mean == true), MAE and RMSE should be ~0."""
    n = 5
    true_e = [-10.0, -10.1, -10.2, -10.3, -10.4]
    pred_s = [0.3] * n
    mock_ensemble = make_mock_ensemble(true_e, pred_s)
    structures = [object()] * n
    metrics = run_benchmark(mock_ensemble, structures, true_e)
    assert metrics["mae_eV_per_atom"] < 1e-10
    assert metrics["rmse_eV_per_atom"] < 1e-10


def test_run_benchmark_saves_json(tmp_path):
    n = 5
    true_e = [-10.0] * n
    mock_ensemble = make_mock_ensemble(true_e, [0.3] * n)
    structures = [object()] * n
    path = str(tmp_path / "metrics.json")
    run_benchmark(mock_ensemble, structures, true_e, output_path=path)
    with open(path) as f:
        data = json.load(f)
    assert "coverage_95" in data


def test_run_benchmark_raises_on_empty_structures():
    with pytest.raises(ValueError, match="must not be empty"):
        run_benchmark(MagicMock(), [], [])


def test_calibration_plot_warns_on_zero_stds():
    from fusionuq.visualise.calibration_plot import plot_calibration
    means = np.array([-10.0, -10.1, -10.2])
    stds = np.zeros(3)
    trues = np.array([-10.0, -10.1, -10.2])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with patch("plotly.graph_objects.Figure.show"):
            plot_calibration(means, stds, trues, output_path=None)
        assert any(issubclass(warning.category, RuntimeWarning) for warning in w)
