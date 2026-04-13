"""Benchmark FusionUQ ensemble against coverage/MAE/RMSE metrics."""
from __future__ import annotations
import json
import numpy as np


def run_benchmark(
    ensemble,
    test_structures: list,
    true_energies: list[float],
    output_path: str | None = None,
) -> dict:
    """Run ensemble on test structures and compute UQ metrics."""
    if len(test_structures) == 0:
        raise ValueError("test_structures must not be empty")
    pred_means, pred_stds = [], []
    for atoms in test_structures:
        pred = ensemble.predict(atoms)
        pred_means.append(pred.energy_mean)
        pred_stds.append(pred.energy_std)
    pred_means = np.array(pred_means)
    pred_stds = np.array(pred_stds)
    true_arr = np.array(true_energies)
    from fusionuq.calibration.coverage_checker import check_coverage
    coverage = check_coverage(pred_means, pred_stds, true_arr, confidence=0.95)
    mae = float(np.mean(np.abs(pred_means - true_arr)))
    rmse = float(np.sqrt(np.mean((pred_means - true_arr) ** 2)))
    calibration_error = abs(coverage - 0.95)
    metrics = {
        "n_structures": len(test_structures),
        "coverage_95": coverage,
        "mae_eV_per_atom": mae,
        "rmse_eV_per_atom": rmse,
        "mean_predicted_std": float(pred_stds.mean()),
        "calibration_error_95": calibration_error,
    }
    if output_path:
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)
    return metrics
