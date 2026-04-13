"""Unit tests for EnsemblePrediction and MHCEnsemble.

These tests are purely structural — no model download is required.
"""
import pytest
import numpy as np
from fusionuq.models.mhc_ensemble import EnsemblePrediction, MHCEnsemble


def test_ensemble_prediction_confidence_interval():
    pred = EnsemblePrediction(
        energy_mean=-10.0,
        energy_std=0.5,
        forces_mean=np.zeros((16, 3)),
        forces_std=np.zeros((16, 3)),
        n_heads=3,
    )
    ci_lo, ci_hi = pred.confidence_interval_95()
    assert abs(ci_hi - ci_lo - 2 * 1.96 * 0.5) < 0.01
    assert ci_lo < pred.energy_mean < ci_hi


def test_ensemble_prediction_ood_flag():
    """is_ood() should flag when std exceeds threshold."""
    pred_ok = EnsemblePrediction(
        energy_mean=-10.0, energy_std=0.1,
        forces_mean=np.zeros((4, 3)), forces_std=np.zeros((4, 3)), n_heads=2
    )
    pred_ood = EnsemblePrediction(
        energy_mean=-10.0, energy_std=1.0,
        forces_mean=np.zeros((4, 3)), forces_std=np.zeros((4, 3)), n_heads=2
    )
    assert not pred_ok.is_ood(threshold_std=0.5)
    assert pred_ood.is_ood(threshold_std=0.5)


def test_ensemble_prediction_summary_contains_energy():
    pred = EnsemblePrediction(
        energy_mean=-10.0, energy_std=0.2,
        forces_mean=np.zeros((4, 3)), forces_std=np.zeros((4, 3)), n_heads=3
    )
    s = pred.summary()
    assert "Energy:" in s
    assert "-10.0000" in s
    assert "95% CI" in s


def test_ensemble_prediction_ood_warning_in_summary():
    pred = EnsemblePrediction(
        energy_mean=-10.0, energy_std=2.0,
        forces_mean=np.zeros((4, 3)), forces_std=np.zeros((4, 3)), n_heads=2
    )
    assert "[OOD WARNING]" in pred.summary()


def test_ensemble_prediction_no_ood_warning_when_low_std():
    pred = EnsemblePrediction(
        energy_mean=-10.0, energy_std=0.1,
        forces_mean=np.zeros((4, 3)), forces_std=np.zeros((4, 3)), n_heads=2
    )
    assert "[OOD WARNING]" not in pred.summary()


def test_mhc_ensemble_default_heads():
    ensemble = MHCEnsemble()
    assert len(ensemble.heads) >= 1
    assert "omat_pbe" in ensemble.heads or "mptraj" in ensemble.heads


def test_mhc_ensemble_custom_heads():
    ensemble = MHCEnsemble(heads=["omat_pbe"])
    assert ensemble.heads == ["omat_pbe"]


def test_predict_aggregates_heads_correctly():
    """predict() should compute mean and std across head predictions."""
    from unittest.mock import MagicMock, patch
    from ase.build import bulk

    atoms = bulk("W", "bcc", a=3.165, cubic=True)

    # Create mock calculators that return different energies for each head
    def make_mock_calc(energy_per_atom: float):
        n = len(atoms)
        mock = MagicMock()
        # get_potential_energy returns total energy (per atom * n_atoms)
        mock.get_potential_energy.return_value = energy_per_atom * n
        mock.get_forces.return_value = np.zeros((n, 3))
        return mock

    ensemble = MHCEnsemble(heads=["head_a", "head_b", "head_c"])

    calcs = {
        "head_a": make_mock_calc(-10.0),
        "head_b": make_mock_calc(-10.2),
        "head_c": make_mock_calc(-9.8),
    }

    with patch.object(ensemble, "_get_calculator", side_effect=lambda h: calcs[h]):
        result = ensemble.predict(atoms)

    assert abs(result.energy_mean - (-10.0)) < 0.01
    assert result.energy_std > 0  # Different head energies → non-zero std
    assert result.n_heads == 3
    assert len(result.raw_energies) == 3
