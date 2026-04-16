"""Unit tests for ModelSizeEnsemble and MHCEnsemble.is_active.

These tests are purely structural — no model download is required.
"""
import numpy as np
from unittest.mock import MagicMock, patch

from fusionuq.models.model_size_ensemble import ModelSizeEnsemble
from fusionuq.models.mhc_ensemble import MHCEnsemble


def test_model_size_ensemble_default_sizes():
    ensemble = ModelSizeEnsemble()
    assert ensemble.sizes == ["small", "medium", "large"]


def test_model_size_ensemble_custom_sizes():
    ensemble = ModelSizeEnsemble(sizes=["small", "large"])
    assert ensemble.sizes == ["small", "large"]


def test_model_size_predict_aggregates():
    """predict() should compute mean and std across model-size predictions."""
    from ase.build import bulk

    atoms = bulk("W", "bcc", a=3.165, cubic=True)

    def make_mock_calc(energy_per_atom: float):
        n = len(atoms)
        mock = MagicMock()
        mock.get_potential_energy.return_value = energy_per_atom * n
        mock.get_forces.return_value = np.zeros((n, 3))
        return mock

    ensemble = ModelSizeEnsemble(sizes=["small", "medium", "large"])

    calcs = {
        "small": make_mock_calc(-9.8),
        "medium": make_mock_calc(-10.0),
        "large": make_mock_calc(-10.2),
    }

    with patch.object(ensemble, "_get_calculator", side_effect=lambda s: calcs[s]):
        result = ensemble.predict(atoms)

    assert abs(result.energy_mean - (-10.0)) < 0.01
    assert result.energy_std > 0  # Different sizes -> non-zero std
    assert result.n_heads == 3
    assert len(result.raw_energies) == 3


def test_mhc_ensemble_is_active_false_on_fallback():
    """is_active should be False when mace_mh is not available."""
    ensemble = MHCEnsemble(heads=["head_a"])

    # Before any calculator load, is_active should be False (unknown = not active)
    assert ensemble.is_active is False

    # Simulate fallback by patching _get_calculator to set _mace_mh_available = False
    from ase.build import bulk

    atoms = bulk("W", "bcc", a=3.165, cubic=True)
    n = len(atoms)

    mock_calc = MagicMock()
    mock_calc.get_potential_energy.return_value = -10.0 * n
    mock_calc.get_forces.return_value = np.zeros((n, 3))

    # Directly set the fallback state and a calculator
    ensemble._mace_mh_available = False
    ensemble._calculators["head_a"] = mock_calc

    result = ensemble.predict(atoms)
    assert ensemble.is_active is False
    assert result.n_heads == 1
