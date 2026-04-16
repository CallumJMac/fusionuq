"""Model-size ensemble for epistemic uncertainty estimation.

Uses MACE-MP-0 at different model sizes (small, medium, large) as ensemble
members. Because each size corresponds to a different architecture with a
different number of parameters, their predictions genuinely differ — producing
non-zero variance that serves as a practical epistemic uncertainty estimate.
"""
from __future__ import annotations

import numpy as np
from ase import Atoms

from .mhc_ensemble import EnsemblePrediction


class ModelSizeEnsemble:
    """Ensemble of MACE-MP-0 models at varying sizes.

    Unlike the multi-head committee approach (which requires ``mace_mh``),
    this ensemble works today with any mace-torch >= 0.3 installation.

    Parameters
    ----------
    sizes : list[str]
        MACE-MP-0 model sizes to use as ensemble members.
        Valid values: ``"small"``, ``"medium"``, ``"large"``.
    device : str
        Torch device for the calculators (``"cpu"`` or ``"cuda"``).
    default_dtype : str
        Floating-point precision (``"float32"`` or ``"float64"``).
    """

    def __init__(
        self,
        sizes: list[str] | None = None,
        device: str = "cpu",
        default_dtype: str = "float64",
    ):
        self.sizes = sizes or ["small", "medium", "large"]
        self.device = device
        self.default_dtype = default_dtype
        self._calculators: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_calculator(self, size: str):
        """Lazy-load a MACE-MP-0 calculator for a given model size."""
        if size not in self._calculators:
            from mace.calculators import mace_mp

            calc = mace_mp(
                model=size,
                device=self.device,
                default_dtype=self.default_dtype,
            )
            self._calculators[size] = calc
        return self._calculators[size]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, atoms: Atoms) -> EnsemblePrediction:
        """Run all model sizes and return aggregated EnsemblePrediction.

        Args:
            atoms: ASE ``Atoms`` object to evaluate.

        Returns:
            ``EnsemblePrediction`` with per-size mean/std statistics.
        """
        energies: list[float] = []
        forces_list: list[np.ndarray] = []

        for size in self.sizes:
            calc = self._get_calculator(size)
            atoms_copy = atoms.copy()
            atoms_copy.calc = calc
            e = atoms_copy.get_potential_energy() / len(atoms_copy)
            f = atoms_copy.get_forces()
            energies.append(e)
            forces_list.append(f)

        energies_arr = np.array(energies)
        forces_arr = np.array(forces_list)  # shape: (n_sizes, n_atoms, 3)

        return EnsemblePrediction(
            energy_mean=float(energies_arr.mean()),
            energy_std=float(energies_arr.std()),
            forces_mean=forces_arr.mean(axis=0),
            forces_std=forces_arr.std(axis=0),
            n_heads=len(self.sizes),
            raw_energies=list(energies),
        )
