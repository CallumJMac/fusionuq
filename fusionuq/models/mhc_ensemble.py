"""MACE multi-head committee (MHC) ensemble for epistemic uncertainty estimation.

Uses MACE-MH-1 heads (or falls back to standard mace_mp) to form a committee
of calculators. Variance across heads is treated as epistemic uncertainty.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from ase import Atoms


@dataclass
class EnsemblePrediction:
    """Aggregated result from a multi-head ensemble calculation."""

    energy_mean: float
    energy_std: float
    forces_mean: np.ndarray
    forces_std: np.ndarray
    n_heads: int
    epistemic_std: Optional[float] = None
    aleatoric_std: Optional[float] = None
    raw_energies: list[float] = field(default_factory=list)

    def confidence_interval_95(self) -> tuple[float, float]:
        """Return (lower, upper) 95% CI for energy."""
        margin = 1.96 * self.energy_std
        return (self.energy_mean - margin, self.energy_mean + margin)

    def is_ood(self, threshold_std: float = 0.5) -> bool:
        """Flag as OOD if std exceeds threshold (eV/atom)."""
        return self.energy_std > threshold_std

    def summary(self) -> str:
        ci_lo, ci_hi = self.confidence_interval_95()
        ood = " [OOD WARNING]" if self.is_ood() else ""
        return (
            f"Energy: {self.energy_mean:.4f} ± {self.energy_std:.4f} eV/atom "
            f"(95% CI: {ci_lo:.4f} – {ci_hi:.4f}){ood}"
        )


class MHCEnsemble:
    """Run MACE-MH-1 with multiple heads and aggregate as ensemble.

    When ``mace_mh`` is available (mace-torch >= future version), each head
    is a separate ASE calculator backed by a different training distribution.
    On mace-torch 0.3.x the function does not yet exist, so a single
    ``mace_mp`` calculator is used for every head slot (ensemble size = 1
    effective member; useful for API compatibility while waiting for the
    multi-head release).
    """

    def __init__(
        self,
        heads: list[str] | None = None,
        device: str = "cpu",
        default_dtype: str = "float64",
    ):
        self.heads = heads or ["omat_pbe", "omol", "mptraj"]
        self.device = device
        self.default_dtype = default_dtype
        self._calculators: dict[str, object] = {}
        self._mace_mh_available: bool | None = None  # None = not yet checked

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_calculator(self, head: str):
        """Lazy-load calculator for a given head.

        Tries ``mace_mh`` first (MACE-MH-1 multi-head API); falls back to
        ``mace_mp`` with model="medium" if ``mace_mh`` is not available or
        does not accept a ``head`` parameter.
        """
        if head not in self._calculators:
            try:
                from mace.calculators import mace_mh  # type: ignore[attr-defined]

                calc = mace_mh(
                    model="mace-mh-1",
                    head=head,
                    device=self.device,
                    default_dtype=self.default_dtype,
                )
                self._mace_mh_available = True
            except (ImportError, TypeError):
                # mace_mh not available in this mace-torch version — fall back
                # to standard mace_mp (no head-specific UQ, but API-compatible)
                self._mace_mh_available = False
                warnings.warn(
                    "MACE-MH-1 not available. All heads return identical "
                    "predictions — ensemble UQ is inactive. Consider using "
                    "ModelSizeEnsemble as an alternative.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                from mace.calculators import mace_mp

                calc = mace_mp(
                    model="medium",
                    device=self.device,
                    default_dtype=self.default_dtype,
                )
            self._calculators[head] = calc
        return self._calculators[head]

    @property
    def is_active(self) -> bool:
        """Return True only if mace_mh was successfully imported.

        Returns False when the fallback to mace_mp is in effect (meaning all
        heads produce identical predictions and UQ is a no-op). Returns False
        before any calculator has been loaded (since mace_mh availability is
        unknown until the first ``_get_calculator`` call).
        """
        return self._mace_mh_available is True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, atoms: Atoms) -> EnsemblePrediction:
        """Run all heads and return aggregated EnsemblePrediction.

        Args:
            atoms: ASE ``Atoms`` object to evaluate.

        Returns:
            ``EnsemblePrediction`` with per-head mean/std statistics.
        """
        energies: list[float] = []
        forces_list: list[np.ndarray] = []

        for head in self.heads:
            calc = self._get_calculator(head)
            atoms_copy = atoms.copy()
            atoms_copy.calc = calc
            e = atoms_copy.get_potential_energy() / len(atoms_copy)
            f = atoms_copy.get_forces()
            energies.append(e)
            forces_list.append(f)

        energies_arr = np.array(energies)
        forces_arr = np.array(forces_list)  # shape: (n_heads, n_atoms, 3)

        return EnsemblePrediction(
            energy_mean=float(energies_arr.mean()),
            energy_std=float(energies_arr.std()),
            forces_mean=forces_arr.mean(axis=0),
            forces_std=forces_arr.std(axis=0),
            n_heads=len(self.heads),
            raw_energies=list(energies),
        )
