"""FusionUQ models — ensemble wrappers for MLIP uncertainty quantification."""

from .mhc_ensemble import EnsemblePrediction, MHCEnsemble

__all__ = ["EnsemblePrediction", "MHCEnsemble"]
