import numpy as np
from scipy import stats


def check_coverage(
    predicted_means: np.ndarray,
    predicted_stds: np.ndarray,
    true_values: np.ndarray,
    confidence: float = 0.95,
) -> float:
    """Compute empirical coverage: fraction of true values within predicted CI."""
    z = stats.norm.ppf((1 + confidence) / 2)
    predicted_stds = np.maximum(np.asarray(predicted_stds), 1e-10)
    lower = predicted_means - z * predicted_stds
    upper = predicted_means + z * predicted_stds
    in_interval = (true_values >= lower) & (true_values <= upper)
    return float(in_interval.mean())
