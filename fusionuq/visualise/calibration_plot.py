"""Reliability diagram: predicted quantile vs empirical coverage."""
from __future__ import annotations
import numpy as np


def plot_calibration(
    pred_means: np.ndarray,
    pred_stds: np.ndarray,
    true_values: np.ndarray,
    title: str = "Calibration Reliability Diagram",
    output_path: str | None = None,
):
    """Plot predicted quantile (x) vs empirical coverage (y). Perfect = diagonal."""
    import plotly.graph_objects as go
    from scipy import stats
    import warnings

    pred_stds = np.asarray(pred_stds)
    if np.all(pred_stds == 0):
        warnings.warn(
            "All pred_stds are zero; calibration plot will be degenerate.",
            RuntimeWarning,
            stacklevel=2,
        )

    confidence_levels = np.linspace(0.05, 0.99, 30)
    empirical_coverages = []
    for conf in confidence_levels:
        z = stats.norm.ppf((1 + conf) / 2)
        lower = pred_means - z * pred_stds
        upper = pred_means + z * pred_stds
        emp = float(np.mean((true_values >= lower) & (true_values <= upper)))
        empirical_coverages.append(emp)

    fig = go.Figure()
    fig.add_scatter(
        x=confidence_levels.tolist(), y=empirical_coverages,
        mode="lines+markers", name="Model", line={"color": "#00d4ff"},
    )
    fig.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        name="Perfect calibration", line={"dash": "dash", "color": "gray"},
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted confidence level",
        yaxis_title="Empirical coverage",
        template="plotly_dark",
    )
    if output_path:
        fig.write_html(output_path)
    else:
        fig.show()
    return fig
