"""Plotting for smoothed high-frequency latent series and ragged-edge nowcasts."""

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from impulso.results import LatentSeriesResult


def plot_latent_series(
    result: "LatentSeriesResult",
    figsize: tuple[float, float] | None = None,
    prob: float = 0.89,
) -> Figure:
    """Plot smoothed base-frequency paths with HDI bands and observed markers.

    Args:
        result: `LatentSeriesResult` from `FittedMixedFrequencyVAR.latent_series`
            or `FittedMixedFrequencyVAR.nowcast`.
        figsize: Optional `(width, height)` in inches. Defaults to `(9, 2.4 * n_vars)`.
        prob: Credible-interval mass passed to `result.hdi()`.

    Returns:
        Matplotlib Figure with one panel per variable.
    """
    med = result.median()
    hdi = result.hdi(prob=prob)
    n_vars = len(result.var_names)
    if figsize is None:
        figsize = (9.0, max(2.6 * n_vars, 3.2))

    fig, axes = plt.subplots(n_vars, 1, figsize=figsize, sharex=True, squeeze=False)
    dates = med.index

    for i, name in enumerate(result.var_names):
        ax = axes[i, 0]
        ax.plot(dates, med[name].values, linewidth=1.4, label="posterior median")
        ax.fill_between(
            dates,
            hdi.lower[name].values,
            hdi.upper[name].values,
            alpha=0.25,
            label=f"{round(prob * 100)}% HDI",
        )
        if result.observed is not None:
            obs_col = result.observed[:, i]
            mask = np.isfinite(obs_col)
            if mask.any():
                ax.scatter(
                    dates[mask],
                    obs_col[mask],
                    s=14,
                    zorder=4,
                    label="observed",
                )
        ax.set_ylabel(name)
        if i == 0:
            ax.legend(loc="best", frameon=False)

    fig.tight_layout()
    return fig
