"""IRF plotting."""

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

if TYPE_CHECKING:
    from impulso.results import IRFResult


def plot_irf(
    result: "IRFResult",
    variables: list[str] | None = None,
    figsize: tuple[float, float] = (9, 6),
) -> Figure:
    """Plot impulse response functions with credible bands.

    Args:
        result: IRFResult from IdentifiedVAR.impulse_response().
        variables: Optional subset of response variables to plot.
        figsize: Figure size.

    Returns:
        Matplotlib Figure.
    """
    med = result.median()
    hdi = result.hdi()
    var_names = variables or result.var_names
    shock_names = result.shock_names

    fig, axes = plt.subplots(len(var_names), len(shock_names), figsize=figsize, squeeze=False)
    title = "Cumulative Impulse Response Functions" if result.cumulative else "Impulse Response Functions"
    fig.suptitle(title)

    horizons = range(result.horizon + 1)
    for i, resp in enumerate(var_names):
        for j, shock in enumerate(shock_names):
            ax = axes[i][j]
            ax.set_title(f"{shock} -> {resp}", fontsize=9)
            ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
            ax.plot(horizons, med[(resp, shock)].values)
            ax.fill_between(
                horizons,
                hdi.lower[(resp, shock)].values,
                hdi.upper[(resp, shock)].values,
                alpha=0.3,
            )

    fig.tight_layout()
    return fig
