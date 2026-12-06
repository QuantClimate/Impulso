# ---
# jupyter:
#   jupytext:
#     default_lexer: python
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # The Minnesota Prior, From Scratch

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

# Smoke-render flag: IMPULSO_DOCS_CI=1 shrinks MCMC for fast CI builds.
ci = os.environ.get("IMPULSO_DOCS_CI") == "1"

# %% [markdown]
# Every Bayesian **vector autoregression** (VAR) in Impulso uses `prior="minnesota"` by
# default. A VAR predicts each time series linearly from past values of every series in the
# system; the Minnesota prior shrinks those lag coefficients towards a random-walk benchmark
# using three hyperparameters (`tightness`, `decay`, and `cross_shrinkage`) plus automatic
# cross-variable scaling. For a concise reference, see the
# [Minnesota prior explanation](../explanation/minnesota-prior.md).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import VAR, MinnesotaPrior, VARData
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## The problem: a VAR runs out of data fast
#
# A VAR with $n$ variables and $p$ lags has $n^2 p$ slope coefficients plus $n$ intercepts.
# Because this count grows quadratically in $n$, adding a sixth variable to a 5-variable
# VAR(4) raises the slope count from 100 to 144 (an extra 44 parameters), whereas a sample of
# length $T$ supplies $nT$ observations, growing linearly in $n$.
#
# {numref}`minnesota-parameter-count` compares both counts for a 200-quarter (50-year) sample,
# near the upper limit of post-war macroeconomic series.

# %% mystnb={"figure": {"caption": "Free VAR coefficients ($n^2 p + n$) against available observations ($nT$) for $T = 200$. Coefficient counts grow quadratically in $n$, whereas observations grow linearly.", "name": "minnesota-parameter-count"}, "image": {"alt": "Log-scale line chart: VAR coefficient counts grow quadratically with the number of variables while available observations grow linearly."}} tags=["remove-input"]
n_grid = np.arange(2, 13)
T_ref = 200

fig, ax = plt.subplots(figsize=(7, 4))
for p, style in zip([1, 2, 4, 8], ["-", "--", "-.", ":"], strict=True):
    ax.plot(
        n_grid,
        n_grid**2 * p + n_grid,
        style,
        color=plotting.COLORS.oxblood,
        label=f"coefficients, $p={p}$",
    )
ax.plot(
    n_grid,
    n_grid * T_ref,
    color=plotting.COLORS.body,
    linewidth=2,
    label=f"data points ($nT$, $T={T_ref}$)",
)
ax.set_yscale("log")
ax.set_xlabel("number of variables $n$")
ax.set_ylabel("count (log scale)")
plotting.serif_title("Parameters grow quadratically, data does not", ax)
_ = plotting.legend_right(ax)

# %% [markdown]
# An 8-variable VAR(8) contains 520 coefficients against 1,600 observations (3.1 observations
# per parameter). Ordinary least squares (OLS) overfits that sample, inflating sampling
# variance and often producing explosive dynamics. {cite:t}`sims1980` flagged this *curse of
# dimensionality* when introducing VARs to macroeconomics, and {cite:t}`doan1984` and
# {cite:t}`litterman1986` (at the Federal Reserve Bank of Minneapolis and the University of
# Minnesota) countered it with a shrinkage prior.
#
# ## The idea: start from a random walk
#
# Impulso estimates the reduced-form VAR
#
# $$
# y_t = c + \sum_{l=1}^{p} A_l\, y_{t-l} + u_t,
# \qquad u_t \sim \mathcal{N}(0, \Sigma)
# $$ (eq-minnesota-var)
#
# where $y_t \in \mathbb{R}^n$, $c \in \mathbb{R}^n$ is the intercept vector, each $A_l$ is an
# $n \times n$ lag matrix, and $u_t$ is a Gaussian innovation with covariance $\Sigma$.
# Stacking the lag matrices side by side forms the coefficient matrix Impulso samples,
#
# $$
# B = \begin{bmatrix} A_1 & A_2 & \cdots & A_p \end{bmatrix} \in \mathbb{R}^{n \times np},
# $$ (eq-minnesota-stack)
#
# with $\beta_{ij}^{(l)}$ denoting row $i$, column $j$ of $A_l$: the effect of variable $j$ at
# lag $l$ on variable $i$.
#
# The Minnesota prior places an independent normal distribution on each entry:
#
# $$
# \beta_{ij}^{(l)} \sim \mathcal{N}\!\left( m_{ij}^{(l)},\; \big(s_{ij}^{(l)}\big)^2 \right).
# $$ (eq-minnesota-normal)
#
# The mean $m_{ij}^{(l)}$ sets a baseline guess, and the standard deviation $s_{ij}^{(l)}$
# sets how tightly the prior pulls estimates towards it.
#
# ### The mean: each series is a random walk
#
# The baseline guess treats every variable as an independent random walk, with zero predictive
# power across variables or beyond lag 1:
#
# $$
# m_{ij}^{(l)} =
# \begin{cases}
# 1 & \text{if } i = j \text{ and } l = 1, \\
# 0 & \text{otherwise.}
# \end{cases}
# $$ (eq-minnesota-mean)
#
# Thus $A_1$ has ones on its diagonal and zeros off it, while every higher lag matrix
# $A_2, \dots, A_p$ has prior mean zero. Macroeconomic levels (output, prices, and employment)
# behave close to unit-root processes ($y_{i,t} = y_{i,t-1} + u_{i,t}$, where shocks persist
# permanently rather than reverting to a fixed mean), making a random walk a strong
# short-horizon forecast benchmark. Shrinking towards independent random walks also suppresses
# spurious cross-variable dynamics unless the data support them.
#
# :::{admonition} Working with growth rates or anomalies?
# :class: note
# The random-walk mean applies to series in *levels*. For differenced, demeaned, or
# standardised series (inflation, GDP growth, or temperature anomalies), a prior mean of 1 on
# the own first lag assumes too much persistence; the appropriate centre lies near 0.
# `MinnesotaPrior` still runs, but its shrinkage target pulls estimates towards unit-root
# persistence. Write a zero-mean custom prior instead (see
# [Writing a Custom Prior](../how-to/custom-priors.md)).
# :::
#
# ### The standard deviation: four factors
#
# The prior standard deviation governs how far the data can pull estimates away from the
# random-walk centre:
#
# $$
# s_{ij}^{(l)} = \underbrace{\lambda}_{\text{tightness}} \times
# \underbrace{d(l)}_{\text{lag decay}} \times
# \underbrace{\begin{cases} 1 & i = j \\ \kappa & i \neq j \end{cases}}_{\text{cross shrinkage}} \times
# \underbrace{\frac{\sigma_i}{\sigma_j}}_{\text{cross-variable scale}},
# \qquad
# d(l) = \begin{cases} 1/l & \texttt{"harmonic"} \\ 1/l^{2} & \texttt{"geometric"}. \end{cases}
# $$ (eq-minnesota-sd)
#
# Each factor encodes one assumption:
#
# | Factor | Argument | Default | Assumption |
# |--------|----------|---------|------------|
# | $\lambda$ | `tightness` | `0.1` | Overall distance any coefficient may move from its prior mean. As $\lambda \to 0$, the model collapses to a random walk; as $\lambda \to \infty$, it recovers OLS. |
# | $d(l)$ | `decay` | `"harmonic"` | Distant lags carry less weight than recent lags and shrink more tightly towards zero. |
# | $\kappa$ | `cross_shrinkage` | `0.5` | A variable's own past predicts it better than other variables' histories. Setting $\kappa = 0$ eliminates cross-variable dynamics; $\kappa = 1$ weights own and cross lags equally. |
# | $\sigma_i / \sigma_j$ | `sigma` (keyword argument to `build_priors`) | `ar1_residual_sd(data.endog)` | Rescales each cross-lag prior to match the units of variables $i$ and $j$. Equals 1 on own lags ($i = j$) and stays active in every fit. |
#
# `MinnesotaPrior.build_priors(n_vars, n_lags, sigma=...)` evaluates {eq}`eq-minnesota-mean`
# and {eq}`eq-minnesota-sd` into `B_mu` and `B_sigma`, which `VAR.fit` passes to PyMC as the
# normal prior on `B`. The keyword-only `sigma` vector holds each variable's AR(1) residual
# standard deviation (from regressing each series on its own first lag), which `VAR.fit`
# computes automatically via `ar1_residual_sd(data.endog)`.
#
# To isolate `tightness`, `decay`, and `cross_shrinkage`, later direct `build_priors` calls
# (outside the next scale comparison) pass `sigma=np.ones(n_vars)`, fixing
# $\sigma_i / \sigma_j = 1$.

# %%
prior = MinnesotaPrior()  # tightness=0.1, decay="harmonic", cross_shrinkage=0.5
params = prior.build_priors(n_vars=3, n_lags=4, sigma=np.ones(3))
{k: v.shape for k, v in params.items()}

# %% [markdown]
# ### The cross-variable scale in practice
#
# Passing `sigma=np.ones(3)` fixes every ratio $\sigma_i / \sigma_j$ at 1. When variable
# scales differ (here variable 1 has 50 times the residual standard deviation of variable 0),
# cross-lag prior standard deviations rescale while own-lag entries stay unchanged, following
# {eq}`eq-minnesota-sd`.

# %%
sigma_flat = np.array([1.0, 1.0])
sigma_hetero = np.array([1.0, 50.0])  # variable 1 is 50x the scale of variable 0

flat_sd = MinnesotaPrior().build_priors(n_vars=2, n_lags=1, sigma=sigma_flat)["B_sigma"]
hetero_sd = MinnesotaPrior().build_priors(n_vars=2, n_lags=1, sigma=sigma_hetero)["B_sigma"]

pd.DataFrame(
    {
        "coefficient": ["own: (0,0)", "cross: (0,1)", "cross: (1,0)", "own: (1,1)"],
        "sd, sigma=[1, 1]": [flat_sd[0, 0], flat_sd[0, 1], flat_sd[1, 0], flat_sd[1, 1]],
        "sd, sigma=[1, 50]": [hetero_sd[0, 0], hetero_sd[0, 1], hetero_sd[1, 0], hetero_sd[1, 1]],
    }
).set_index("coefficient").round(4)

# %% [markdown]
# Both own-lag standard deviations remain 0.1 because $\sigma_i / \sigma_j = 1$ whenever
# $i = j$. The cross-lag standard deviations move in opposite directions from their equal-scale
# value of 0.05: coefficient $(0, 1)$, mapping a one-unit move in large-scale variable 1 onto
# small-scale variable 0, shrinks 50-fold to 0.001 ($\sigma_0 / \sigma_1 = 1/50$), whereas
# coefficient $(1, 0)$ widens 50-fold to 2.5 ($\sigma_1 / \sigma_0 = 50$). Equal cross-lag
# priors of 0.05 apply only when both series share the same units.

# %% [markdown]
# ## Seeing the prior
#
# {numref}`minnesota-heatmaps` plots `B_mu` and `B_sigma` ($3 \times 12$) for a 3-variable
# VAR(4). Rows correspond to equations (`gdp`, `infl`, and `rate`); columns list the 12
# regressors in lag-major order: all three variables at lag 1, then lag 2, through lag 4.

# %% mystnb={"figure": {"caption": "Default Minnesota prior arrays for a 3-variable VAR(4) with unit scale (`sigma=np.ones(3)`). Left: prior means, equal to 1 on own first lags and 0 elsewhere. Right: prior standard deviations, largest on own first lags (0.10) and smallest on lag-4 cross terms (0.0125).", "name": "minnesota-heatmaps"}, "image": {"alt": "Two heatmaps of the Minnesota prior arrays: means are 1 on own first lags and 0 elsewhere; standard deviations decline with lag order and cross-variable terms."}} tags=["remove-input"]
names = ["gdp", "infl", "rate"]
col_labels = [f"{names[c % 3]}\nL{c // 3 + 1}" for c in range(12)]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
for ax, key, title, cmap in [
    (axes[0], "B_mu", r"Prior mean $m_{ij}^{(l)}$", "RdBu_r"),
    (axes[1], "B_sigma", r"Prior standard deviation $s_{ij}^{(l)}$", "magma"),
]:
    arr = params[key]
    vmax = np.abs(arr).max()
    im = ax.imshow(arr, cmap=cmap, vmin=-vmax if key == "B_mu" else 0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12), col_labels, fontsize=6)
    ax.set_yticks(range(3), names, fontsize=8)
    plotting.serif_title(title, ax, fontsize=10)
    ax.set_ylabel("equation")
    for i in range(3):
        for j in range(12):
            r, g, b, _ = im.cmap(im.norm(arr[i, j]))
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(
                j,
                i,
                f"{arr[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color=plotting.COLORS.paper if luminance < 0.5 else plotting.COLORS.ink,
            )
    fig.colorbar(im, ax=ax, fraction=0.025)

# %% [markdown]
# The left panel encodes the random-walk centre (1 on own first lags, 0 elsewhere), and the
# right panel governs shrinkage. Even on own first lags, the largest prior standard deviation
# is 0.10, so the data must move every coefficient away from its prior centre. By lag 4, the
# standard deviation drops to 0.025 on own lags and 0.0125 on cross lags, pinning distant
# effects near zero.
#
# ### How fast the lags die out
#
# The `decay` argument sets that rate of decline ({numref}`minnesota-decay`). Harmonic decay
# ($1/l$) leaves room for seasonal or multi-quarter dynamics, whereas geometric decay ($1/l^2$)
# compresses lags beyond 2 close to zero: at lag 8, harmonic decay yields an own-lag standard
# deviation of 0.0125, 8 times wider than geometric decay's 0.0016.

# %% mystnb={"figure": {"caption": "Prior standard deviation by lag for an 8-lag VAR at $\\lambda = 0.1$ and $\\kappa = 0.5$. Geometric decay ($1/l^2$) shrinks the own-lag standard deviation to 0.011 by lag 3 and 0.0016 by lag 8; harmonic decay ($1/l$) stays 8 times wider at lag 8 (0.0125).", "name": "minnesota-decay"}, "image": {"alt": "Log-scale plot of prior standard deviation by lag: geometric decay shrinks the own-lag standard deviation to 0.011 by lag 3 and 0.0016 by lag 8, whereas harmonic decay stays 8 times wider at lag 8."}} tags=["remove-input"]
lags = np.arange(1, 9)
fig, ax = plt.subplots(figsize=(6.5, 4))
for decay, style in [("harmonic", "-"), ("geometric", "--")]:
    sd = MinnesotaPrior(decay=decay).build_priors(n_vars=3, n_lags=8, sigma=np.ones(3))["B_sigma"]
    own = sd[0, (lags - 1) * 3 + 0]  # equation 0, own variable, each lag
    cross = sd[0, (lags - 1) * 3 + 1]  # equation 0, another variable, each lag
    ax.plot(
        lags,
        own,
        style,
        marker="o",
        color=plotting.COLORS.oxblood,
        label=f"own lags, {decay}",
    )
    ax.plot(
        lags,
        cross,
        style,
        marker="s",
        color=plotting.COLORS.muted,
        label=f"cross lags, {decay}",
    )
ax.set_yscale("log")
ax.set_xlabel("lag $l$")
ax.set_ylabel(r"prior standard deviation $s_{ij}^{(l)}$ (log scale)")
plotting.serif_title(r"Lag decay at $\lambda = 0.1$, $\kappa = 0.5$", ax)
_ = plotting.legend_right(ax)

# %% [markdown]
# The constant vertical gap between the own-lag and cross-lag curves on the log scale is the
# cross-shrinkage factor $\kappa = 0.5$. Setting `cross_shrinkage=1e-3` collapses the cross-lag
# curves towards zero, reducing the VAR to $n$ nearly independent univariate autoregressions.
# That specification works as a forecasting benchmark, yet prevents structural analysis
# (tracing how a shock to one variable transmits to others) by suppressing cross-variable
# links.
#
# ### What the prior looks like as a distribution
#
# {numref}`minnesota-densities` plots these priors as probability densities for two first-lag
# coefficients before any data enter the likelihood.

# %% mystnb={"figure": {"caption": "Prior densities on two first-lag coefficients across three tightness settings. Left: own first-lag coefficient, centred at 1. Right: cross-variable first-lag coefficient, centred at 0 and scaled by $\\kappa = 0.5$. Vertical scales differ across panels; compare horizontal widths.", "name": "minnesota-densities"}, "image": {"alt": "Prior density curves for an own first-lag and a cross first-lag coefficient at three tightness settings: smaller tightness yields narrower distributions."}} tags=["remove-input"]
grid = np.linspace(-1.0, 2.0, 800)


def normal_pdf(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for lam, colour in zip([0.05, 0.1, 0.5], plotting.palette(3), strict=True):
    sd = MinnesotaPrior(tightness=lam).build_priors(n_vars=3, n_lags=4, sigma=np.ones(3))["B_sigma"]
    axes[0].plot(grid, normal_pdf(grid, 1.0, sd[0, 0]), color=colour, label=rf"$\lambda = {lam}$")
    axes[1].plot(grid, normal_pdf(grid, 0.0, sd[0, 1]), color=colour, label=rf"$\lambda = {lam}$")
axes[0].axvline(1.0, color=plotting.COLORS.hairline, linestyle=":", linewidth=1)
axes[1].axvline(0.0, color=plotting.COLORS.hairline, linestyle=":", linewidth=1)
plotting.serif_title(r"own first lag $\beta_{ii}^{(1)}$ (prior mean 1)", axes[0], fontsize=10)
plotting.serif_title(r"cross first lag $\beta_{ij}^{(1)}$ (prior mean 0)", axes[1], fontsize=10)
for ax in axes:
    ax.set_xlabel("coefficient value")
    ax.legend()
    ax.set_ylabel("prior density")
# Panels use independent vertical scales; compare the widths, not the heights.

# %% [markdown]
# At $\lambda = 0.05$, 95% of prior mass on the own first lag lies within $[0.90, 1.10]$ (and
# 99.7% within $[0.85, 1.15]$). At $\lambda = 0.5$, the 95% prior interval widens to $[0, 2]$,
# imposing little constraint on the data.
#
# ## What the prior believes about the *world*
#
# Marginal densities on single coefficients are hard to judge in isolation. To see the dynamics
# they imply, draw $B$ from the prior and simulate the system forward. This **prior predictive
# check** requires neither data nor an MCMC sampler.
#
# The key diagnostic is the **spectral radius**: the largest eigenvalue modulus of the VAR's
# **companion matrix** (the $np \times np$ block matrix rewriting a $p$-lag VAR as a 1-lag
# system). Below 1, shocks decay and the system is stationary; above 1, shocks compound and
# paths explode. Below, we draw 400 matrices for a 3-variable VAR(4) at
# $\lambda \in \{0.05, 0.2, 1.0\}$ and compute each draw's spectral radius.

# %%
def companion_matrix(B: np.ndarray, n_vars: int, n_lags: int) -> np.ndarray:
    """Companion form of a VAR coefficient matrix stacked as [A_1 ... A_p]."""
    dim = n_vars * n_lags
    companion = np.zeros((dim, dim))
    companion[:n_vars] = B
    companion[n_vars:, : dim - n_vars] = np.eye(dim - n_vars)
    return companion


def spectral_radius(B: np.ndarray, n_vars: int, n_lags: int) -> float:
    """Largest eigenvalue modulus; < 1 means the VAR is stable."""
    return float(np.abs(np.linalg.eigvals(companion_matrix(B, n_vars, n_lags))).max())


def simulate(B: np.ndarray, n_vars: int, n_lags: int, steps: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate a path from a VAR with unit-variance shocks, starting from zero."""
    y = np.zeros((steps + n_lags, n_vars))
    for t in range(n_lags, steps + n_lags):
        x = np.concatenate([y[t - l] for l in range(1, n_lags + 1)])
        y[t] = B @ x + rng.standard_normal(n_vars)
    return y[n_lags:]


# %%
N_VARS, N_LAGS, N_DRAWS = 3, 4, 400
rng = np.random.default_rng(0)
lambdas = [0.05, 0.2, 1.0]

prior_draws = {}
for lam in lambdas:
    pp = MinnesotaPrior(tightness=lam).build_priors(n_vars=N_VARS, n_lags=N_LAGS, sigma=np.ones(N_VARS))
    B_draws = rng.normal(pp["B_mu"], pp["B_sigma"], size=(N_DRAWS, *pp["B_mu"].shape))
    radii = np.array([spectral_radius(B, N_VARS, N_LAGS) for B in B_draws])
    prior_draws[lam] = (B_draws, radii)

pd.DataFrame(
    {
        "tightness": lambdas,
        "median radius": [np.median(prior_draws[lam][1]).round(2) for lam in lambdas],
        "90th pct radius": [np.quantile(prior_draws[lam][1], 0.9).round(2) for lam in lambdas],
        "share above 1.1": [(prior_draws[lam][1] > 1.1).mean().round(2) for lam in lambdas],
    }
).set_index("tightness")

# %% [markdown]
# At every tightness setting, the median spectral radius exceeds 1 because the prior mean
# {eq}`eq-minnesota-mean` has spectral radius 1, placing the prior on the unit-root boundary
# rather than inside the strictly stationary region.
#
# Because the maximum of three perturbed unit eigenvalues is biased upward, 89% of draws at
# $\lambda = 0.05$ exceed 1.0; what matters is how far above 1 they land. At $\lambda = 0.05$,
# only 13% of draws (53 of 400) exceed radius 1.10, producing near-unit-root dynamics that
# resemble macroeconomic levels. At $\lambda = 1.0$, 95% exceed 1.10 and the median radius
# reaches 1.91, so shocks nearly double each period. {numref}`minnesota-prior-predictive`
# simulates 15 paths from each prior.

# %% mystnb={"figure": {"caption": "Prior predictive paths for the first variable of a 3-variable VAR(4), showing 15 draws of 120 periods per panel. Dark red curves come from draws with spectral radius below 1.1; grey curves come from draws above 1.1, which exit the $[-40, 40]$ vertical window (all 15 draws exit within 20 periods at $\\lambda = 1.0$).", "name": "minnesota-prior-predictive"}, "image": {"alt": "Simulated prior predictive paths across three tightness settings: tight shrinkage yields persistent wandering series, whereas loose shrinkage produces explosive paths that exit the frame within 20 periods."}} tags=["remove-input"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
sim_rng = np.random.default_rng(7)
for ax, lam in zip(axes, lambdas, strict=True):
    B_draws, radii = prior_draws[lam]
    for k in range(15):
        path = simulate(B_draws[k], N_VARS, N_LAGS, steps=120, rng=sim_rng)
        calm = radii[k] < 1.1
        ax.plot(
            path[:, 0],
            linewidth=0.9,
            color=plotting.COLORS.oxblood if calm else plotting.COLORS.muted,
            alpha=0.85 if calm else 0.6,
        )
    ax.set_ylim(-40, 40)
    ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.8)
    plotting.serif_title(
        rf"$\lambda = {lam}$ — {(radii > 1.1).mean():.0%} of draws above radius 1.1",
        ax,
        fontsize=9,
    )
    ax.set_xlabel("period")
_ = axes[0].set_ylabel("simulated $y_{1,t}$")

# %% [markdown]
# Simulated trajectories show that shrinkage is a substantive prior assumption. A loose prior
# ($\lambda = 1.0$) places 95% of its probability mass on explosive economies, forcing the
# likelihood to spend finite sample information pulling estimates back towards stability.
# Tightening $\lambda$ concentrates prior mass on the persistent, wandering trajectories seen
# in macroeconomic levels.
#
# ## What the prior does to the posterior
#
# Prior predictive plausibility alone cannot choose $\lambda$: an arbitrarily small $\lambda$
# returns the random walk regardless of the data. Choosing $\lambda$ balances bias against
# variance.
#
# To measure that trade-off, we simulate a persistent 3-variable VAR(1) (spectral radius 0.89,
# mimicking macroeconomic levels) and fit an overparameterised VAR(4) with three extra lags
# (36 lag coefficients and 3 intercepts, including 27 zero coefficients at lags 2–4). This
# mirrors practice, where the true lag order $p$ is unknown and the prior must shrink
# superfluous lags towards zero.

# %%
TRUE_A = np.array([
    [0.85, 0.05, -0.15],  # gdp: highly persistent, hurt by last period's rate
    [0.10, 0.80, 0.05],  # inflation: follows gdp, persistent
    [0.05, 0.20, 0.75],  # rate: leans against inflation, persistent
])
T_TRAIN, T_TEST = 100, 60

sim = np.random.default_rng(11)
y = np.zeros((T_TRAIN + T_TEST + 1, 3))
for t in range(1, len(y)):
    y[t] = TRUE_A @ y[t - 1] + sim.standard_normal(3) * 0.5
y_train, y_test_start = y[:T_TRAIN], T_TRAIN

index = pd.date_range("1990-01-01", periods=T_TRAIN, freq="QS")
train_data = VARData(endog=y_train, endog_names=["gdp", "infl", "rate"], index=index)

# True B padded out to VAR(4): lags 2-4 are genuinely zero.
FIT_LAGS = 4
B_true = np.zeros((3, 3 * FIT_LAGS))
B_true[:, :3] = TRUE_A

# %% [markdown]
# Estimating 39 parameters from 100 quarterly observations (300 data points) puts the model
# where OLS overfits. We fit the VAR(4) across six tightness values from $\lambda = 0.02$
# (near random walk) to $\lambda = 2.0$ (near OLS).

# %%
TIGHTNESS_GRID = [0.02, 0.05, 0.1, 0.25, 0.5, 2.0]
sampler_kwargs = dict(draws=25, tune=25, chains=2, cores=1, random_seed=42) if ci else dict(
    draws=500, tune=500, chains=2, cores=1, random_seed=42
)

posterior_means = {}
for lam in TIGHTNESS_GRID:
    spec = VAR(lags=FIT_LAGS, prior=MinnesotaPrior(tightness=lam))
    fitted = spec.fit(train_data, sampler=NUTSSampler(**sampler_kwargs))
    posterior_means[lam] = (
        fitted.coefficients.mean(axis=(0, 1)),  # (n_vars, n_vars * n_lags)
        fitted.intercepts.mean(axis=(0, 1)),  # (n_vars,)
    )

# %% [markdown]
# We score each fit on two root mean squared error (RMSE) criteria:
#
# - **Coefficient RMSE:** distance between the posterior mean of $B$ and `B_true`, observable
#   because we simulated the data.
# - **One-step forecast RMSE:** out-of-sample error across the 61 held-out periods
#   (`y[100:]`), predicting each quarter from realised predecessors using the posterior mean.

# %%
def one_step_rmse(B: np.ndarray, c: np.ndarray) -> float:
    """RMSE of one-step-ahead predictions over the held-out block."""
    errors = []
    for t in range(y_test_start, len(y)):
        x = np.concatenate([y[t - l] for l in range(1, FIT_LAGS + 1)])
        errors.append(y[t] - (c + B @ x))
    return float(np.sqrt(np.mean(np.square(errors))))


scores = pd.DataFrame(
    {
        "tightness": TIGHTNESS_GRID,
        "coefficient RMSE": [
            np.sqrt(np.mean((posterior_means[lam][0] - B_true) ** 2)) for lam in TIGHTNESS_GRID
        ],
        "one-step forecast RMSE": [one_step_rmse(*posterior_means[lam]) for lam in TIGHTNESS_GRID],
    }
).set_index("tightness")
scores.round(4)

# %% mystnb={"figure": {"caption": "Left: coefficient RMSE and one-step forecast RMSE against tightness $\\lambda$, each divided by its grid minimum. Right: posterior means of the four largest true coefficients across $\\lambda$, with true values as dotted lines. Loose priors overshoot the truth; tight priors pull every coefficient towards the random walk.", "name": "minnesota-bias-variance"}, "image": {"alt": "Two-panel figure. Left: U-shaped relative RMSE curves show that tight and loose priors both increase error. Right: posterior mean coefficients move towards the random-walk centre as tightness falls."}} tags=["remove-input"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for col, colour, marker in [
    ("coefficient RMSE", plotting.COLORS.oxblood, "o"),
    ("one-step forecast RMSE", plotting.COLORS.muted, "s"),
]:
    axes[0].plot(scores.index, scores[col] / scores[col].min(), marker=marker, color=colour, label=col)
axes[0].axvline(0.1, color=plotting.COLORS.hairline, linestyle=":", linewidth=1)
axes[0].text(
    0.105,
    axes[0].get_ylim()[1] * 0.95,
    "Impulso default",
    fontsize=7,
    color=plotting.COLORS.muted,
    va="top",
)
axes[0].set_xscale("log")
axes[0].set_xlabel(r"tightness $\lambda$ (log scale)")
axes[0].set_ylabel("error, relative to best on grid")
plotting.serif_title("Too tight and too loose both hurt", axes[0], fontsize=10)
axes[0].legend()

tracked = [(0, 0, "gdp on gdp(-1)"), (1, 1, "infl on infl(-1)"), (2, 2, "rate on rate(-1)"), (2, 1, "rate on infl(-1)")]
for (i, j, label), colour in zip(tracked, plotting.palette(4), strict=True):
    axes[1].plot(
        TIGHTNESS_GRID,
        [posterior_means[lam][0][i, j] for lam in TIGHTNESS_GRID],
        marker="o",
        color=colour,
        label=label,
    )
    axes[1].axhline(B_true[i, j], color=colour, linestyle=":", linewidth=1)
axes[1].set_xscale("log")
axes[1].set_xlabel(r"tightness $\lambda$ (log scale)")
axes[1].set_ylabel("posterior mean coefficient")
plotting.serif_title("Shrinkage pulls toward the random walk", axes[1], fontsize=10)
_ = axes[1].legend()

# %% [markdown]
# Both curves in {numref}`minnesota-bias-variance` are U-shaped. At the left ($\lambda = 0.02$),
# the prior dominates the sample, pinning own first-lag coefficients near 0.98 and other lag
# coefficients near 0 (high bias). At the right ($\lambda = 2.0$), the prior relaxes and the
# 39 estimates chase sampling noise in 100 observations (high variance).
#
# The grid minimum sits at $\lambda = 0.25$ rather than the default 0.1, yet the trough is
# broad. Every setting from $\lambda = 0.1$ to $\lambda = 0.5$ lands within 2% of the best
# one-step forecast RMSE, whereas $\lambda = 0.02$ raises forecast error by 7%. Coefficient
# RMSE grows asymmetrically at the extremes, reaching roughly 1.9 times the grid minimum at
# $\lambda = 0.02$ and 2.4 times at $\lambda = 2.0$. Tuning tightness therefore means picking
# the right order of magnitude; across that broad trough, the 0.1 default matches the grid
# optimum closely.
#
# Two caveats apply. First, the right panel shows shrinkage pulling `rate on infl(-1)` from
# its true value of 0.2 towards its prior mean of 0; tighter priors trade bias on the 9
# non-zero lag-1 coefficients for lower variance across the 27 zero coefficients at lags 2–4.
# Second, the forecast RMSE curve stays flatter at the loose end than coefficient RMSE because
# one-step predictions depend mainly on own first lags, where the random-walk prior is closest
# to the truth. Noisy estimates of the 27 distant lag coefficients barely move one-step errors,
# making coefficient RMSE the sharper diagnostic here; shrinkage pays larger dividends in
# multi-step forecasting and structural analysis, where higher lags compound across horizons.
#
# ## Choosing the settings
#
# | Situation | Suggested starting point |
# |-----------|--------------------------|
# | Small system (2–4 variables), long sample | `tightness=0.2`, `cross_shrinkage=0.5` (looser shrinkage lets the sample carry more weight) |
# | Standard macroeconomic VAR (5–8 variables) | Impulso defaults: `tightness=0.1`, `decay="harmonic"`, `cross_shrinkage=0.5` |
# | Large system (10+ variables) | `tightness=0.05` or lower ({cite:t}`giannoneLenzaPrimiceri2015` show that optimal tightness falls as $n$ grows) |
# | Long lag orders (12+ lags on monthly or weekly data) | `decay="geometric"` to suppress distant lags, or `decay="harmonic"` when seasonal dynamics matter |
# | Univariate forecasting benchmark | `cross_shrinkage=1e-3` (approximates independent AR($p$) models) |
#
# Treat this table as a starting point: fit two or three values of `tightness` and compare.
# Prior predictive checks rule out explosive settings, and held-out forecasts select among the
# rest.
#
# :::{admonition} `MinnesotaPrior` rescales by variable automatically
# :class: note
# The cross-variable scale factor $\sigma_i / \sigma_j$ in {eq}`eq-minnesota-sd` is always
# active. `VAR.fit` computes `sigma` via `ar1_residual_sd(data.endog)` and passes it to
# `build_priors`, rescaling coefficients between variables in different units (such as basis
# points and log points) without manual standardisation. Direct calls to `build_priors`
# outside `VAR.fit` still require passing `sigma` explicitly.
# :::
#
# :::{admonition} What the prior does not cover
# :class: note
# `MinnesotaPrior` governs lag coefficients only. Impulso places a fixed $\mathcal{N}(0, 1)$
# prior on the intercepts $c$, while the volatility model (`Constant` by default, or
# `StochasticVolatility`) governs the innovation covariance $\Sigma$. Standardising your series
# keeps that $\mathcal{N}(0, 1)$ intercept prior on a sensible scale.
# :::
#
# ## Where to go next
#
# - **Fit a model end to end:** [Quickstart](quickstart.py) walks through a full VAR workflow
#   with the default Minnesota prior.
# - **Let the data choose $\lambda$:** [The Conjugate VAR](conjugate-var.py) uses `NIWPrior`,
#   whose conjugate structure provides a closed-form marginal likelihood for selecting
#   tightness from the data ({cite:t}`giannoneLenzaPrimiceri2015`).
# - **Write a custom prior:** [Writing a Custom Prior](../how-to/custom-priors.md) documents
#   the single-method `Prior` protocol, including how to implement a zero-mean prior for
#   stationary series.
#
# ## References
#
# The works cited above are collected on the [project bibliography](../references.md) page.
