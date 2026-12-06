# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Identification in structural VARs: Cholesky vs sign restrictions
#
# The US federal funds rate is the overnight interest rate at which banks lend reserves to each
# other and the Federal Reserve's main policy lever. Under Chair Paul Volcker, the Federal
# Reserve lifted the effective federal funds rate from 11.4% in September 1979 to 17.6% by April
# 1980, peaking at 19.1% in June 1981. Industrial production fell, unemployment rose, and
# inflation subsided. Economists agree on the broad sequence: the Fed tightened policy and the
# economy contracted.
#
# Raw time series mix cause with reaction. Output, prices, and interest rates move together, and
# those correlations fit competing stories: did a rate hike depress output, or did falling output
# prompt the Fed to cut rates?
#
# A **vector autoregression** (VAR) models these co-movements as a linear system in which each
# variable depends on recent past values of all variables. Its **reduced-form residuals** capture
# the unpredictable component of each series, yet stay correlated across equations. Separating
# correlated residuals into orthogonal, causally interpretable **structural shocks** (such as an
# unexpected monetary tightening) requires restrictions beyond the data. Choosing those
# restrictions is the **identification problem**, and the choice governs every causal estimate.
#
# We fit a monthly three-variable Bayesian VAR to US macroeconomic data from 1965 to 2007 and
# compare two identification schemes on the same posterior:
#
# - **Cholesky factorisation:** imposes a recursive within-month causal ordering. Variable 1 can
#   move all three series on impact, variable 2 can move variables 2 and 3, and variable 3 moves
#   only itself on impact. Each posterior draw yields one structural impact matrix, so the
#   estimated responses depend directly on the chosen variable ordering.
# - **Sign restrictions:** constrain only the direction of selected responses (for example, a
#   contractionary monetary shock raises the policy rate and prevents prices from rising). Each
#   posterior draw admits a set of compatible decompositions, producing wider credible intervals
#   that reflect both parameter and identification uncertainty.
#
# Running both schemes on identical posterior draws isolates how identifying restrictions drive
# every estimate, explains why Cholesky factorisation produces the **price puzzle** (a rise in
# prices after a monetary tightening), and quantifies the identification uncertainty left
# unresolved by the data.
#
# :::{admonition} Impulse response function
# :class: note
#
# An **impulse response function** (IRF) traces each variable's dynamic path after a one-time,
# one-standard-deviation structural shock. Here the IRFs track industrial production, consumer
# prices, and the federal funds rate over the 48 months following an unexpected monetary
# tightening.
# :::

# %% tags=["remove-cell"]
import logging
import warnings

warnings.filterwarnings("ignore")
logging.getLogger("pytensor").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["remove-cell"]
import os

# Smoke-render flag: set IMPULSO_DOCS_CI=1 to shrink MCMC for fast CI builds.
ci = os.environ.get("IMPULSO_DOCS_CI") == "1"

# %%
import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qc_core import plotting

from impulso import VAR, VARData, select_lag_order
from impulso.identification import Cholesky, SignRestriction
from impulso.samplers import NUTSSampler

plotting.use_ledger_style()

# %% [markdown]
# ## Data
#
# We use the benchmark three-variable monetary policy structural VAR (SVAR) introduced by
# {cite:t}`sims1980`, assembled from Federal Reserve Economic Data (FRED):
#
# | Variable | FRED code | What it measures | Transformation |
# |----------|-----------|------------------|----------------|
# | `output` | `INDPRO` | Industrial production index | $100 \times \log$ |
# | `prices` | `CPIAUCSL` | Consumer price index (all urban) | $100 \times \log$ |
# | `rate` | `FEDFUNDS` | Effective federal funds rate | Level (%) |
#
# Unlike quarterly GDP, industrial production (`output`) provides a monthly measure of real
# economic activity. The consumer price index (CPI, `prices`) tracks the aggregate price level,
# and the effective federal funds rate (`rate`) is the short-term rate the Federal Reserve steers
# directly. Higher rates raise borrowing costs and slow spending and investment; lower rates
# stimulate demand. Together, they form the minimal system for studying monetary transmission.
#
# The sample spans January 1965 to December 2007 (516 monthly observations, leaving 504 effective
# observations after the 12 initial lags). Starting in 1965 marks the era when the Fed began
# actively targeting short-term interest rates. Ending in December 2007 excludes the 2008
# financial crisis and the subsequent **zero lower bound** period, when the federal funds rate
# sat below 0.25% for 84 consecutive months (December 2008 to November 2015) and left
# conventional rate changes unable to identify policy surprises. Both `output` and `prices` enter
# as $100 \times \log(\cdot)$, so a 1-unit shift equals roughly a 1% change; `rate` enters in
# percentage points. {numref}`data-series` plots all three series.
#
# :::{admonition} Differencing
# :class: note
#
# We model all three series in levels rather than first differences. {cite:t}`simsStockWatson1990`
# showed that Bayesian inference in levels VARs stays valid even when series drift stochastically
# (unit roots), whereas differencing removes long-run co-movements (cointegration) and can
# distort impulse responses.
# :::

# %% mystnb={"figure": {"caption": "Monthly US log industrial production (x100), log CPI (x100), and effective federal funds rate (%), January 1965 to December 2007 (516 observations).", "name": "data-series"}, "image": {"alt": "Three stacked time series from 1965 to 2007: log industrial production and log CPI trend upwards while the federal funds rate swings, peaking at 19.1% in June 1981."}} tags=["remove-input"]
df = pd.read_csv("data/monetary_policy.csv", index_col="date", parse_dates=True)
df = df.loc[:"2007-12"]
df.describe().round(2)

fig, axes = plt.subplots(3, 1, figsize=(8, 5.5), sharex=True)
labels = {
    "output": "Log Industrial Production (x100)",
    "prices": "Log CPI (x100)",
    "rate": "Federal Funds Rate (%)",
}

for ax, col in zip(axes, df.columns, strict=True):
    ax.plot(df.index, df[col], linewidth=1, color=plotting.COLORS.body)
    ax.set_ylabel(labels[col], fontsize=9)

_ = plotting.serif_title("U.S. Monetary Policy VAR - Raw Data (1965-2007)", axes[0])

# %% [markdown]
# ## Reduced-form VAR estimation
#
# The reduced-form VAR($p$) model is
#
# $$
# y_t = c + A_1 y_{t-1} + A_2 y_{t-2} + \cdots + A_p y_{t-p} + u_t, \qquad u_t \sim \mathcal{N}(0, \Sigma_u)
# $$
#
# where $y_t = (\text{output}_t, \text{prices}_t, \text{rate}_t)'$ is the $3 \times 1$ vector of
# endogenous variables, $c$ is a $3 \times 1$ vector of intercepts, and $A_1, \ldots, A_p$ are
# $3 \times 3$ lag-coefficient matrices. Each $A_j$ measures how values $j$ months earlier feed
# into period $t$, and $u_t$ holds the reduced-form residual unexplained by those past values.
# The covariance matrix $\Sigma_u$ captures contemporaneous correlation across equations: its
# off-diagonal entries record how pairs of residuals move together within a month without
# resolving causal direction.
#
# Following standard monthly monetary VAR practice {cite:p}`christiano1999,uhlig2005`, we set
# $p = 12$ lags so the model captures a full year of dynamic feedback. That specification carries
# $3 \times 3 \times 12 = 108$ lag coefficients plus 3 intercepts (111 mean-equation parameters,
# alongside 6 unique entries in $\Sigma_u$) estimated from 504 effective observations. Without
# regularisation, those 111 free coefficients overfit the sample.
#
# We estimate the model with a **Minnesota prior**, which shrinks each variable's own first lag
# towards 1 (a random-walk benchmark for persistent macroeconomic levels) and all other
# coefficients towards 0, penalising cross-variable and distant lags more heavily. Three
# hyperparameters govern this shrinkage (shown with Impulso's defaults):
#
# - **Overall tightness ($\lambda_1$, default `0.1`):** controls how strongly all lag
#   coefficients shrink towards the prior mean; larger values weight the data more heavily.
# - **Cross-variable shrinkage ($\lambda_2$, default `0.5`):** shrinks coefficients on other
#   variables' lags relative to own lags.
# - **Lag decay ($\lambda_3$, default `"harmonic"`):** scales prior standard deviations as $1/l$
#   at lag $l$, tightening shrinkage on longer lags.
#
# We sample the joint posterior with the No-U-Turn Sampler (NUTS) via `nutpie`: 4 chains of 1,500
# draws after 1,500 warm-up iterations (6,000 posterior draws total, `target_accept=0.9`; CI
# smoke builds use 1 chain of 50 draws after 500 warm-up iterations).

# %%
if ci:
    sampler = NUTSSampler(
        draws=50,
        tune=500,
        chains=1,
        cores=1,
        target_accept=0.9,
        random_seed=123,
        nuts_sampler_kwargs={"low_rank_modified_mass_matrix": True},
    )
else:
    sampler = NUTSSampler(
        draws=1500,
        tune=1500,
        chains=4,
        cores=4,
        random_seed=123,
        target_accept=0.9,
        nuts_sampler="nutpie",
    )

data = VARData.from_df(df, endog=["output", "prices", "rate"])
fitted = VAR(lags=12, prior="minnesota").fit(data, sampler=sampler)
az.summary(fitted.idata, var_names=["intercept"], kind="diagnostics")

# %% [markdown]
# The full run converges cleanly: zero divergent transitions, $\hat{R}$ (between-chain versus
# within-chain variance) close to 1, and effective sample sizes above 1,000.
#
# :::{admonition} Prior sensitivity
# :class: note
#
# Every result below uses Impulso's default Minnesota prior (`tightness=0.1`,
# `cross_shrinkage=0.5`, `decay="harmonic"`). Changing $\lambda_1$, $\lambda_2$, or $\lambda_3$
# shifts the posterior and impulse responses. Varying $\lambda_1$ across 0.05 to 0.5 is a
# standard sensitivity check in applied work; we hold the prior fixed here to isolate
# identification.
# :::
#
# ## The identification problem
#
# The fitted posterior supplies draws of $A_1, \ldots, A_{12}$ and $\Sigma_u$. To move from
# correlated residuals $u_t$ to orthogonal latent **structural shocks** $\varepsilon_t$ (shocks
# given a causal interpretation by explicit identifying assumptions), we link them through an
# $n \times n$ structural impact matrix $B_0$:
#
# $$
# u_t = B_0 \, \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, I_n)
# $$ (eq-svar)
#
# Column $j$ of $B_0$ records how a one-standard-deviation structural shock $j$ moves each
# variable on impact. Because $\text{Var}(\varepsilon_t) = I_n$ sets structural shocks to unit
# variance with zero correlation, $B_0$ carries the entire contemporaneous causal structure.
#
# Recovering $B_0$ from $\Sigma_u = \text{Var}(u_t) = B_0 B_0'$ leaves the model underidentified.
# For $n = 3$ variables, the symmetric matrix $\Sigma_u$ provides $n(n+1)/2 = 6$ unique equations
# for the $n^2 = 9$ free entries of $B_0$, leaving 3 restrictions unspecified. An infinite family
# of matrices satisfies the covariance identity: for any solution $B_0$ and any orthogonal matrix
# $Q$ ($Q Q' = I_n$), the product $B_0 Q$ satisfies $B_0 Q (B_0 Q)' = B_0 Q Q' B_0' = B_0 B_0' =
# \Sigma_u$. The data assign equal likelihood to every $B_0 Q$, so choosing $Q$ is the
# identification problem.
#
# :::{admonition} Orthogonalisation
# :class: note
#
# An orthogonal matrix $Q$ ($Q Q' = I_n$) is a rotation preserving lengths and angles. Forming
# $B_0 Q$ rotates the columns of $B_0$, recombining the structural shocks into new orthogonal
# combinations without changing $\Sigma_u$. Each rotation defines a distinct economic narrative
# (different shocks and impulse responses) that fits the observed covariance identically.
# :::
#
# Identification is **rotational indeterminacy**. Cholesky factorisation fixes $Q = I_n$ by
# selecting the unique lower-triangular factor, whereas sign restrictions retain every rotation
# $Q$ whose impulse responses obey qualitative sign constraints.
#
# ## Cholesky identification
#
# The Cholesky factorisation splits $\Sigma_u$ into $L L'$, where $L$ is lower triangular with
# positive diagonal entries. Setting $B_0 = L$ in {eq}`eq-svar` places three exact zeros above
# the diagonal, tying their economic meaning to the variable ordering. Under our baseline
# ordering (`output`, `prices`, `rate`), $B_0$ has the structure
#
# $$
# B_0 = \begin{pmatrix} * & 0 & 0 \\ * & * & 0 \\ * & * & * \end{pmatrix}
# $$
#
# Reading column by column reveals the causal timing:
#
# - **Column 1 (`output` shock):** moves all three variables within the month.
# - **Column 2 (`prices` shock):** moves `prices` and `rate` on impact, while the zero in entry
#   $(1, 2)$ holds `output` fixed within the month.
# - **Column 3 (`rate` shock, the monetary policy shock):** moves only `rate` on impact, while
#   the zeros in entries $(1, 3)$ and $(2, 3)$ hold both `output` and `prices` fixed within the
#   month.
#
# Economically, these zeros assume industrial production and consumer prices react to policy with
# at least a one-month lag, whereas the Federal Open Market Committee (FOMC, which sets the funds
# rate) observes both series and responds within the month. The monetary policy shock is the rate
# movement remaining after removing the Fed's linear reaction to current output and prices;
# raising rates above that rule is a contractionary surprise. For monthly data, this timing is
# plausible yet contestable; reordering the variables changes which three entries equal zero.

# %% mystnb={"image": {"alt": "3x3 Cholesky IRF grid over 48 months: a contractionary rate shock lowers output persistently but raises prices, the price puzzle."}}
ordering_a = ["output", "prices", "rate"]
identified_chol_a = fitted.set_identification_strategy(Cholesky(ordering=ordering_a))

irf_chol_a = identified_chol_a.impulse_response(horizon=48)
fig = irf_chol_a.plot()
fig.suptitle(
    "Cholesky IRFs -- Ordering A: Output, Prices, Rate",
    y=1.02,
    fontfamily=plotting.SERIF_STACK,
    fontweight=600,
)

# %% [markdown]
# Each column of the 3×3 grid above shows a structural shock and each row shows a variable's
# response over 48 months (4 years). In the third column (`rate` shock), a 1-unit shift in
# `output` or `prices` corresponds to roughly a 1% change:
#
# - **rate → output (top right):** industrial production falls persistently after a
#   contractionary monetary shock, dropping by roughly 0.5 to 1.0 percentage points over 48
#   months with no sign of returning to zero. Higher borrowing costs slow investment and
#   consumption, depressing real activity.
# - **rate → rate (bottom right):** the federal funds rate jumps by roughly 0.6 percentage points
#   on impact and decays gradually as the Fed eases policy in response to the weaker economy.
# - **rate → prices (middle right):** consumer prices *rise* after a monetary tightening,
#   reaching roughly 0.3 to 0.4 percentage points over 48 months.
#
# That positive CPI response is the **price puzzle**. Higher interest rates cool demand and
# should restrain prices, yet the estimated response climbs. The standard explanation is omitted
# information: the Fed tightens when it forecasts rising inflation using indicators outside a
# three-variable VAR (such as commodity prices or inflation expectations). The estimated rate
# innovation then mixes unanticipated policy moves with the Fed's pre-emptive reaction to coming
# inflation, so the subsequent price increase reflects inflation the Fed already anticipated.
#
# ### Sensitivity to variable ordering
#
# Because Cholesky factorisation encodes causal timing in the variable ordering, permuting the
# series changes the identifying restrictions. We compare three orderings (labelled `y`, `p`, and
# `i` for `output`, `prices`, and `rate` in the figure legend below):
#
# - **Ordering A (baseline; `y,p,i`):** `output`, `prices`, `rate`. Output and prices stay fixed
#   within the month while the Fed responds contemporaneously to both.
# - **Ordering B (`p,y,i`):** `prices`, `output`, `rate`. Prices can move output within the
#   month, whereas output affects prices only with a lag; the Fed still responds contemporaneously
#   to both.
# - **Ordering C (`i,y,p`):** `rate`, `output`, `prices`. The federal funds rate sits first,
#   assuming policy cannot respond to current output or prices within the month. Because the FOMC
#   meets roughly every 6 weeks to set rates using current economic data, Ordering C misstates
#   how policy operates and shows the cost of a misordered recursive scheme.

# %%
# Ordering B: prices, output, rate
ordering_b = ["prices", "output", "rate"]
identified_chol_b = fitted.set_identification_strategy(Cholesky(ordering=ordering_b))
irf_chol_b = identified_chol_b.impulse_response(horizon=48)

# Ordering C: rate, output, prices (rate most exogenous)
ordering_c = ["rate", "output", "prices"]
identified_chol_c = fitted.set_identification_strategy(Cholesky(ordering=ordering_c))
irf_chol_c = identified_chol_c.impulse_response(horizon=48)

# %% mystnb={"image": {"alt": "Responses to a rate shock under three Cholesky orderings: orderings A and B coincide exactly, while ordering C with the rate first gives different paths."}} tags=["remove-input"]

response_vars = ["output", "prices", "rate"]
response_labels = {
    "output": "Industrial Production",
    "prices": "CPI",
    "rate": "Federal Funds Rate",
}
horizons = np.arange(49)

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

for i, resp in enumerate(response_vars):
    ax = axes[i]

    for label, irf_result, colour in [
        ("A: y,p,i", irf_chol_a, "C0"),
        ("B: p,y,i", irf_chol_b, "C1"),
        ("C: i,y,p", irf_chol_c, "C3"),
    ]:
        irf_data = irf_result.idata.posterior_predictive["irf"]
        med_vals = (
            irf_data.sel(response=resp, shock="rate")
            .median(dim=("chain", "draw"))
            .values
        )
        hdi_vals = az.hdi(irf_data.sel(response=resp, shock="rate"), prob=0.68, dim=["chain", "draw"])

        ax.plot(horizons, med_vals, color=colour, label=label, linewidth=1.5)
        ax.fill_between(
            horizons,
            hdi_vals.sel(ci_bound="lower").values,
            hdi_vals.sel(ci_bound="upper").values,
            alpha=0.15,
            color=colour,
        )

    ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.5, linestyle="--")
    ax.set_ylabel(response_labels[resp])
    if i == 0:
        ax.legend(title="Ordering")
        plotting.serif_title(
            "Response to Contractionary Monetary Policy Shock — Cholesky Orderings",
            ax,
        )

axes[-1].set_xlabel("Months")

# %% [markdown]
# Orderings A and B produce identical monetary policy impulse responses (shaded bands show 68%
# **highest density intervals**, or HDIs, the narrowest intervals containing 68% of the posterior
# probability). Because `rate` sits last in both orderings, its structural impact column is
# always the third column of the lower-triangular factor $L$, which is invariant to permuting
# variables ordered ahead of it. Swapping `output` and `prices` alters only their own shocks.
# Moving `rate` to position 1 in Ordering C changes which three entries of $B_0$ equal zero and
# alters the entire response path from the same reduced-form posterior.
#
# ## Sign restrictions
#
# Sign restrictions resolve rotational indeterminacy without setting exact entries of $B_0$ to
# zero. Instead, we restrict the *direction* of selected responses (for example, a contractionary
# monetary shock raises the policy rate and prevents prices from rising). Every matrix $B_0$
# obeying those qualitative inequalities is admissible, and the collection of all admissible
# decompositions forms the **identified set**.
#
# For each posterior draw of $(A_1, \ldots, A_{12}, \Sigma_u)$, `SignRestriction` samples an
# admissible rotation in five steps:
#
# 1. Compute the Cholesky factor $L = \text{chol}(\Sigma_u)$.
# 2. Draw a random orthogonal matrix $Q$ from the Haar distribution on the orthogonal group
#    $O(n)$, the uniform distribution over rotations that stays invariant to further rotation.
# 3. Form the candidate structural impact matrix $\tilde{B}_0 = L Q$.
# 4. Evaluate the implied impulse responses over horizons $s = 0, 1, \ldots, h$. When $h > 0$,
#    compute the moving-average (MA) coefficient matrices recursively from the VAR lag matrices:
#    $\Phi_s = \sum_{j=1}^{\min(s, p)} A_j \Phi_{s-j}$ with $\Phi_0 = I_n$, giving structural
#    responses $\Phi_s \tilde{B}_0$ at horizon $s$.
# 5. Keep the first $\tilde{B}_0$ that satisfies all sign conditions across $s = 0, \ldots, h$;
#    otherwise draw a new $Q$ up to `n_rotations` attempts (2,000 below). The printed acceptance
#    rate reports the share of posterior draws that find an admissible rotation within that
#    budget.
#
# Because each posterior draw admits a set of compatible $B_0$ matrices, posterior intervals
# widen to capture identification uncertainty across all structural models consistent with the
# data and sign restrictions. Following {cite:t}`uhlig2005`, our baseline restricts only `rate`
# and `prices` for the `monetary_policy` shock (abbreviated "MP Shock" in the figure titles
# below):
#
# | Variable | Restriction | Rationale |
# |----------|-------------|-----------|
# | `rate` | $\geq 0$ at horizons $0, \ldots, h$ | A contractionary shock raises the policy rate |
# | `prices` | $\leq 0$ at horizons $0, \ldots, h$ | Higher rates cool demand and restrain prices |
# | `output` | Unrestricted | The data decide how real activity responds |
#
# Leaving `output` unrestricted lets the data show whether and how far a monetary tightening
# slows real activity; restricting `output` would assume the answer. We begin with a restriction
# horizon of $h = 6$ months (enforcing both signs across the 7 horizons $0, \ldots, 6$), then
# compare $h = 0$ (impact only) and $h = 12$ (13 horizons, through 1 year).

# %%
scheme_h6 = SignRestriction(
    restrictions={
        "rate": {"monetary_policy": "+"},
        "prices": {"monetary_policy": "-"},
    },
    n_rotations=2000,
    restriction_horizon=6,
    random_seed=42,
)

identified_sr_h6 = fitted.set_identification_strategy(scheme_h6)
acceptance_rate = identified_sr_h6.shock_matrix().attrs.get("sign_restriction_acceptance_rate", "N/A")
print(
    f"Acceptance rate: {acceptance_rate:.1%}"
    if isinstance(acceptance_rate, float)
    else f"Acceptance rate: {acceptance_rate}"
)

# %% mystnb={"image": {"alt": "Sign-restriction IRFs with 68% and 90% bands: the rate rises and prices fall by construction, while the output response straddles zero."}} tags=["remove-input"]

irf_sr_h6 = identified_sr_h6.impulse_response(horizon=48)
irf_sr_data = irf_sr_h6.idata.posterior_predictive["irf"]
sr_shock_name = "monetary_policy"

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

for i, resp in enumerate(response_vars):
    ax = axes[i]
    med_vals = irf_sr_data.sel(response=resp, shock=sr_shock_name).median(dim=("chain", "draw")).values
    hdi_68 = az.hdi(irf_sr_data.sel(response=resp, shock=sr_shock_name), prob=0.68, dim=["chain", "draw"])
    hdi_90 = az.hdi(irf_sr_data.sel(response=resp, shock=sr_shock_name), prob=0.90, dim=["chain", "draw"])

    ax.fill_between(
        horizons,
        hdi_90.sel(ci_bound="lower").values,
        hdi_90.sel(ci_bound="upper").values,
        alpha=0.1,
        color="C0",
        label="90% HDI" if i == 0 else None,
    )
    ax.fill_between(
        horizons,
        hdi_68.sel(ci_bound="lower").values,
        hdi_68.sel(ci_bound="upper").values,
        alpha=0.2,
        color="C0",
        label="68% HDI" if i == 0 else None,
    )
    ax.plot(horizons, med_vals, color="C0", linewidth=2, label="Median" if i == 0 else None)
    ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.5, linestyle="--")
    ax.set_ylabel(response_labels[resp])
    if i == 0:
        ax.legend()

plotting.serif_title("Response to Contractionary MP Shock — Sign Restrictions (h=6)", axes[0])
axes[-1].set_xlabel("Months")

# %% [markdown]
# The three panels above plot the posterior median alongside 68% and 90% HDIs under sign
# restrictions with $h = 6$:
#
# - **Industrial production (top):** the median response edges slightly positive initially before
#   turning negative, reaching about −0.25 by month 48. Credible bands span roughly −0.60 to
#   +0.75 over the first year, leaving the short-run direction of output unresolved, matching
#   {cite:t}`uhlig2005`.
# - **CPI (middle):** prices stay negative by construction, hovering near −0.15 to −0.20, because
#   the restriction forbids positive CPI responses through month 6.
# - **Federal funds rate (bottom):** the rate rises by about 0.25 percentage points on impact and
#   decays gradually as policy partially reverses.
#
# Sign-restriction intervals are far wider than Cholesky intervals, especially for output,
# because they retain every admissible rotation rather than pinning each draw to one
# decomposition with three zeros.
#
# ### Restriction horizon sensitivity
#
# The restriction horizon $h$ controls how long the sign inequalities must hold: $h = 0$ checks
# impact alone (1 horizon), $h = 6$ checks 7 horizons (months 0 to 6), and $h = 12$ checks 13
# horizons (impact through 1 year). Longer horizons shrink the identified set and can tighten
# credible bands when the imposed signs bind against the reduced-form dynamics.

# %%
results_sr = {}
for h in [0, 6, 12]:
    scheme = SignRestriction(
        restrictions={
            "rate": {"monetary_policy": "+"},
            "prices": {"monetary_policy": "-"},
        },
        n_rotations=2000,
        restriction_horizon=h,
        random_seed=42,
    )
    ident = fitted.set_identification_strategy(scheme)
    ar = ident.shock_matrix().attrs.get("sign_restriction_acceptance_rate", float("nan"))
    results_sr[h] = {
        "identified": ident,
        "irf": ident.impulse_response(horizon=48),
        "acceptance_rate": ar,
    }
    print(f"h={h:>2}: acceptance rate = {ar:.1%}")

# %% mystnb={"image": {"alt": "Median responses at restriction horizons 0, 6, and 12 months: longer horizons deepen the output decline and the price fall; rate paths are nearly identical."}} tags=["remove-input"]

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

for i, resp in enumerate(response_vars):
    ax = axes[i]

    for h, colour in [(0, "C0"), (6, "C1"), (12, "C3")]:
        irf_data = results_sr[h]["irf"].idata.posterior_predictive["irf"]
        med_vals = irf_data.sel(response=resp, shock="monetary_policy").median(dim=("chain", "draw")).values

        ax.plot(horizons, med_vals, color=colour, label=f"h={h}", linewidth=1.5)

    ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.5, linestyle="--")
    ax.set_ylabel(response_labels[resp])
    if i == 0:
        ax.legend(title="Restriction horizon")
        plotting.serif_title("Response to Contractionary MP Shock -- Sign Restrictions", ax)

axes[-1].set_xlabel("Months")

# %% [markdown]
# All three restriction horizons yield similar shapes while shifting timing and depth:
#
# - **Industrial production (top):** output rises briefly before declining under every $h$.
#   Restricting impact alone ($h = 0$) leaves post-impact months unconstrained, delaying the
#   decline. Holding prices non-positive for 1 year ($h = 12$) filters out rotations whose price
#   drop reverses quickly, pulling the output decline earlier and slightly deeper.
# - **CPI (middle):** prices fall under all three horizons by construction, dropping further
#   under $h = 6$ and $h = 12$ than under $h = 0$ because longer horizons select shocks that push
#   prices down more persistently.
# - **Federal funds rate (bottom):** the three median paths nearly coincide; the data pin down
#   rate persistence whether the non-negativity constraint covers 1, 7, or 13 horizons.
#
# ## Comparative analysis
#
# Overlaying the Cholesky baseline (Ordering A) against the sign-restriction baseline ($h = 6$)
# isolates how identifying assumptions alter conclusions drawn from the same reduced-form
# posterior. The table beneath the figure reports the 68% HDI width for the output response at
# 12, 24, and 48 months under each scheme.

# %% mystnb={"image": {"alt": "Overlay of Cholesky and sign-restriction IRFs: both show output falling, but sign-restriction bands are far wider and prices fall instead of rising."}} tags=["remove-input"]

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

# Cholesky baseline (ordering A)
irf_chol_data = irf_chol_a.idata.posterior_predictive["irf"]
# Sign restriction baseline (h=6)
irf_sr_data = results_sr[6]["irf"].idata.posterior_predictive["irf"]

for i, resp in enumerate(response_vars):
    ax = axes[i]

    # Cholesky: shock = "rate" (monetary policy shock in ordering A)
    chol_med = (
        irf_chol_data.sel(response=resp, shock="rate")
        .median(dim=("chain", "draw"))
        .values
    )
    chol_hdi_68 = az.hdi(irf_chol_data.sel(response=resp, shock="rate"), prob=0.68, dim=["chain", "draw"])
    chol_hdi_90 = az.hdi(irf_chol_data.sel(response=resp, shock="rate"), prob=0.90, dim=["chain", "draw"])

    ax.fill_between(
        horizons,
        chol_hdi_90.sel(ci_bound="lower").values,
        chol_hdi_90.sel(ci_bound="upper").values,
        alpha=0.08,
        color="C0",
    )
    ax.fill_between(
        horizons,
        chol_hdi_68.sel(ci_bound="lower").values,
        chol_hdi_68.sel(ci_bound="upper").values,
        alpha=0.2,
        color="C0",
    )
    ax.plot(horizons, chol_med, color="C0", linewidth=2, label="Cholesky")

    # Sign restrictions: identified monetary policy shock
    sr_med = (
        irf_sr_data.sel(response=resp, shock="monetary_policy")
        .median(dim=("chain", "draw"))
        .values
    )
    sr_hdi_68 = az.hdi(
        irf_sr_data.sel(response=resp, shock="monetary_policy"), prob=0.68, dim=["chain", "draw"]
    )
    sr_hdi_90 = az.hdi(
        irf_sr_data.sel(response=resp, shock="monetary_policy"), prob=0.90, dim=["chain", "draw"]
    )

    ax.fill_between(
        horizons,
        sr_hdi_90.sel(ci_bound="lower").values,
        sr_hdi_90.sel(ci_bound="upper").values,
        alpha=0.08,
        color="C3",
    )
    ax.fill_between(
        horizons,
        sr_hdi_68.sel(ci_bound="lower").values,
        sr_hdi_68.sel(ci_bound="upper").values,
        alpha=0.2,
        color="C3",
    )
    ax.plot(
        horizons,
        sr_med,
        color="C3",
        linewidth=2,
        linestyle="--",
        label="Sign Restrictions (h=6)",
    )

    ax.axhline(0, color=plotting.COLORS.hairline, linewidth=0.5, linestyle="--")
    ax.set_ylabel(response_labels[resp])
    if i == 0:
        ax.legend()
        plotting.serif_title("Monetary Policy Shock: Cholesky vs Sign Restrictions", ax)

axes[-1].set_xlabel("Months")

# %% tags=["remove-input"]

band_rows = []
for horizon_month in [12, 24, 48]:
    chol_hdi = az.hdi(irf_chol_data.sel(response="output", shock="rate"), prob=0.68, dim=["chain", "draw"])
    chol_width = float(
        chol_hdi.sel(ci_bound="upper").values[horizon_month] - chol_hdi.sel(ci_bound="lower").values[horizon_month]
    )

    sr_hdi = az.hdi(irf_sr_data.sel(response="output", shock="monetary_policy"), prob=0.68, dim=["chain", "draw"])
    sr_width = float(sr_hdi.sel(ci_bound="upper").values[horizon_month] - sr_hdi.sel(ci_bound="lower").values[horizon_month])

    band_rows.append({
        "Horizon (months)": horizon_month,
        "Cholesky 68% width": f"{chol_width:.3f}",
        "Sign Restr. 68% width": f"{sr_width:.3f}",
        "Ratio (SR / Chol)": f"{sr_width / chol_width:.1f}x",
    })

pd.DataFrame(band_rows)

# %% [markdown]
# The table quantifies that trade-off at 12, 24, and 48 months: the sign-restriction 68% HDI for
# output is far wider than Cholesky's at every horizon because it reflects identification
# uncertainty across all admissible rotations. Whether Cholesky's narrower interval represents
# true precision or false confidence rests on whether its three zero restrictions hold.
#
# ### Price response
#
# Under Cholesky factorisation, CPI rises persistently to about +0.35 over 48 months. Under sign
# restrictions (dashed line), CPI falls to about −0.20 and stays negative because positive
# responses are forbidden through month 6. Dropping the price restriction to test the price
# puzzle would leave the monetary shock unidentified in a three-variable VAR.
#
# ### Output response
#
# Both schemes place median output below zero over 48 months while diverging on timing and depth.
# Cholesky produces a deeper, persistent decline (about −0.7 at 48 months) inside a narrow band
# (roughly ±0.2 around the median). Sign restrictions produce a shallower decline (about −0.3)
# after a brief initial rise, with bands spanning roughly −0.7 to +0.5 in the first year.
#
# ### Shock scaling
#
# On impact, the Cholesky shock raises the federal funds rate roughly twice as far as the
# sign-restriction shock (about 0.6 versus 0.3 percentage points). Both schemes normalise
# structural shocks to unit variance ($\varepsilon_t \sim \mathcal{N}(0, I_3)$), so a
# one-standard-deviation shock's rate impact equals its entry in $B_0$, which varies across
# decompositions. Part of Cholesky's larger output drop therefore reflects a larger initial rate
# hike; direct magnitude comparisons require rescaling both shocks to the same rate impact (such
# as 1 percentage point). We keep unit-variance normalisation here to match the published
# literature.
#
# ## Discussion
#
# Both schemes rely on substantive identifying assumptions: Cholesky imposes three exact zeros on
# contemporaneous effects, whereas sign restrictions impose directional inequalities over a
# chosen horizon.
#
# ### When Cholesky works well
#
# Cholesky factorisation suits applications backed by a credible recursive timing argument, such
# as monthly macro data where output and prices lag policy by at least a month while the Fed
# responds immediately. Point identification yields one decomposition per draw and tight,
# interpretable intervals. The risk lies in the exact zeros: if policy surprises move financial
# markets and real spending within the same month, the identified shock absorbs contemporaneous
# feedback and the tight intervals overstate precision.
#
# ### When sign restrictions work well
#
# Sign restrictions suit settings where exact zeros are too rigid while directional theory is
# credible, especially when the question centres on the *sign* of an unrestricted response rather
# than its exact magnitude. Wider credible intervals report the full set of structural models
# compatible with the data and imposed signs, though the identified set can grow too wide to
# settle the question.
#
# ### The price puzzle as a diagnostic
#
# Under Cholesky factorisation, the price puzzle serves as a specification diagnostic. It warns
# that the estimated monetary shock still absorbs the Fed's forward-looking reaction to
# inflation, pointing to omitted predictors (such as commodity prices or inflation expectations),
# overly rigid within-month timing assumptions, or both. Sign restrictions eliminate the puzzle
# by construction, trading a visible diagnostic for an imposed directional constraint.
#
# ## References
#
# The works cited above are collected on the [project bibliography](../references.md) page.
