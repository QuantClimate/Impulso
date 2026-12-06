"""End-to-end tests for the conjugate VAR estimator (ConjugateVAR)."""

from typing import Literal

import numpy as np
import pandas as pd
import pytest

from impulso.conjugate import ConjugateVAR
from impulso.conjugate_volatility import ConjugateVolatility, PandemicBreak, Prior1D
from impulso.data import VARData
from impulso.fitted import FittedVAR
from impulso.identification import Cholesky
from impulso.priors import MinnesotaPrior, NIWPrior
from impulso.volatility import Constant

DRAWS = 40  # small, for speed


def _synthetic_var_data(
    n_obs: int,
    seed: int,
    spike_start_level: int | None = None,
    spike_scale: float = 8.0,
) -> VARData:
    """Stationary VAR(1) DGP with 2 variables, optional 3-period residual spike.

    ``spike_start_level`` is the (0-based) level index at which a burst of three
    inflated residuals begins; ``None`` gives the homoscedastic baseline.
    """
    rng = np.random.default_rng(seed)
    A = np.array([[0.5, 0.1], [0.0, 0.4]])
    l_base = np.array([[0.5, 0.0], [0.2, 0.4]])
    y = np.zeros((n_obs, 2))
    for t in range(1, n_obs):
        eps = l_base @ rng.standard_normal(2)
        if spike_start_level is not None and spike_start_level <= t <= spike_start_level + 2:
            eps = eps * spike_scale
        y[t] = A @ y[t - 1] + eps
    index = pd.date_range("2010-01-01", periods=n_obs, freq="MS")
    return VARData(endog=y, endog_names=["y1", "y2"], index=index)


def test_no_break_fit_forecast_and_irf():
    data = _synthetic_var_data(60, seed=0)
    model = ConjugateVAR(lags=1, prior=NIWPrior(), draws=DRAWS, tune=DRAWS, seed=0)

    fitted = model.fit(data)
    assert isinstance(fitted, FittedVAR)
    assert isinstance(fitted.volatility, Constant)

    post = fitted.idata.posterior
    assert post["B"].shape == (1, DRAWS, 2, 2)
    assert post["intercept"].shape == (1, DRAWS, 2)
    assert post["L"].shape == (1, DRAWS, 2, 2)
    # Forecast-anchor stamp for volatility adapters.
    assert post.attrs["in_sample_length"] == 60 - 1

    forecast = fitted.forecast(steps=6, seed=0).idata.posterior_predictive["forecast"].values
    assert forecast.shape == (1, DRAWS, 6, 2)
    assert np.isfinite(forecast).all()

    identified = fitted.set_identification_strategy(Cholesky(ordering=data.endog_names))
    irf = identified.impulse_response(horizon=8).idata.posterior_predictive["irf"].values
    assert irf.shape == (1, DRAWS, 9, 2, 2)
    assert np.isfinite(irf).all()


def test_pandemic_break_fit_forecast_and_irf():
    start = 55  # lag-trimmed index of t*; level residual spike begins at start + n_lags
    data = _synthetic_var_data(70, seed=1, spike_start_level=start + 1)
    model = ConjugateVAR(
        lags=1,
        prior=NIWPrior(),
        volatility=PandemicBreak(start=start),
        draws=DRAWS,
        tune=DRAWS,
        seed=1,
    )

    fitted = model.fit(data)
    assert isinstance(fitted, FittedVAR)
    assert isinstance(fitted.volatility, PandemicBreak)

    post = fitted.idata.posterior
    for key in ("s_march", "s_april", "s_may", "rho"):
        assert post[key].shape == (1, DRAWS)
        assert np.isfinite(post[key].values).all()

    forecast = fitted.forecast(steps=6, seed=1).idata.posterior_predictive["forecast"].values
    assert forecast.shape == (1, DRAWS, 6, 2)
    assert np.isfinite(forecast).all()

    identified = fitted.set_identification_strategy(Cholesky(ordering=data.endog_names))
    irf = identified.impulse_response(horizon=8, at=10).idata.posterior_predictive["irf"].values
    assert irf.shape == (1, DRAWS, 9, 2, 2)
    assert np.isfinite(irf).all()


def test_selected_tightness_stamps_metropolis_acceptance_rate():
    """A fit with a free hyperparameter carries the Metropolis rate."""
    data = _synthetic_var_data(60, seed=4)
    model = ConjugateVAR(lags=1, prior=NIWPrior(select=True), draws=DRAWS, tune=DRAWS, seed=4)

    attrs = model.fit(data).idata.posterior.attrs
    rate = attrs["metropolis_acceptance_rate"]

    assert isinstance(rate, float)
    assert np.isfinite(rate)
    assert 0.0 < rate <= 1.0


def test_volatility_break_stamps_metropolis_acceptance_rate():
    """A volatility break also frees hyperparameters, so the rate is stamped."""
    start = 55
    data = _synthetic_var_data(70, seed=5, spike_start_level=start + 1)
    model = ConjugateVAR(
        lags=1,
        prior=NIWPrior(),
        volatility=PandemicBreak(start=start),
        draws=DRAWS,
        tune=DRAWS,
        seed=5,
    )

    rate = model.fit(data).idata.posterior.attrs["metropolis_acceptance_rate"]

    assert isinstance(rate, float)
    assert 0.0 < rate <= 1.0


def test_fixed_prior_fast_path_omits_metropolis_acceptance_rate():
    """No Metropolis chain runs on the fast path, so the attr is absent, not 1.0."""
    data = _synthetic_var_data(60, seed=6)
    model = ConjugateVAR(lags=1, prior=NIWPrior(select=False), draws=DRAWS, tune=DRAWS, seed=6)

    attrs = model.fit(data).idata.posterior.attrs

    assert "in_sample_length" in attrs  # the other stamp still lands
    assert "metropolis_acceptance_rate" not in attrs


def test_rejects_exog_bearing_data():
    """ConjugateVAR estimates endogenous dynamics only."""
    rng = np.random.default_rng(3)
    data = VARData(
        endog=rng.standard_normal((30, 2)),
        endog_names=["y1", "y2"],
        exog=rng.standard_normal((30, 1)),
        exog_names=["z"],
        index=pd.date_range("2010-01-01", periods=30, freq="MS"),
    )
    model = ConjugateVAR(lags=1, prior=NIWPrior(), draws=DRAWS, tune=DRAWS, seed=0)
    with pytest.raises(ValueError, match="exogenous"):
        model.fit(data)


def test_rejects_non_niw_prior():
    with pytest.raises(ValueError, match="VAR"):
        ConjugateVAR(lags=1, prior=MinnesotaPrior())


def test_rejects_pymc_volatility():
    with pytest.raises(ValueError, match="VAR"):
        ConjugateVAR(lags=1, prior=NIWPrior(), volatility=Constant())


@pytest.mark.parametrize(
    "prior",
    [
        NIWPrior(),
        NIWPrior(tightness=0.4, select=True, sum_of_coefficients=0.5, single_unit_root=0.2),
        NIWPrior(own_lag_mean=(0.0, 1.0)),
    ],
    ids=["default", "custom", "own_lag_mean"],
)
def test_niw_prior_round_trips_through_model_dump(prior):
    """`ConjugateVAR.model_validate(spec.model_dump())` must equal `spec`."""
    spec = ConjugateVAR(lags=2, prior=prior)
    assert ConjugateVAR.model_validate(spec.model_dump()) == spec
    assert ConjugateVAR.model_validate(spec.model_dump(mode="json")) == spec


# Four growth rates centred on white noise, three persistent series on a random walk.
_GROWTH_RATE_MEANS = (0, 0, 0, 0, 1, 1, 1)


def _seven_variable_data(n_obs: int, seed: int) -> VARData:
    """Seven independent stationary AR(1) series over a monthly index."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n_obs, 7))
    for t in range(1, n_obs):
        y[t] = 0.5 * y[t - 1] + rng.standard_normal(7)
    index = pd.date_range("2010-01-01", periods=n_obs, freq="MS")
    return VARData(endog=y, endog_names=[f"y{i + 1}" for i in range(7)], index=index)


@pytest.mark.parametrize(
    ("prior", "volatility"),
    [
        (NIWPrior(tightness=1e-4, own_lag_mean=_GROWTH_RATE_MEANS), None),
        (
            NIWPrior(select=True, tightness=1e-4, lambda_mode=1e-4, lambda_sd=1e-6, own_lag_mean=_GROWTH_RATE_MEANS),
            None,
        ),
        (NIWPrior(tightness=1e-4, own_lag_mean=_GROWTH_RATE_MEANS), PandemicBreak(start=55)),
    ],
    ids=["fixed_tightness", "selected_tightness", "pandemic_break"],
)
def test_own_lag_mean_centres_the_posterior_on_every_path(prior, volatility):
    """Under a very tight prior the posterior lag coefficients sit on the prior mean.

    The selected-tightness case pins the tightness near 1e-4 with a narrow hyperprior,
    so the posterior is dominated by the prior on that path too.
    """
    data = _seven_variable_data(70, seed=2)
    model = ConjugateVAR(lags=1, prior=prior, volatility=volatility, draws=DRAWS, tune=DRAWS, seed=2)

    b_mean = model.fit(data).idata.posterior["B"].values.mean(axis=(0, 1))  # (n_vars, n_vars)

    np.testing.assert_allclose(np.diag(b_mean), _GROWTH_RATE_MEANS, rtol=0, atol=1e-2)
    np.testing.assert_allclose(b_mean - np.diag(np.diag(b_mean)), 0.0, rtol=0, atol=1e-2)


def test_default_own_lag_mean_reproduces_the_fit_exactly():
    """Spelling out the default mean changes no draw and no evidence."""
    data = _synthetic_var_data(60, seed=7)
    kw = {"select": True, "sum_of_coefficients": 1.0, "single_unit_root": 1.0}
    fits = [
        ConjugateVAR(lags=2, prior=prior, draws=DRAWS, tune=DRAWS, seed=7).fit(data)
        for prior in (NIWPrior(**kw), NIWPrior(own_lag_mean=(1.0, 1.0), **kw))
    ]

    default, explicit = (fit.idata.posterior for fit in fits)
    for name in ("B", "intercept", "L", "lambda_"):
        assert np.array_equal(default[name].values, explicit[name].values)
    assert fits[0].evidence.log_marginal_likelihood == fits[1].evidence.log_marginal_likelihood


def test_wrong_length_own_lag_mean_raises_at_fit():
    data = _synthetic_var_data(30, seed=0)
    model = ConjugateVAR(lags=1, prior=NIWPrior(own_lag_mean=(0.0, 1.0, 1.0)), draws=DRAWS, tune=DRAWS, seed=0)
    with pytest.raises(ValueError, match="own_lag_mean must be a scalar or have 2 entries"):
        model.fit(data)


class _NoHyperparameterBreak(ConjugateVolatility):
    """A well-formed adapter that declares nothing to estimate.

    Its ``log_scales`` would double every residual sd, but with no hyperparameter the
    sampler takes the closed-form fast path and never calls it.
    """

    name: Literal["no_hyperparameters"] = "no_hyperparameters"

    def hyperparameter_priors(self) -> dict[str, Prior1D]:
        return {}

    def log_scales(self, theta: dict[str, float], T: int) -> np.ndarray:
        return np.full(T, np.log(2.0))


def test_rejects_zero_hyperparameter_volatility():
    """A break with nothing to estimate would be silently ignored."""
    with pytest.raises(ValueError) as excinfo:
        ConjugateVAR(lags=1, prior=NIWPrior(), volatility=_NoHyperparameterBreak())

    message = str(excinfo.value)
    assert "_NoHyperparameterBreak declares no volatility hyperparameters" in message
    assert "silently ignored" in message
    assert "pre-scaling the data" in message


def test_rejects_zero_hyperparameter_volatility_match():
    """The rejection message is pinned by pattern as well as by substring."""
    with pytest.raises(ValueError, match=r"hyperparameter_priors\(\) returned an empty mapping"):
        ConjugateVAR(lags=1, prior=NIWPrior(), volatility=_NoHyperparameterBreak())


def test_accepts_pandemic_break_hyperparameters():
    """The shipped adapter declares four hyperparameters, so it still constructs."""
    break_ = PandemicBreak(start=3)
    assert set(break_.hyperparameter_priors()) == {"s_march", "s_april", "s_may", "rho"}

    model = ConjugateVAR(lags=1, prior=NIWPrior(), volatility=break_)

    assert model.volatility is break_


def test_malformed_conjugate_posterior_raises(monkeypatch):
    """ConjugateVAR.fit constructs its result through `FittedVAR.from_posterior`,
    so a posterior that breaks the shared schema must raise, not
    silently return a `FittedVAR` that breaks on first use.

    Monkeypatches `select_and_sample` (the conjugate engine's own posterior
    producer) to return coefficient draws shaped for one lag too many, so the
    packed `B` block disagrees with the requested `lags=1` — a case the
    conjugate engine could reach for real via a shape bug, without needing MCMC
    to reproduce.
    """
    from impulso import conjugate as conjugate_module

    data = _synthetic_var_data(60, seed=0)
    model = ConjugateVAR(lags=1, prior=NIWPrior(), draws=DRAWS, tune=DRAWS, seed=0)

    def _malformed_select_and_sample(y, n_lags, prior, volatility, *, draws, tune, seed):
        n = y.shape[1]
        rng = np.random.default_rng(seed)
        # One lag block too many: as if n_lags + 1 were estimated instead of
        # the requested n_lags, so the packed `coeff` dim will disagree with
        # `ConjugateVAR.lags`.
        k = 1 + n * (n_lags + 1)
        B_full = rng.standard_normal((draws, n, k))
        L = np.tile(np.eye(n), (draws, 1, 1))
        return {
            "B_full": B_full,
            "L": L,
            "hyperparameters": {},
            "log_marginal_likelihood": 0.0,
            "mode": {},
            "acceptance_rate": 1.0,
        }

    monkeypatch.setattr(conjugate_module, "select_and_sample", _malformed_select_and_sample)

    with pytest.raises(ValueError, match="coeff"):
        model.fit(data)


def test_accepts_no_volatility():
    """`volatility=None` is a homoscedastic conjugate VAR and stays unaffected."""
    assert ConjugateVAR(lags=1, prior=NIWPrior()).volatility is None
