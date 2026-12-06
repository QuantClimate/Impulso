"""Tests for sampler specifications."""

import numpy as np
import pytest
import xarray as xr
from pydantic import ValidationError

from impulso._arviz_compat import make_idata
from impulso.protocols import Sampler
from impulso.samplers import NUTSSampler


def _synthetic_idata(nan_pad_chain: int | None = None, pad_from: int = 30, scattered_nan: bool = False):
    """Posterior with 2 chains x 50 draws of one matrix and one scalar variable.

    ``nan_pad_chain`` reproduces nutpie's interrupted-chain signature: every
    value of every variable is NaN from ``pad_from`` onward in that chain,
    while ``diverging`` stays False (nutpie zero-fills non-float buffers).
    ``scattered_nan`` instead poisons a few isolated cells of a single
    variable, which a legitimate posterior may contain.
    """
    rng = np.random.default_rng(0)
    b = rng.normal(size=(2, 50, 3, 3))
    mu = rng.normal(size=(2, 50))
    if nan_pad_chain is not None:
        b[nan_pad_chain, pad_from:] = np.nan
        mu[nan_pad_chain, pad_from:] = np.nan
    if scattered_nan:
        b[0, 5, 1, 2] = np.nan
        b[1, 40, 0, 0] = np.nan
    posterior = xr.Dataset({
        "B": (("chain", "draw", "var", "coeff"), b),
        "mu": (("chain", "draw"), mu),
    })
    sample_stats = xr.Dataset({"diverging": (("chain", "draw"), np.zeros((2, 50), dtype=bool))})
    return make_idata(posterior=posterior, sample_stats=sample_stats)


class TestIncompleteDrawGuard:
    """`NUTSSampler.sample` must not hand back a truncated or NaN-padded posterior.

    An interrupted or dead chain does not raise: nutpie aborts and returns
    the partial trace, NaN-padding slower chains (zero-filling `diverging`)
    and truncating the draw dimension when every chain stopped early — the
    proxy-svar CI incident. The guard turns both shapes into a loud error
    at the sampling seam.
    """

    @staticmethod
    def _sample_with(monkeypatch, idata):
        import pymc as pm

        monkeypatch.setattr(pm, "sample", lambda *args, **kwargs: idata)
        return NUTSSampler(draws=50, chains=2).sample(pm.Model())

    def test_nan_padded_chain_raises(self, monkeypatch):
        idata = _synthetic_idata(nan_pad_chain=1)
        with pytest.raises(RuntimeError, match=r"chain 1 delivered 30 of 50"):
            self._sample_with(monkeypatch, idata)

    def test_error_names_interrupt_and_remedy(self, monkeypatch):
        idata = _synthetic_idata(nan_pad_chain=0, pad_from=1)
        with pytest.raises(RuntimeError, match=r"(?i)interrupt"):
            self._sample_with(monkeypatch, idata)

    def test_truncated_posterior_raises(self, monkeypatch):
        """All chains stopped early: shorter draw dim, no NaN anywhere."""
        idata = _synthetic_idata()
        import pymc as pm

        monkeypatch.setattr(pm, "sample", lambda *args, **kwargs: idata)
        with pm.Model(), pytest.raises(RuntimeError, match=r"at most 50 of 200"):
            NUTSSampler(draws=200, chains=2).sample(pm.Model())

    def test_interrupt_during_tuning_zero_draws_raises(self, monkeypatch):
        """Interrupt during tuning: nutpie returns a zero-length draw dim."""
        import pymc as pm

        posterior = xr.Dataset(
            {"B": (("chain", "draw", "var"), np.empty((2, 0, 3)))},
        )
        idata = make_idata(posterior=posterior)
        monkeypatch.setattr(pm, "sample", lambda *args, **kwargs: idata)
        with pm.Model(), pytest.raises(RuntimeError, match=r"at most 0 of 50"):
            NUTSSampler(draws=50, chains=2).sample(pm.Model())

    def test_scattered_nan_values_pass_through(self, monkeypatch):
        """Isolated NaN in one variable is not the padding signature."""
        idata = _synthetic_idata(scattered_nan=True)
        assert self._sample_with(monkeypatch, idata) is idata

    def test_clean_posterior_passes_through(self, monkeypatch):
        idata = _synthetic_idata()
        assert self._sample_with(monkeypatch, idata) is idata


class TestNUTSSampler:
    def test_default_construction(self):
        sampler = NUTSSampler()
        assert sampler.draws == 1000
        assert sampler.tune == 1000
        assert sampler.chains == 4
        assert sampler.cores is None
        assert sampler.target_accept == 0.8
        assert sampler.random_seed is None
        assert sampler.nuts_sampler in ("pymc", "nutpie")

    def test_custom_construction(self):
        sampler = NUTSSampler(draws=2000, chains=2, random_seed=42)
        assert sampler.draws == 2000
        assert sampler.chains == 2
        assert sampler.random_seed == 42

    def test_frozen(self):
        sampler = NUTSSampler()
        with pytest.raises(ValidationError):
            sampler.draws = 500

    def test_satisfies_sampler_protocol(self):
        sampler = NUTSSampler()
        assert isinstance(sampler, Sampler)

    @pytest.mark.parametrize("bad_draws", [0, -1])
    def test_rejects_invalid_draws(self, bad_draws):
        with pytest.raises(ValidationError):
            NUTSSampler(draws=bad_draws)

    def test_default_nuts_sampler_is_nutpie_when_available(self):
        """nutpie is installed in dev, so default should be 'nutpie'."""
        sampler = NUTSSampler()
        assert sampler.nuts_sampler == "nutpie"

    def test_explicit_pymc_backend(self):
        sampler = NUTSSampler(nuts_sampler="pymc")
        assert sampler.nuts_sampler == "pymc"

    def test_rejects_invalid_nuts_sampler(self):
        with pytest.raises(ValidationError):
            NUTSSampler(nuts_sampler="invalid")


def _observed_model():
    """One free variable `x` and one observed variable `y`."""
    import pymc as pm

    with pm.Model() as model:
        x = pm.Normal("x")
        pm.Normal("y", mu=x, sigma=1.0, observed=np.zeros(3))
    return model


class TestSampleArguments:
    """`NUTSSampler.sample` must deliver `log_likelihood` on every backend without deprecated `pm.sample` kwargs."""

    @staticmethod
    def _fake_sample(monkeypatch):
        """Replace `pm.sample` with a stub returning a clean posterior for `_observed_model`; return its kwargs."""
        import pymc as pm

        calls = {}

        def fake(*args, **kwargs):
            calls.update(kwargs)
            posterior = xr.Dataset({"x": (("chain", "draw"), np.random.default_rng(0).normal(size=(2, 50)))})
            return make_idata(posterior=posterior)

        monkeypatch.setattr(pm, "sample", fake)
        return calls

    def test_log_likelihood_computed_regardless_of_backend(self, monkeypatch):
        """nutpie on PyMC 5 ignores `idata_kwargs`; the group must come from the sampler itself."""
        from impulso._arviz_compat import get_group_dataset

        self._fake_sample(monkeypatch)
        idata = NUTSSampler(draws=50, chains=2, nuts_sampler="nutpie").sample(_observed_model())
        log_lik = get_group_dataset(idata, "log_likelihood")
        assert log_lik["y"].shape == (2, 50, 3)

    def test_potential_likelihood_gets_no_log_likelihood_group(self, monkeypatch):
        """A `pm.Potential` likelihood has no observed RV, so there is nothing to compute (and no crash)."""
        import pymc as pm

        with pm.Model() as model:
            x = pm.Normal("x")
            pm.Potential("obs", -(x**2))
        self._fake_sample(monkeypatch)
        idata = NUTSSampler(draws=50, chains=2).sample(model)
        assert "log_likelihood" not in idata

    def test_no_deprecated_kwargs_and_backend_kwargs_forwarded(self, monkeypatch):
        import pymc as pm

        calls = self._fake_sample(monkeypatch)
        user_kwargs = {"low_rank_modified_mass_matrix": True}
        NUTSSampler(draws=50, chains=2, nuts_sampler_kwargs=user_kwargs).sample(_observed_model())

        assert "idata_kwargs" not in calls
        key = "nuts" if int(pm.__version__.split(".")[0]) >= 6 else "nuts_sampler_kwargs"
        assert calls[key] == user_kwargs
        assert calls[key] is not user_kwargs  # PyMC 6 merges target_accept into `nuts` in place


@pytest.mark.slow
@pytest.mark.parametrize("backend", ["pymc", "nutpie"])
def test_real_sampling_has_log_likelihood_and_no_future_warnings(backend):
    """End-to-end: tiny real run, deprecated `pm.sample` kwargs would raise via the warnings filter."""
    import warnings

    from impulso._arviz_compat import get_group_dataset

    sampler = NUTSSampler(draws=20, tune=20, chains=2, cores=1, random_seed=0, nuts_sampler=backend, progressbar=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        idata = sampler.sample(_observed_model())
    assert "y" in get_group_dataset(idata, "log_likelihood")
