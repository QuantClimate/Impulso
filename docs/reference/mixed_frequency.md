# Mixed-Frequency VAR

`MixedFrequencyVAR` is a sibling estimator to `VAR` and `ConjugateVAR` for panels
whose series arrive at different frequencies, contain internal missing
observations, start on staggered dates, or end with a **ragged edge**
{cite:p}`schorfheideSong2015`.

Every endogenous series evolves at a shared base (highest) frequency in a
companion linear-Gaussian state space. Lower-frequency series link to that
latent path through linear temporal-aggregation rules (`Aggregation`) — point
observations / stocks (`"point"`), equal-weighted averages
(`"quarterly_average"`), cumulative flows (`"quarterly_sum"`), or
Mariano–Murasawa log-difference weights (`"mariano_murasawa"`,
{cite:t}`marianoMurasawa2003`). Estimation alternates an exact
Durbin–Koopman simulation smoother {cite:p}`durbinKoopman2002,koopmanDurbin2000`
with Impulso's conjugate Normal-Inverse-Wishart posterior (`NIWPrior`), updating
Minnesota tightness by Metropolis-within-Gibbs when `select=True`.

`MixedFrequencyVAR.fit` returns a `FittedMixedFrequencyVAR`, which subclasses
`FittedVAR`: structural identification, impulse responses, variance
decompositions, historical decompositions, and Granger causality work unchanged,
while `latent_series()`, `nowcast()`, and `forecast()` propagate full filtering
and ragged-edge uncertainty.

```{eval-rst}
.. currentmodule:: impulso.mixed_frequency

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Aggregation
   MixedFrequencyData
   MixedFrequencyVAR
   FittedMixedFrequencyVAR

.. currentmodule:: impulso.results

.. autosummary::
   :toctree: generated/
   :nosignatures:

   LatentSeriesResult
```
