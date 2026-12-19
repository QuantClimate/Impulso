# Mixed-frequency and ragged-edge BVAR is a sibling estimator with a Durbin–Koopman smoother

We add mixed-frequency and missing-data Bayesian VAR estimation (Schorfheide & Song 2015) as a sibling data container (`MixedFrequencyData`) and estimator (`MixedFrequencyVAR`) returning `FittedMixedFrequencyVAR(FittedVAR)`, backed by a pure-NumPy/SciPy Durbin–Koopman simulation smoother (`_simulation_smoother`) and conjugate Gibbs sampler (`_mf_sampler`).

## Considered options

- **Relax `VARData` to allow `NaN`s** — rejected: `VARData`'s finite-only invariant is load-bearing across `VAR`, `ConjugateVAR`, `select_lag_order`, stationarity pretests, residuals, and posterior predictive checks. Allowing `NaN`s in `VARData` would force defensive missingness checks into every downstream consumer and blur the contract for balanced single-frequency pipelines.
- **Impute missing observations inside a PyMC graph via NUTS** — rejected: latent high-frequency paths add `O(T * n_low)` tightly correlated continuous latents with exact equality constraints (`R_t = 0`), which HMC/NUTS explores poorly and slowly. A conjugate blocked Gibbs sampler with a univariate Koopman–Durbin / Durbin–Koopman simulation smoother draws the entire `(T, n)` latent path in one exact block in milliseconds while enforcing every temporal-aggregation identity to machine precision.
- **Return a bare `FittedVAR` anchored on posterior-median latent paths** — rejected: while downstream `IdentifiedVAR` consumes the plug-in median `VARData` for in-sample decompositions (matching ADR-0016's latent-series convention), forecast-side methods (`forecast()`, `conditional_forecast()`, and `structural_scenario()`) must propagate each posterior draw from its *own* terminal latent lags `y_latent[:, :, -p:, :]` so short-horizon bands honestly reflect filtering and ragged-edge uncertainty. Teaching `deterministic_forecast_path` to consume `y_latent` when present gives all three forecast-side methods this behaviour automatically while `FittedMixedFrequencyVAR(FittedVAR)` adds `latent_series()`, `nowcast()`, and `mf_data`-aware `from_posterior()`.

## Consequences

- `VARData` remains strictly finite and untouched; `MixedFrequencyData` owns missingness (`NaN` allowed, `+/-inf` rejected), temporal `Aggregation` rules, and ragged-edge inspection (`missing_summary`, `ragged_edge_start`).
- The Durbin–Koopman simulation smoother (`_simulation_smoother.py`) uses Koopman & Durbin (2000) univariate sequential updates and score-vector (`r_t`) backward smoothing, avoiding matrix inversions on singular `P_{t|t-1}` (rank-deficient companion `Q`) and exact zero-noise observations (`R_t = 0`).
- On complete all-point data, `MixedFrequencyVAR` matches `ConjugateVAR`'s `T - p` transition likelihood and NIW posterior directly.
- The state-space smoother engine is self-contained and cleanly positioned to back future soft-conditioning and large-horizon extensions of the ADPRR scenario engine (ADR-0005).
