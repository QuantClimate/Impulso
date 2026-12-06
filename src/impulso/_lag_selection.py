"""OLS-based lag order selection using information criteria."""

import numpy as np
import pandas as pd

from impulso._design import build_lag_design_matrix
from impulso.data import VARData
from impulso.results import LagOrderResult


def select_lag_order(data: VARData, max_lags: int = 12) -> LagOrderResult:
    """Select optimal VAR lag order using AIC, BIC, and Hannan-Quinn.

    Uses OLS estimation (fast) to compute information criteria for each
    candidate lag order from 1 to max_lags. Every candidate is fitted on the
    same last `T - max_lags` observations, so the criteria are comparable
    (Lütkepohl 2005, §4.3; as statsmodels' `VAR.select_order`).

    Args:
        data: VARData instance.
        max_lags: Maximum number of lags to evaluate.

    Returns:
        LagOrderResult with optimal lag orders and full criteria table.

    Raises:
        ValueError: If the largest model has at least as many regressors as
            the `T - max_lags` estimation rows; its residual covariance is
            then singular and `max_lags` would always win.
    """
    y, exog = data.endog, data.exog
    T, n = y.shape
    k = 0 if exog is None else exog.shape[1]
    if T - max_lags <= 1 + n * max_lags + k:
        raise ValueError(
            f"max_lags={max_lags} leaves {T - max_lags} observations for {1 + n * max_lags + k} regressors per "
            "equation; lower max_lags or use a longer sample"
        )

    results = []
    for p in range(1, max_lags + 1):
        start = max_lags - p
        Y, x_lag, x_exog = build_lag_design_matrix(y[start:], p, None if exog is None else exog[start:])
        T_eff = Y.shape[0]
        X_parts = [np.ones((T_eff, 1)), x_lag]  # intercept + lag-major regressors
        if x_exog is not None:
            X_parts.append(x_exog)
        X = np.hstack(X_parts)  # (T_eff, 1 + n*p + k)

        # OLS
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        resid = Y - X @ beta
        sigma = (resid.T @ resid) / T_eff

        # Log determinant of residual covariance
        sign, logdet = np.linalg.slogdet(sigma)
        if sign <= 0:
            logdet = np.inf

        k_params = X.shape[1] * n  # total parameters
        aic = logdet + 2 * k_params / T_eff
        bic = logdet + np.log(T_eff) * k_params / T_eff
        hq = logdet + 2 * np.log(np.log(T_eff)) * k_params / T_eff

        results.append({"lag": p, "aic": aic, "bic": bic, "hq": hq})

    table = pd.DataFrame(results).set_index("lag")

    return LagOrderResult(
        aic=int(table["aic"].idxmin()),
        bic=int(table["bic"].idxmin()),
        hq=int(table["hq"].idxmin()),
        criteria_table=table,
    )
