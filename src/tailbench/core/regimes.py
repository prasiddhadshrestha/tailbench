"""Market correlation regime shifts and CAPM Beta regression."""

from __future__ import annotations

import numpy as np
import pandas as pd


def correlation_regime_shift(
    rets: pd.DataFrame,
    asset_a: str = "SPY",
    asset_b: str = "TLT",
    calm_end: str = "2019-12-31",
    crash_start: str = "2022-01-01",
    crash_end: str = "2022-12-31",
) -> dict[str, float]:
    """Compare pairwise correlation in calm 2015-2019 vs. 2022 rate-shock regime."""
    calm = rets.loc[:calm_end]
    crash = rets.loc[crash_start:crash_end]
    corr_calm = float(calm[asset_a].corr(calm[asset_b]))
    corr_crash = float(crash[asset_a].corr(crash[asset_b]))
    return {
        "calm_corr": round(corr_calm, 4),
        "crash_2022_corr": round(corr_crash, 4),
        "delta": round(corr_crash - corr_calm, 4),
    }


def capm_beta(asset_rets: np.ndarray | pd.Series, market_rets: np.ndarray | pd.Series) -> float:
    """Compute OLS linear regression slope (Beta = Cov(asset, market) / Var(market))."""
    x = np.asarray(market_rets, dtype=float)
    y = np.asarray(asset_rets, dtype=float)
    var_x = float(np.var(x, ddof=1))
    if var_x <= 0:
        raise ValueError("market variance must be positive")
    # WHY: np.cov(x, y) returns [[Var(x), Cov(x,y)], [Cov(y,x), Var(y)]]; [0, 1] is Cov(x, y).
    cov_xy = float(np.cov(x, y, ddof=1)[0, 1])
    return round(cov_xy / var_x, 4)
