"""Walk-forward Normal vs. Student-t VaR backtesting and Kupiec POF test."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from scipy.stats import t as student_t


@dataclass(frozen=True)
class KupiecResult:
    model: str
    alpha: float
    n_days: int
    n_breaks: int
    expected_breaks: float
    break_rate_pct: float
    p_value: float
    rejected: bool


def kupiec_pof_test(n_breaks: int, n_total: int, alpha: float = 0.05) -> tuple[float, float, bool]:
    """Kupiec Proportion-of-Failures likelihood-ratio test (chi2 df=1)."""
    if n_total <= 0:
        raise ValueError("n_total must be positive")
    p_hat = min(max(n_breaks / n_total, 1e-9), 1.0 - 1e-9)
    ll_null = (n_total - n_breaks) * math.log(1.0 - alpha) + n_breaks * math.log(alpha)
    ll_alt = (n_total - n_breaks) * math.log(1.0 - p_hat) + n_breaks * math.log(p_hat)
    lr = max(0.0, -2.0 * (ll_null - ll_alt))
    p_val = float(1.0 - chi2.cdf(lr, df=1))
    return lr, p_val, p_val < 0.05


def backtest_var_models(
    rets: pd.DataFrame,
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    alpha: float = 0.05,
    window: int = 252,
    df_t: float = 4.0,
    ewma_decay: float = 0.94,
) -> list[KupiecResult]:
    """Run leak-free rolling & EWMA VaR backtest for Normal vs. Student-t portfolios."""
    port = rets.mean(axis=1).sort_index()
    dates = port.index
    vals = port.to_numpy(dtype=float)

    z_norm = float(norm.ppf(alpha))
    t_scale = math.sqrt(df_t / (df_t - 2.0))
    z_t = float(student_t.ppf(alpha, df=df_t) / t_scale)

    counts = {"Normal": 0, f"Student-t(df={int(df_t)})": 0, "EWMA Normal": 0, f"EWMA Student-t(df={int(df_t)})": 0}
    n_days = 0

    ewma_var = float(np.var(vals[:window], ddof=1))
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) if end_date else dates[-1]

    for i in range(window, len(vals)):
        hist = vals[i - window : i]
        mu = float(np.mean(hist))
        sigma = float(np.std(hist, ddof=1))
        ewma_var = ewma_decay * ewma_var + (1.0 - ewma_decay) * ((vals[i - 1] - mu) ** 2)
        sigma_ewma = math.sqrt(max(ewma_var, 1e-12))

        dt = dates[i]
        if dt < start_ts or dt > end_ts:
            continue

        r_today = vals[i]
        if r_today < mu + z_norm * sigma:
            counts["Normal"] += 1
        if r_today < mu + z_t * sigma:
            counts[f"Student-t(df={int(df_t)})"] += 1
        if r_today < mu + z_norm * sigma_ewma:
            counts["EWMA Normal"] += 1
        if r_today < mu + z_t * sigma_ewma:
            counts[f"EWMA Student-t(df={int(df_t)})"] += 1
        n_days += 1

    results: list[KupiecResult] = []
    for name, breaks in counts.items():
        _, p_val, rejected = kupiec_pof_test(breaks, n_days, alpha=alpha)
        results.append(
            KupiecResult(
                model=name,
                alpha=alpha,
                n_days=n_days,
                n_breaks=breaks,
                expected_breaks=round(n_days * alpha, 1),
                break_rate_pct=round(100.0 * breaks / n_days, 2),
                p_value=round(p_val, 4),
                rejected=rejected,
            )
        )
    return results
