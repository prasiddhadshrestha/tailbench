"""Walk-forward Normal vs. Student-t VaR backtesting and Kupiec POF test."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, norm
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
    binom_p_value: float = 1.0
    ind_p_value: float = 1.0
    cc_p_value: float = 1.0
    clustered_breaks: int = 0
    avg_excess_pct: float = 0.0
    max_excess_pct: float = 0.0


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


def christoffersen_ind_test(hits: list[int]) -> tuple[float, float, int]:
    """Christoffersen (1998) independence LR test for clustered VaR exceptions."""
    if len(hits) < 2:
        return 0.0, 1.0, 0
    n00 = n01 = n10 = n11 = 0
    for prev, cur in itertools.pairwise(hits):
        if prev == 0 and cur == 0:
            n00 += 1
        elif prev == 0 and cur == 1:
            n01 += 1
        elif prev == 1 and cur == 0:
            n10 += 1
        else:
            n11 += 1

    def _safe_ll(n_zero: int, n_one: int, p: float) -> float:
        out = 0.0
        if n_zero > 0:
            out += n_zero * math.log(max(1.0 - p, 1e-12))
        if n_one > 0:
            out += n_one * math.log(max(p, 1e-12))
        return out

    total = n00 + n01 + n10 + n11
    pi = (n01 + n11) / total
    pi0 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi1 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0

    ll_indep = _safe_ll(n00 + n10, n01 + n11, pi)
    ll_markov = _safe_ll(n00, n01, pi0) + _safe_ll(n10, n11, pi1)
    lr_ind = max(0.0, -2.0 * (ll_indep - ll_markov))
    p_ind = float(1.0 - chi2.cdf(lr_ind, df=1))
    return lr_ind, p_ind, n11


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

    names = [
        "Normal",
        f"Student-t(df={int(df_t)})",
        "EWMA Normal",
        f"EWMA Student-t(df={int(df_t)})",
    ]
    hits_map: dict[str, list[int]] = {n: [] for n in names}
    excess_map: dict[str, list[float]] = {n: [] for n in names}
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
        cutoffs = {
            names[0]: mu + z_norm * sigma,
            names[1]: mu + z_t * sigma,
            names[2]: mu + z_norm * sigma_ewma,
            names[3]: mu + z_t * sigma_ewma,
        }
        for name, cutoff in cutoffs.items():
            broke = 1 if r_today < cutoff else 0
            hits_map[name].append(broke)
            if broke:
                excess_map[name].append((cutoff - r_today) * 100.0)
        n_days += 1

    results: list[KupiecResult] = []
    for name in names:
        hits = hits_map[name]
        breaks = sum(hits)
        lr_uc, p_val, rejected_uc = kupiec_pof_test(breaks, n_days, alpha=alpha)
        p_binom = float(binomtest(breaks, n_days, p=alpha).pvalue)
        lr_ind, p_ind, clustered = christoffersen_ind_test(hits)
        p_cc = float(1.0 - chi2.cdf(lr_uc + lr_ind, df=2))
        ex = excess_map[name]
        results.append(
            KupiecResult(
                model=name,
                alpha=alpha,
                n_days=n_days,
                n_breaks=breaks,
                expected_breaks=round(n_days * alpha, 1),
                break_rate_pct=round(100.0 * breaks / n_days, 2),
                p_value=round(p_val, 4),
                rejected=rejected_uc or (p_cc < 0.05),
                binom_p_value=round(p_binom, 4),
                ind_p_value=round(p_ind, 4),
                cc_p_value=round(p_cc, 4),
                clustered_breaks=clustered,
                avg_excess_pct=round(float(np.mean(ex)), 2) if ex else 0.0,
                max_excess_pct=round(float(np.max(ex)), 2) if ex else 0.0,
            )
        )
    return results
