"""Controlled synthetic regime-shift generator and EWMA adaptation trade-off lab (v0.3.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from tailbench.quant.tail_risk import christoffersen_ind_test


@dataclass(frozen=True)
class SyntheticEwmaSummary:
    lam: float
    avg_breaks: float
    expected_breaks: float
    avg_n11: float
    detection_delay_days: float
    recovery_days: float
    spike_overshoot_pct: float


def generate_regime_series(
    seed: int = 42, inject_spikes: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 1,500-day return series with known volatility regimes: 1% -> 3% -> 1%."""
    rng = np.random.default_rng(seed)
    true_sigma = np.concatenate(
        [
            np.full(500, 0.01),
            np.full(500, 0.03),
            np.full(500, 0.01),
        ]
    )
    returns = rng.normal(0.0, true_sigma)
    if inject_spikes:
        for idx in (150, 350, 1250):
            returns[idx] = -0.045
    return returns, true_sigma


def evaluate_ewma_lambda(
    lambdas: tuple[float, ...] = (0.80, 0.90, 0.94, 0.97, 0.99),
    n_seeds: int = 300,
    alpha: float = 0.01,
) -> list[SyntheticEwmaSummary]:
    """Sweep EWMA decay lambda across controlled regime shifts and isolated noise spikes."""
    z_cut = float(norm.ppf(alpha))
    results: list[SyntheticEwmaSummary] = []

    for lam in lambdas:
        breaks_list, n11_list, det_list, rec_list, spike_list = [], [], [], [], []
        for s in range(n_seeds):
            rets, _ = generate_regime_series(seed=s, inject_spikes=True)
            ewma_var = 0.01**2
            sigmas = np.empty(len(rets), dtype=float)
            hits: list[int] = []

            for i in range(len(rets)):
                if i > 0:
                    # WHY: Uses yesterday's shock (i - 1) for zero lookahead; lam trades lag vs noise.
                    ewma_var = lam * ewma_var + (1.0 - lam) * (rets[i - 1] ** 2)
                sig = math.sqrt(max(ewma_var, 1e-12))
                sigmas[i] = sig
                hits.append(1 if rets[i] < z_cut * sig else 0)

            breaks_list.append(sum(hits))
            _, _, n11 = christoffersen_ind_test(hits)
            n11_list.append(n11)

            # Detection delay after day 500 shift (1% -> 3%): days until sigma >= 2.0%
            det_idx = np.where(sigmas[500:1000] >= 0.02)[0]
            det_list.append(float(det_idx[0]) if len(det_idx) > 0 else 500.0)

            # Recovery time after day 1000 shift (3% -> 1%): days until sigma <= 1.5%
            rec_idx = np.where(sigmas[1000:] <= 0.015)[0]
            rec_list.append(float(rec_idx[0]) if len(rec_idx) > 0 else 500.0)

            # False-alarm overshoot the day after isolated -4.5% spike at day 150 (true sigma=1.0%)
            spike_list.append((sigmas[151] - 0.01) * 100.0)

        results.append(
            SyntheticEwmaSummary(
                lam=lam,
                avg_breaks=round(float(np.mean(breaks_list)), 2),
                expected_breaks=round(1500 * alpha, 1),
                avg_n11=round(float(np.mean(n11_list)), 2),
                detection_delay_days=round(float(np.mean(det_list)), 1),
                recovery_days=round(float(np.mean(rec_list)), 1),
                spike_overshoot_pct=round(float(np.mean(spike_list)), 2),
            )
        )
    return results
