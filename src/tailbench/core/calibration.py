"""Bootstrap confidence intervals and probability calibration curves."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationBin:
    bin_range: str
    count: int
    mean_pred: float
    actual_rate: float


def bootstrap_ci(
    values: np.ndarray | list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via nonparametric percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return float(arr.mean()), lo, hi


def calibration_bins(
    probs: np.ndarray | list[float],
    outcomes: np.ndarray | list[float],
    n_bins: int = 5,
) -> list[CalibrationBin]:
    """Group predicted probabilities into bins and compare against empirical hit rates."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        bins.append(
            CalibrationBin(
                bin_range=f"{int(lo * 100)}-{int(hi * 100)}%",
                count=int(mask.sum()),
                mean_pred=round(float(p[mask].mean()), 4),
                actual_rate=round(float(y[mask].mean()), 4),
            )
        )
    return bins
