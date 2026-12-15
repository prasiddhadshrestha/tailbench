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


def paired_bootstrap_ci(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap CI for paired mean difference mean(a - b)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)


def block_bootstrap_ci(
    values: np.ndarray | list[float],
    blocks: np.ndarray | list[int] | list[str],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster/block bootstrap CI resampling whole blocks (e.g., matchweeks) with replacement."""
    vals = np.asarray(values, dtype=float)
    blk = np.asarray(blocks)
    unique_blocks = np.unique(blk)
    # WHY: Resample whole correlated blocks (7d/matchweeks) so error bars stay honest, not narrow.
    groups = [vals[blk == b] for b in unique_blocks]
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    n_blk = len(groups)
    for i in range(n_boot):
        picked = rng.integers(0, n_blk, size=n_blk)
        sample = np.concatenate([groups[j] for j in picked])
        boot_means[i] = sample.mean()
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return float(vals.mean()), lo, hi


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
        # WHY: Strict < hi avoids double-counting edges; final bin uses <= hi to include p == 1.0.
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
