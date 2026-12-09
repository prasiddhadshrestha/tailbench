"""Historical block bootstrap vs. parametric Monte Carlo tail risk (v0.3.0 P2)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def historical_block_bootstrap_21d(
    rets: pd.DataFrame,
    n_paths: int = 50_000,
    block_len: int = 5,
    horizon_days: int = 21,
    seed: int = 42,
) -> dict[str, float]:
    """Resample contiguous real trading-day blocks (e.g. 5-day weeks) to build 21-day paths."""
    port = rets.mean(axis=1).sort_index().to_numpy(dtype=float)
    n_blocks_needed = int(np.ceil(horizon_days / block_len))
    max_start = len(port) - block_len

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start + 1, size=(n_paths, n_blocks_needed))
    offsets = np.arange(block_len)[None, None, :]
    sampled = port[starts[:, :, None] + offsets].reshape(n_paths, n_blocks_needed * block_len)[
        :, :horizon_days
    ]

    cum_ret = np.prod(1.0 + sampled, axis=1) - 1.0
    q95 = float(np.quantile(cum_ret, 0.05))
    q99 = float(np.quantile(cum_ret, 0.01))
    cvar95 = float(cum_ret[cum_ret <= q95].mean())
    cvar99 = float(cum_ret[cum_ret <= q99].mean())
    return {
        "n_paths": n_paths,
        "block_len": block_len,
        "var_95": round(q95, 4),
        "cvar_95": round(cvar95, 4),
        "var_99": round(q99, 4),
        "cvar_99": round(cvar99, 4),
    }
