"""Multi-season Premier League walk-forward evaluation (v0.3.0 P2)."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from tailbench.core.calibration import block_bootstrap_ci, paired_bootstrap_ci
from tailbench.prem.dixon_coles import evaluate_dixon_coles_paired_audit


def evaluate_multi_season_prem(
    df: pd.DataFrame,
    seasons: tuple[str, ...] = ("2122", "2223", "2324", "2425"),
    refit_days: int = 14,
) -> dict[str, object]:
    """Aggregate paired DC vs. Pinnacle Brier scores across multiple seasons."""
    dc_all: list[np.ndarray] = []
    psc_all: list[np.ndarray] = []
    blocks_all: list[np.ndarray] = []
    per_season = []

    for s in seasons:
        audit = evaluate_dixon_coles_paired_audit(df, target_season=s, refit_days=refit_days)
        dc_e = cast(np.ndarray, audit["dc_errors"])
        psc_e = cast(np.ndarray, audit["psc_prop_errors"])
        week_ids = cast(list[int], audit["week_ids"])
        w_ids = np.array([f"{s}_{w}" for w in week_ids])
        dc_all.append(dc_e)
        psc_all.append(psc_e)
        blocks_all.append(w_ids)
        per_season.append(
            {
                "season": s,
                "n": len(dc_e),
                "dc": round(float(dc_e.mean()), 4),
                "psc": round(float(psc_e.mean()), 4),
            }
        )

    dc_cat = np.concatenate(dc_all)
    psc_cat = np.concatenate(psc_all)
    blk_cat = np.concatenate(blocks_all)
    mean_d, lo_m, hi_m = paired_bootstrap_ci(dc_cat, psc_cat)
    _, lo_b, hi_b = block_bootstrap_ci(dc_cat - psc_cat, blk_cat)

    return {
        "n_matches": len(dc_cat),
        "dc_brier": round(float(dc_cat.mean()), 4),
        "psc_brier": round(float(psc_cat.mean()), 4),
        "diff": round(mean_d, 4),
        "match_ci": (round(lo_m, 4), round(hi_m, 4)),
        "block_ci": (round(lo_b, 4), round(hi_b, 4)),
        "per_season": per_season,
    }
