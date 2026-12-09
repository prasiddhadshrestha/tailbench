"""v0.2.0 Priority 1 statistical validity tests (paired/block CIs, de-vigging, tau admissibility)."""

import pandas as pd
import pytest

from tailbench.core.calibration import block_bootstrap_ci, paired_bootstrap_ci
from tailbench.prem.dixon_coles import evaluate_dixon_coles_paired_audit
from tailbench.prem.market import run_paper_betting


def test_paired_and_block_bootstrap_ci():
    mean_d, lo_d, hi_d = paired_bootstrap_ci([0.6, 0.5, 0.7], [0.5, 0.5, 0.6], n_boot=500)
    assert lo_d <= mean_d <= hi_d
    mean_b, lo_b, hi_b = block_bootstrap_ci([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1], n_boot=500)
    assert lo_b <= mean_b <= hi_b


@pytest.mark.slow
def test_dixon_coles_tau_admissibility_no_clipping():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    audit = evaluate_dixon_coles_paired_audit(df, target_season="2425", refit_days=7)
    assert audit["tau_clip_count"] == 0
    assert audit["min_grid_total"] > 0.995


@pytest.mark.slow
def test_market_roi_has_bootstrap_ci():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    res = run_paper_betting(df, target_season="2425", odds_prefix="PSC", min_edge=0.05)
    assert res.roi_ci_low_pct < res.roi_ci_high_pct
    assert res.compounded_ci_low_pct < res.compounded_ci_high_pct
