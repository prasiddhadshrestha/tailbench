"""Unit tests for joint Dixon-Coles Poisson model."""

import pandas as pd
import pytest

from tailbench.prem.dixon_coles import (
    dixon_coles_1x2,
    evaluate_dixon_coles_paired_audit,
    evaluate_dixon_coles_walk_forward,
)
from tailbench.prem.ratings import evaluate_walk_forward


def test_dixon_coles_1x2_sums_to_one():
    ph, pd_p, pa = dixon_coles_1x2(1.5, 1.1, rho=-0.08)
    assert abs((ph + pd_p + pa) - 1.0) < 1e-6


@pytest.mark.slow
def test_paired_audit_skips_nan_odds():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet").copy()
    mask = df["Season"] == "2425"
    first_idx = df[mask].index[0]
    df.loc[first_idx, "PSCH"] = float("nan")
    audit = evaluate_dixon_coles_paired_audit(df, target_season="2425", refit_days=30)
    assert len(audit["dc_errors"]) == 379
    assert len(audit["psc_prop_errors"]) == 379


@pytest.mark.slow
def test_dixon_coles_beats_independent_ratings():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    indep = evaluate_walk_forward(df, target_season="2425", half_life_days=180.0)
    dc = evaluate_dixon_coles_walk_forward(df, target_season="2425", half_life_days=180.0)
    assert dc.n_matches == 380
    assert dc.model_brier <= indep.model_brier
