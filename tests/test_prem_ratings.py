"""Unit tests for walk-forward Premier League ratings."""

import pandas as pd

from tailbench.prem.ratings import evaluate_walk_forward, poisson_1x2


def test_poisson_1x2_sums_to_one():
    ph, pd_p, pa = poisson_1x2(1.8, 0.9)
    assert abs((ph + pd_p + pa) - 1.0) < 1e-6
    assert ph > pa


def test_walk_forward_beats_frozen_baseline():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    frozen = evaluate_walk_forward(df, target_season="2425", half_life_days=None)
    wf_90 = evaluate_walk_forward(df, target_season="2425", half_life_days=90.0)
    assert frozen.n_matches == 380
    assert wf_90.model_brier < frozen.model_brier
