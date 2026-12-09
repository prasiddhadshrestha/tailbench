"""Unit tests for walk-forward paper-betting market check."""

import pandas as pd
import pytest

from tailbench.prem.market import run_paper_betting


@pytest.mark.slow
def test_paper_betting_runs_cleanly_on_2425():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    res = run_paper_betting(df, target_season="2425", odds_prefix="PSC", min_edge=0.05)
    assert res.n_bets > 0
    assert res.final_bankroll > 0.0
