"""v0.3.0 P2 tests: multi-season Prem evaluation & historical block bootstrap."""

import pandas as pd
import pytest

from tailbench.prem.multiseason import evaluate_multi_season_prem
from tailbench.quant.block_bootstrap import historical_block_bootstrap_21d


def test_historical_block_bootstrap_outputs_ordered_tail_risk():
    rets = pd.read_parquet("data/harvested/quant_daily_returns.parquet")
    res = historical_block_bootstrap_21d(rets, n_paths=5000, block_len=5, seed=7)
    assert res["cvar_99"] <= res["var_99"] <= res["var_95"] < 0.0


@pytest.mark.slow
def test_multi_season_prem_runs_cleanly():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    res = evaluate_multi_season_prem(df, seasons=("2324", "2425"), refit_days=14)
    assert res["n_matches"] == 760
    assert res["block_ci"][0] < res["block_ci"][1]
