"""v0.2.0 Priority 2 tests: Christoffersen independence & exception severity."""

import pandas as pd

from tailbench.quant.tail_risk import backtest_var_models, christoffersen_ind_test


def test_christoffersen_catches_clustered_breaks():
    # 10 breaks all clustered back-to-back out of 250 days
    hits = [0] * 100 + [1] * 10 + [0] * 140
    _, p_ind, n11 = christoffersen_ind_test(hits)
    assert n11 == 9
    assert p_ind < 0.001


def test_christoffersen_passes_spread_out_breaks():
    hits = [1 if i in {20, 80, 150, 220} else 0 for i in range(250)]
    _, p_ind, n11 = christoffersen_ind_test(hits)
    assert n11 == 0
    assert p_ind > 0.5


def test_backtest_records_severity_and_independence():
    rets = pd.read_parquet("data/harvested/quant_daily_returns.parquet")
    res = backtest_var_models(rets, "2022-01-01", "2022-12-31", alpha=0.01)
    assert res[0].max_excess_pct > res[0].avg_excess_pct > 0.0
    assert 0.0 <= res[-1].binom_p_value <= 1.0
