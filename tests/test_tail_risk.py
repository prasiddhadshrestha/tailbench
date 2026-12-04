"""Unit tests for Kupiec POF test and rolling VaR backtester."""

import pandas as pd

from tailbench.quant.tail_risk import backtest_var_models, kupiec_pof_test


def test_kupiec_rejects_excessive_breaks():
    _, p_val, rejected = kupiec_pof_test(n_breaks=15, n_total=250, alpha=0.01)
    assert p_val < 0.001
    assert rejected is True


def test_kupiec_accepts_calibrated_breaks():
    _, p_val, rejected = kupiec_pof_test(n_breaks=12, n_total=250, alpha=0.05)
    assert p_val > 0.5
    assert rejected is False


def test_backtest_runs_on_harvested_returns():
    rets = pd.read_parquet("data/harvested/quant_daily_returns.parquet")
    res = backtest_var_models(rets, start_date="2020-01-01", end_date="2020-12-31", alpha=0.01)
    assert len(res) == 4
    assert res[0].n_days > 240
