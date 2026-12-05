"""Unit tests for core calibration, bootstrap CIs, and regime shifts."""

import numpy as np
import pandas as pd

from tailbench.core.calibration import bootstrap_ci, calibration_bins
from tailbench.core.regimes import capm_beta, correlation_regime_shift


def test_bootstrap_ci_brackets_mean():
    mean, lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=500, seed=7)
    assert lo <= mean <= hi


def test_calibration_bins_computes_hit_rates():
    bins = calibration_bins([0.1, 0.15, 0.85, 0.9], [0, 0, 1, 1], n_bins=5)
    assert len(bins) == 2
    assert bins[0].actual_rate == 0.0
    assert bins[1].actual_rate == 1.0


def test_regime_shift_and_beta_on_harvested_returns():
    rets = pd.read_parquet("data/harvested/quant_daily_returns.parquet")
    shift = correlation_regime_shift(rets, "SPY", "TLT")
    assert shift["calm_corr"] < 0.0
    assert shift["crash_2022_corr"] > shift["calm_corr"]
    beta_qqq = capm_beta(rets["QQQ"], rets["SPY"])
    beta_tlt = capm_beta(rets["TLT"], rets["SPY"])
    assert beta_qqq > 1.0
    assert abs(beta_tlt) < 0.5
    assert np.isfinite(beta_qqq)
