"""Reproduce every core headline number in README.md from committed parquet data."""

from __future__ import annotations

import pandas as pd

from tailbench.core.regimes import correlation_regime_shift
from tailbench.prem.market import run_paper_betting
from tailbench.prem.multiseason import evaluate_multi_season_prem
from tailbench.quant.block_bootstrap import historical_block_bootstrap_21d
from tailbench.quant.synthetic import evaluate_ewma_lambda
from tailbench.quant.tail_risk import backtest_var_models


def main() -> None:
    prem = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    rets = pd.read_parquet("data/harvested/quant_daily_returns.parquet")

    print("=== 1. Multi-Season Premier League (2122-2425, 1,520 matches) ===")
    ms = evaluate_multi_season_prem(prem)
    print(ms)

    print("\n=== 2. 2024-25 Paper Betting (380 matches, 5% vs 10% min_edge) ===")
    for prefix in ("PSC", "B365"):
        for edge in (0.05, 0.10):
            s = run_paper_betting(prem, target_season="2425", odds_prefix=prefix, min_edge=edge)
            print(
                f"{prefix} edge={edge:.2f}: flat={s.roi_pct:+.2f}% "
                f"[{s.roi_ci_low_pct:+.2f}%, {s.roi_ci_high_pct:+.2f}%] | "
                f"comp={s.compounded_return_pct:+.1f}% "
                f"[{s.compounded_ci_low_pct:+.1f}%, {s.compounded_ci_high_pct:+.1f}%]"
            )

    print("\n=== 3. Equal-Weight 4-ETF (SPY/QQQ/TLT/GLD) 99% VaR Backtests ===")
    for label, start, end in (
        ("2022 Rate Shock", "2022-01-01", "2022-12-31"),
        ("2020 COVID", "2020-01-01", "2020-12-31"),
        ("2020-2026 Full", "2020-01-01", "2026-12-31"),
    ):
        print(f"-- {label} --")
        for row in backtest_var_models(rets, start_date=start, end_date=end, alpha=0.01):
            print(row)

    print("\n=== 4. Historical Block Bootstrap (5-day blocks, 21-day horizon, 50k paths) ===")
    print("2015-2019:", historical_block_bootstrap_21d(rets.loc[:"2019-12-31"]))
    print("2015-2026:", historical_block_bootstrap_21d(rets))

    print("\n=== 5. SPY vs TLT Correlation Regime Shift ===")
    print(correlation_regime_shift(rets))

    print("\n=== 6. Synthetic EWMA Lambda Sweep (300 seeds) ===")
    for row in evaluate_ewma_lambda():
        print(row)


if __name__ == "__main__":
    main()
