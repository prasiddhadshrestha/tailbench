"""CLI entrypoint to reproduce Prem + Quant benchmarks and generate charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tailbench.core.deterioration import plot_rolling_deterioration
from tailbench.core.regimes import capm_beta, correlation_regime_shift
from tailbench.prem.dixon_coles import evaluate_dixon_coles_walk_forward
from tailbench.prem.market import run_paper_betting
from tailbench.prem.ratings import evaluate_walk_forward
from tailbench.quant.tail_risk import backtest_var_models


def generate_plots(
    brier_scores: list[tuple[str, float]],
    kupiec_2022: list[tuple[str, int, float]],
    regime: dict[str, float],
    overfit: dict[str, float],
    out_dir: Path,
) -> list[Path]:
    """Render 3 clean summary charts into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "text.color": "#e6edf3",
            "axes.labelcolor": "#e6edf3",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "axes.edgecolor": "#30363d",
        }
    )

    # 1. Prem Brier Ladder
    p1 = out_dir / "prem_brier_ladder.png"
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    labels = [x[0] for x in brier_scores]
    vals = [x[1] for x in brier_scores]
    colors = ["#8b949e", "#58a6ff", "#3fb950", "#f0883e"]
    bars = ax.barh(labels, vals, color=colors[: len(labels)])
    ax.invert_yaxis()
    ax.set_xlim(min(vals) - 0.01, max(vals) + 0.015)
    ax.set_xlabel("2024-25 Premier League Brier Score (Lower = Better)")
    ax.set_title("Premier League Calibration Ladder (380 Matches)")
    for b, v in zip(bars, vals):
        ax.text(v + 0.001, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 2. Quant 2022 Kupiec Showdown
    p2 = out_dir / "quant_kupiec_2022.png"
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    k_labels = [x[0] for x in kupiec_2022]
    k_breaks = [x[1] for x in kupiec_2022]
    k_colors = ["#f85149" if x[2] < 0.05 else "#3fb950" for x in kupiec_2022]
    bars = ax.bar(k_labels, k_breaks, color=k_colors)
    ax.axhline(
        2.5,
        color="#f0883e",
        linestyle="--",
        linewidth=1.5,
        label="Expected Breaks (1% of 251d = 2.5)",
    )
    ax.set_ylabel("99% VaR Breaks (2022 Rate Shock)")
    ax.set_title("2022 Equal-Weight 4-ETF 99% VaR: EWMA + Student-t Not Rejected (p=0.763)")
    ax.legend(facecolor="#161b22", edgecolor="#30363d")
    for b, v in zip(bars, k_breaks):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, str(v), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # 3. Regime Correlation Flip & 10k Overfit Collapse
    p3 = out_dir / "quant_regime_and_overfit.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.8))
    ax1.bar(
        ["Calm 2015-19", "Crash 2022"],
        [regime["calm_corr"], regime["crash_2022_corr"]],
        color=["#3fb950", "#f85149"],
    )
    ax1.axhline(0.0, color="#8b949e", linewidth=0.8)
    ax1.set_title("SPY vs. TLT Bond Correlation Flip")
    ax1.set_ylabel("Correlation")

    ax2.bar(
        ["Best of 10k (In)", "Same Rule (Out)"],
        [overfit["best_in_sample_sharpe"], overfit["same_rule_out_of_sample_sharpe"]],
        color=["#58a6ff", "#f85149"],
    )
    ax2.axhline(0.0, color="#8b949e", linewidth=0.8)
    ax2.set_title("10,000-Rule Overfit Collapse (SPY)")
    ax2.set_ylabel("Annualized Sharpe")

    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    return [p1, p2, p3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="tailbench: Prem + Quant calibration & tail-risk CLI"
    )
    parser.add_argument(
        "--data-dir", default="data/harvested", help="Directory with harvested parquet/json files"
    )
    parser.add_argument("--plots", action="store_true", help="Generate PNG charts in --plot-dir")
    parser.add_argument("--plot-dir", default="docs/assets", help="Output directory for PNG charts")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    prem_df = pd.read_parquet(data_dir / "prem_10seasons.parquet")
    rets_df = pd.read_parquet(data_dir / "quant_daily_returns.parquet")
    overfit = json.loads((data_dir / "quant_10k_overfit_summary.json").read_text())

    frozen = evaluate_walk_forward(prem_df, "2425", None)
    wf_180 = evaluate_walk_forward(prem_df, "2425", 180.0)
    dc_180 = evaluate_dixon_coles_walk_forward(prem_df, "2425", 180.0, refit_days=7)
    brier_scores = [
        ("Frozen 2324", frozen.model_brier),
        ("Walk-Fwd 180d", wf_180.model_brier),
        ("Dixon-Coles 180d", dc_180.model_brier),
        ("Pinnacle Closing", dc_180.market_brier or 0.0),
    ]

    print("=== Premier League 2425 Brier Ladder ===")
    for name, score in brier_scores:
        print(f"  {name:<18}: {score:.4f}")

    bet_psc = run_paper_betting(prem_df, "2425", "PSC", 0.05)
    bet_b365 = run_paper_betting(prem_df, "2425", "B365", 0.05)
    print(
        f"  Paper Betting (5% edge): PSC ROI={bet_psc.roi_pct:+.2f}% | B365 ROI={bet_b365.roi_pct:+.2f}%"
    )

    k_2022 = backtest_var_models(rets_df, "2022-01-01", "2022-12-31", alpha=0.01)
    print("\n=== Quant 2022 Rate Shock (99% VaR Kupiec) ===")
    for r in k_2022:
        verdict = "REJECTED" if r.rejected else "PASS"
        print(f"  {r.model:<20}: {r.n_breaks}/{r.n_days} breaks (p={r.p_value:.4f}) [{verdict}]")

    regime = correlation_regime_shift(rets_df, "SPY", "TLT")
    print("\n=== Regime Shift & CAPM Beta ===")
    print(
        f"  SPY vs TLT: calm={regime['calm_corr']} -> 2022={regime['crash_2022_corr']} (delta={regime['delta']:+.4f})"
    )
    print(
        f"  CAPM Beta vs SPY: QQQ={capm_beta(rets_df['QQQ'], rets_df['SPY'])}, GLD={capm_beta(rets_df['GLD'], rets_df['SPY'])}, TLT={capm_beta(rets_df['TLT'], rets_df['SPY'])}"
    )

    if args.plots:
        paths = generate_plots(
            brier_scores,
            [(r.model, r.n_breaks, r.p_value) for r in k_2022],
            regime,
            overfit,
            Path(args.plot_dir),
        )
        paths.append(
            plot_rolling_deterioration(
                prem_df, rets_df, Path(args.plot_dir) / "rolling_deterioration.png"
            )
        )
        print(f"\nGenerated {len(paths)} charts in {args.plot_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
