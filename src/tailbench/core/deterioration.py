"""Rolling calibration deterioration across Premier League matchweeks and Quant regimes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tailbench.prem.dixon_coles import evaluate_dixon_coles_paired_audit
from tailbench.prem.ratings import (
    compute_promoted_prior,
    fit_weighted_ratings,
    poisson_1x2,
)


def rolling_prem_brier(
    df: pd.DataFrame, target_season: str = "2425", window: int = 40
) -> pd.DataFrame:
    """Compute rolling window-match Brier scores for Frozen 2324, DC 180d, and Pinnacle."""
    audit = evaluate_dixon_coles_paired_audit(df, target_season=target_season, refit_days=7)

    # Also get per-match Frozen 2324 errors
    work = df.copy()
    work["Date_dt"] = pd.to_datetime(work["Date"], dayfirst=True, format="mixed")
    work = work.sort_values("Date_dt").reset_index(drop=True)
    promo = compute_promoted_prior(work, target_season)
    seasons = sorted(work["Season"].unique())
    prev_season = seasons[seasons.index(target_season) - 1]
    prev_teams = set(work[work["Season"] == prev_season]["HomeTeam"])
    hist_2324 = work[work["Season"] == prev_season]
    avg_h, avg_a, ratings_2324 = fit_weighted_ratings(
        hist_2324, work[work["Season"] == target_season]["Date_dt"].min(), None, promo, prev_teams
    )
    frozen_errs = []
    for row in work[work["Season"] == target_season].itertuples():
        hr = ratings_2324.get(
            row.HomeTeam, promo if row.HomeTeam not in prev_teams else (1.0, 1.0, 1.0, 1.0)
        )
        ar = ratings_2324.get(
            row.AwayTeam, promo if row.AwayTeam not in prev_teams else (1.0, 1.0, 1.0, 1.0)
        )
        ph, pd_p, pa = poisson_1x2(
            max(0.05, avg_h * hr[0] * ar[3]), max(0.05, avg_a * ar[2] * hr[1])
        )
        y = (
            (1.0, 0.0, 0.0)
            if row.FTR == "H"
            else ((0.0, 1.0, 0.0) if row.FTR == "D" else (0.0, 0.0, 1.0))
        )
        frozen_errs.append((ph - y[0]) ** 2 + (pd_p - y[1]) ** 2 + (pa - y[2]) ** 2)

    out = pd.DataFrame(
        {
            "match_num": np.arange(1, len(frozen_errs) + 1),
            "frozen_2324": pd.Series(frozen_errs).rolling(window).mean(),
            "dc_180d": pd.Series(audit["dc_errors"]).rolling(window).mean(),
            "pinnacle": pd.Series(audit["psc_prop_errors"]).rolling(window).mean(),
        }
    )
    return out.dropna().reset_index(drop=True)


def rolling_quant_break_rate(rets: pd.DataFrame, window_days: int = 126) -> pd.DataFrame:
    """Compute rolling 126-day (6-month) 99% VaR break rate (%) for Normal vs EWMA Student-t."""
    from scipy.stats import norm
    from scipy.stats import t as student_t

    port = rets.mean(axis=1).sort_index()
    dates = port.index
    vals = port.to_numpy(dtype=float)
    z_norm = float(norm.ppf(0.01))
    z_t = float(student_t.ppf(0.01, df=4.0) / np.sqrt(4.0 / 2.0))

    ewma_var = float(np.var(vals[:252], ddof=1))
    rec_dates, hits_norm, hits_ewma_t = [], [], []
    for i in range(252, len(vals)):
        hist = vals[i - 252 : i]
        mu = float(np.mean(hist))
        sigma = float(np.std(hist, ddof=1))
        ewma_var = 0.94 * ewma_var + 0.06 * ((vals[i - 1] - mu) ** 2)
        sigma_ewma = float(np.sqrt(max(ewma_var, 1e-12)))
        if dates[i] >= pd.Timestamp("2020-01-01"):
            rec_dates.append(dates[i])
            hits_norm.append(100.0 if vals[i] < mu + z_norm * sigma else 0.0)
            hits_ewma_t.append(100.0 if vals[i] < mu + z_t * sigma_ewma else 0.0)

    return (
        pd.DataFrame(
            {
                "date": rec_dates,
                "normal_rate_pct": pd.Series(hits_norm).rolling(window_days).mean(),
                "ewma_t_rate_pct": pd.Series(hits_ewma_t).rolling(window_days).mean(),
            }
        )
        .dropna()
        .reset_index(drop=True)
    )


def plot_rolling_deterioration(
    prem_df: pd.DataFrame, rets_df: pd.DataFrame, out_path: Path
) -> Path:
    """Render side-by-side rolling deterioration chart across Prem and Quant."""
    prem_roll = rolling_prem_brier(prem_df)
    quant_roll = rolling_quant_break_rate(rets_df)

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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax1.plot(
        prem_roll["match_num"],
        prem_roll["frozen_2324"],
        label="Frozen 2324",
        color="#f85149",
        linewidth=1.6,
    )
    ax1.plot(
        prem_roll["match_num"],
        prem_roll["dc_180d"],
        label="Dixon-Coles 180d",
        color="#58a6ff",
        linewidth=1.6,
    )
    ax1.plot(
        prem_roll["match_num"],
        prem_roll["pinnacle"],
        label="Pinnacle Closing",
        color="#3fb950",
        linestyle="--",
        linewidth=1.4,
    )
    ax1.set_title("Prem 2425: Rolling 40-Match Brier Score")
    ax1.set_xlabel("Match # in Season")
    ax1.set_ylabel("Rolling Brier (Lower = Better)")
    ax1.legend(facecolor="#161b22", edgecolor="#30363d", fontsize=8)

    ax2.plot(
        quant_roll["date"],
        quant_roll["normal_rate_pct"],
        label="Normal (252d flat)",
        color="#f85149",
        linewidth=1.6,
    )
    ax2.plot(
        quant_roll["date"],
        quant_roll["ewma_t_rate_pct"],
        label="EWMA Student-t (df=4)",
        color="#3fb950",
        linewidth=1.6,
    )
    ax2.axhline(1.0, color="#f0883e", linestyle="--", linewidth=1.2, label="Promised 1.0% Rate")
    ax2.set_title("Quant 2020-2026: Rolling 6-Mo 99% VaR Break %")
    ax2.set_ylabel("Break Rate (%)")
    ax2.legend(facecolor="#161b22", edgecolor="#30363d", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
