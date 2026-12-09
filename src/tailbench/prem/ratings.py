"""Walk-forward Poisson ratings with promoted-team priors and half-life time decay."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson


@dataclass(frozen=True)
class SeasonEval:
    n_matches: int
    model_brier: float
    market_brier: float | None


def compute_promoted_prior(
    df: pd.DataFrame, target_season: str
) -> tuple[float, float, float, float]:
    """Measure average Attack/Defense multipliers of newly promoted teams before target_season."""
    seasons = sorted(df["Season"].unique())
    idx = seasons.index(target_season)
    att_h_list, def_h_list, att_a_list, def_a_list = [], [], [], []

    for i in range(1, idx):
        prev_teams = set(df[df["Season"] == seasons[i - 1]]["HomeTeam"])
        cur = df[df["Season"] == seasons[i]]
        promoted = set(cur["HomeTeam"]) - prev_teams
        if not promoted:
            continue
        avg_h, avg_a = cur["FTHG"].mean(), cur["FTAG"].mean()
        for team in promoted:
            h_games = cur[cur["HomeTeam"] == team]
            a_games = cur[cur["AwayTeam"] == team]
            att_h_list.append(h_games["FTHG"].mean() / avg_h)
            def_h_list.append(h_games["FTAG"].mean() / avg_a)
            att_a_list.append(a_games["FTAG"].mean() / avg_a)
            def_a_list.append(a_games["FTHG"].mean() / avg_h)

    if not att_h_list:
        return 0.75, 1.25, 0.75, 1.25
    return (
        float(np.mean(att_h_list)),
        float(np.mean(def_h_list)),
        float(np.mean(att_a_list)),
        float(np.mean(def_a_list)),
    )


def poisson_1x2(lam_h: float, lam_a: float, max_goals: int = 10) -> tuple[float, float, float]:
    """Convert expected home/away goal rates into (P_home, P_draw, P_away)."""
    k = np.arange(max_goals + 1)
    p_h = poisson.pmf(k, lam_h)
    p_a = poisson.pmf(k, lam_a)
    grid = np.outer(p_h, p_a)
    prob_h = float(np.tril(grid, k=-1).sum())
    prob_d = float(np.trace(grid))
    prob_a = float(np.triu(grid, k=1).sum())
    total = prob_h + prob_d + prob_a
    return prob_h / total, prob_d / total, prob_a / total


def fit_weighted_ratings(
    history: pd.DataFrame,
    as_of: pd.Timestamp,
    half_life_days: float | None,
    promo_prior: tuple[float, float, float, float],
    prev_teams: set[str],
    shrink_k: float = 2.5,
) -> tuple[float, float, dict[str, tuple[float, float, float, float]]]:
    """Fit time-decayed Attack/Defense multipliers strictly from matches before as_of."""
    days_ago = (as_of - history["Date_dt"]).dt.total_seconds() / 86400.0
    if half_life_days is None:
        w = np.ones(len(history), dtype=float)
    else:
        w = np.power(0.5, days_ago.to_numpy() / half_life_days)

    w_sum = w.sum()
    avg_h = float((history["FTHG"].to_numpy() * w).sum() / w_sum)
    avg_a = float((history["FTAG"].to_numpy() * w).sum() / w_sum)

    h_teams = history["HomeTeam"].to_numpy()
    a_teams = history["AwayTeam"].to_numpy()
    fthg = history["FTHG"].to_numpy()
    ftag = history["FTAG"].to_numpy()

    ratings: dict[str, tuple[float, float, float, float]] = {}
    for team in set(h_teams) | set(a_teams):
        hm = h_teams == team
        am = a_teams == team
        wh, wa = w[hm].sum(), w[am].sum()
        p = (1.0, 1.0, 1.0, 1.0) if team in prev_teams else promo_prior
        att_h = ((fthg[hm] * w[hm]).sum() / avg_h + shrink_k * p[0]) / (wh + shrink_k)
        def_h = ((ftag[hm] * w[hm]).sum() / avg_a + shrink_k * p[1]) / (wh + shrink_k)
        att_a = ((ftag[am] * w[am]).sum() / avg_a + shrink_k * p[2]) / (wa + shrink_k)
        def_a = ((fthg[am] * w[am]).sum() / avg_h + shrink_k * p[3]) / (wa + shrink_k)
        ratings[team] = (float(att_h), float(def_h), float(att_a), float(def_a))

    return avg_h, avg_a, ratings


def evaluate_walk_forward(
    df: pd.DataFrame,
    target_season: str = "2425",
    half_life_days: float | None = 90.0,
) -> SeasonEval:
    """Evaluate walk-forward Brier Score on target_season without future leakage."""
    work = df.copy()
    work["Date_dt"] = pd.to_datetime(work["Date"], dayfirst=True, format="mixed")
    work = work.sort_values("Date_dt").reset_index(drop=True)

    promo = compute_promoted_prior(work, target_season)
    seasons = sorted(work["Season"].unique())
    prev_season = seasons[seasons.index(target_season) - 1]
    prev_teams = set(work[work["Season"] == prev_season]["HomeTeam"])

    target = work[work["Season"] == target_season].copy()
    model_sq_errors: list[float] = []
    market_sq_errors: list[float] = []

    for match_date, day_matches in target.groupby("Date_dt", sort=True):
        hist = work[work["Date_dt"] < match_date]
        if half_life_days is None:
            hist = hist[hist["Season"] == prev_season]

        avg_h, avg_a, ratings = fit_weighted_ratings(
            hist, match_date, half_life_days, promo, prev_teams
        )
        for row in day_matches.itertuples():
            hr = ratings.get(
                row.HomeTeam, promo if row.HomeTeam not in prev_teams else (1.0, 1.0, 1.0, 1.0)
            )
            ar = ratings.get(
                row.AwayTeam, promo if row.AwayTeam not in prev_teams else (1.0, 1.0, 1.0, 1.0)
            )
            lam_h = max(0.05, avg_h * hr[0] * ar[3])
            lam_a = max(0.05, avg_a * ar[2] * hr[1])
            ph, pd_p, pa = poisson_1x2(lam_h, lam_a)

            y = (
                (1.0, 0.0, 0.0)
                if row.FTR == "H"
                else ((0.0, 1.0, 0.0) if row.FTR == "D" else (0.0, 0.0, 1.0))
            )
            model_sq_errors.append((ph - y[0]) ** 2 + (pd_p - y[1]) ** 2 + (pa - y[2]) ** 2)

            if hasattr(row, "PSCH") and not (
                math.isnan(row.PSCH) or math.isnan(row.PSCD) or math.isnan(row.PSCA)
            ):
                inv = (1.0 / row.PSCH, 1.0 / row.PSCD, 1.0 / row.PSCA)
                s_inv = sum(inv)
                mh, md, ma = inv[0] / s_inv, inv[1] / s_inv, inv[2] / s_inv
                market_sq_errors.append((mh - y[0]) ** 2 + (md - y[1]) ** 2 + (ma - y[2]) ** 2)

    return SeasonEval(
        n_matches=len(model_sq_errors),
        model_brier=float(np.mean(model_sq_errors)),
        market_brier=float(np.mean(market_sq_errors)) if market_sq_errors else None,
    )
