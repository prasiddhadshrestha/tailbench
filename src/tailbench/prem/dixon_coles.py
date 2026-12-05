"""Joint Dixon-Coles Poisson model with time decay and promoted-team priors."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from tailbench.prem.ratings import SeasonEval, compute_promoted_prior


def dixon_coles_tau(x: np.ndarray, y: np.ndarray, lam_h: np.ndarray, lam_a: np.ndarray, rho: float) -> np.ndarray:
    """Low-score correlation adjustment tau(x, y) for (0,0), (1,0), (0,1), (1,1)."""
    tau = np.ones_like(lam_h, dtype=float)
    m00 = (x == 0) & (y == 0)
    m10 = (x == 1) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m11 = (x == 1) & (y == 1)
    tau[m00] = np.clip(1.0 - lam_h[m00] * lam_a[m00] * rho, 1e-6, None)
    tau[m10] = np.clip(1.0 + lam_a[m10] * rho, 1e-6, None)
    tau[m01] = np.clip(1.0 + lam_h[m01] * rho, 1e-6, None)
    tau[m11] = np.clip(1.0 - rho, 1e-6, None)
    return tau


def dixon_coles_1x2(lam_h: float, lam_a: float, rho: float, max_goals: int = 10) -> tuple[float, float, float]:
    """Convert expected goals + rho into calibrated (P_home, P_draw, P_away)."""
    k = np.arange(max_goals + 1)
    grid = np.outer(poisson.pmf(k, lam_h), poisson.pmf(k, lam_a))
    grid[0, 0] *= max(1e-6, 1.0 - lam_h * lam_a * rho)
    grid[1, 0] *= max(1e-6, 1.0 + lam_a * rho)
    grid[0, 1] *= max(1e-6, 1.0 + lam_h * rho)
    grid[1, 1] *= max(1e-6, 1.0 - rho)
    prob_h = float(np.tril(grid, k=-1).sum())
    prob_d = float(np.trace(grid))
    prob_a = float(np.triu(grid, k=1).sum())
    total = prob_h + prob_d + prob_a
    return prob_h / total, prob_d / total, prob_a / total


def fit_dixon_coles(
    history: pd.DataFrame,
    as_of: pd.Timestamp,
    half_life_days: float = 180.0,
    l2_reg: float = 0.05,
) -> tuple[dict[str, tuple[float, float]], float, float, float]:
    """Jointly fit team (attack, defense) log-ratings, intercept, home_adv, and rho."""
    teams = sorted(set(history["HomeTeam"]) | set(history["AwayTeam"]))
    t_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)

    h_i = history["HomeTeam"].map(t_idx).to_numpy()
    a_i = history["AwayTeam"].map(t_idx).to_numpy()
    gh = history["FTHG"].to_numpy(dtype=float)
    ga = history["FTAG"].to_numpy(dtype=float)
    days_ago = (as_of - history["Date_dt"]).dt.total_seconds().to_numpy() / 86400.0
    w = np.power(0.5, days_ago / half_life_days)

    def nll(params: np.ndarray) -> float:
        att = params[:n_teams]
        dfn = params[n_teams : 2 * n_teams]
        mu, home_adv, rho = params[-3], params[-2], params[-1]
        lam_h = np.exp(np.clip(mu + home_adv + att[h_i] + dfn[a_i], -4.0, 3.0))
        lam_a = np.exp(np.clip(mu + att[a_i] + dfn[h_i], -4.0, 3.0))
        tau = dixon_coles_tau(gh, ga, lam_h, lam_a, rho)
        ll = w * (gh * np.log(lam_h) - lam_h + ga * np.log(lam_a) - lam_a + np.log(tau))
        reg = l2_reg * (np.sum(att**2) + np.sum(dfn**2))
        return float(-ll.sum() + reg)

    x0 = np.zeros(2 * n_teams + 3, dtype=float)
    x0[-3] = 0.15
    x0[-2] = 0.25
    x0[-1] = -0.05
    bounds = [(-2.0, 2.0)] * (2 * n_teams) + [(-1.0, 1.5), (-0.5, 1.0), (-0.25, 0.25)]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})

    att = res.x[:n_teams]
    dfn = res.x[n_teams : 2 * n_teams]
    team_params = {t: (float(att[i]), float(dfn[i])) for i, t in enumerate(teams)}
    return team_params, float(res.x[-3]), float(res.x[-2]), float(res.x[-1])


def evaluate_dixon_coles_walk_forward(
    df: pd.DataFrame,
    target_season: str = "2425",
    half_life_days: float = 180.0,
    refit_days: int = 1,
) -> SeasonEval:
    """Walk-forward evaluation of joint Dixon-Coles on target_season."""
    work = df.copy()
    work["Date_dt"] = pd.to_datetime(work["Date"], dayfirst=True, format="mixed")
    work = work.sort_values("Date_dt").reset_index(drop=True)

    promo = compute_promoted_prior(work, target_season)
    promo_att = math.log(max(0.2, 0.5 * (promo[0] + promo[2])))
    promo_def = math.log(max(0.2, 0.5 * (promo[1] + promo[3])))

    seasons = sorted(work["Season"].unique())
    idx = seasons.index(target_season)
    recent_seasons = seasons[max(0, idx - 2) : idx + 1]
    work = work[work["Season"].isin(recent_seasons)].reset_index(drop=True)

    target = work[work["Season"] == target_season].copy()
    model_sq_errors: list[float] = []
    market_sq_errors: list[float] = []

    last_fit: pd.Timestamp | None = None
    team_params, mu, home_adv, rho = {}, 0.15, 0.25, -0.05

    for match_date, day_matches in target.groupby("Date_dt", sort=True):
        if last_fit is None or (match_date - last_fit).days >= refit_days:
            hist = work[work["Date_dt"] < match_date]
            team_params, mu, home_adv, rho = fit_dixon_coles(hist, match_date, half_life_days)
            last_fit = match_date
        for row in day_matches.itertuples():
            ha, hd = team_params.get(row.HomeTeam, (promo_att, promo_def))
            aa, ad = team_params.get(row.AwayTeam, (promo_att, promo_def))
            lam_h = math.exp(mu + home_adv + ha + ad)
            lam_a = math.exp(mu + aa + hd)
            ph, pd_p, pa = dixon_coles_1x2(lam_h, lam_a, rho)

            y = (1.0, 0.0, 0.0) if row.FTR == "H" else ((0.0, 1.0, 0.0) if row.FTR == "D" else (0.0, 0.0, 1.0))
            model_sq_errors.append((ph - y[0]) ** 2 + (pd_p - y[1]) ** 2 + (pa - y[2]) ** 2)

            if hasattr(row, "PSCH") and not (math.isnan(row.PSCH) or math.isnan(row.PSCD) or math.isnan(row.PSCA)):
                inv = (1.0 / row.PSCH, 1.0 / row.PSCD, 1.0 / row.PSCA)
                s_inv = sum(inv)
                mh, md, ma = inv[0] / s_inv, inv[1] / s_inv, inv[2] / s_inv
                market_sq_errors.append((mh - y[0]) ** 2 + (md - y[1]) ** 2 + (ma - y[2]) ** 2)

    return SeasonEval(
        n_matches=len(model_sq_errors),
        model_brier=float(np.mean(model_sq_errors)),
        market_brier=float(np.mean(market_sq_errors)) if market_sq_errors else None,
    )
