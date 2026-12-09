"""Joint Dixon-Coles Poisson model with time decay and promoted-team priors."""

from __future__ import annotations

import math
from typing import Literal, overload

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from tailbench.prem.ratings import SeasonEval, compute_promoted_prior


def dixon_coles_tau(
    x: np.ndarray, y: np.ndarray, lam_h: np.ndarray, lam_a: np.ndarray, rho: float
) -> np.ndarray:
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


@overload
def dixon_coles_1x2(
    lam_h: float,
    lam_a: float,
    rho: float,
    max_goals: int = 10,
    return_diagnostics: Literal[False] = False,
) -> tuple[float, float, float]: ...


@overload
def dixon_coles_1x2(
    lam_h: float,
    lam_a: float,
    rho: float,
    max_goals: int = 10,
    *,
    return_diagnostics: Literal[True],
) -> tuple[float, float, float, bool, float]: ...


def dixon_coles_1x2(
    lam_h: float,
    lam_a: float,
    rho: float,
    max_goals: int = 10,
    return_diagnostics: bool = False,
) -> tuple[float, float, float] | tuple[float, float, float, bool, float]:
    """Convert expected goals + rho into calibrated (P_home, P_draw, P_away)."""
    k = np.arange(max_goals + 1)
    grid = np.outer(poisson.pmf(k, lam_h), poisson.pmf(k, lam_a))
    raw_factors = [
        1.0 - lam_h * lam_a * rho,
        1.0 + lam_a * rho,
        1.0 + lam_h * rho,
        1.0 - rho,
    ]
    clipped = any(f <= 1e-6 for f in raw_factors)
    grid[0, 0] *= max(1e-6, raw_factors[0])
    grid[1, 0] *= max(1e-6, raw_factors[1])
    grid[0, 1] *= max(1e-6, raw_factors[2])
    grid[1, 1] *= max(1e-6, raw_factors[3])
    prob_h = float(np.tril(grid, k=-1).sum())
    prob_d = float(np.trace(grid))
    prob_a = float(np.triu(grid, k=1).sum())
    total = prob_h + prob_d + prob_a
    if return_diagnostics:
        return prob_h / total, prob_d / total, prob_a / total, clipped, total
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
    team_params: dict[str, tuple[float, float]] = {}
    mu, home_adv, rho = 0.15, 0.25, -0.05

    for match_date, day_matches in target.groupby("Date_dt", sort=True):
        if last_fit is None or (match_date - last_fit).days >= refit_days:
            hist = work[work["Date_dt"] < match_date]
            team_params, mu, home_adv, rho = fit_dixon_coles(hist, match_date, half_life_days)
            last_fit = match_date
        for row in day_matches.itertuples():
            if not hasattr(row, "PSCH") or any(
                math.isnan(x) or x <= 1.01 for x in (row.PSCH, row.PSCD, row.PSCA)
            ):
                continue
            ha, hd = team_params.get(row.HomeTeam, (promo_att, promo_def))
            aa, ad = team_params.get(row.AwayTeam, (promo_att, promo_def))
            lam_h = math.exp(mu + home_adv + ha + ad)
            lam_a = math.exp(mu + aa + hd)
            ph, pd_p, pa = dixon_coles_1x2(lam_h, lam_a, rho)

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


def evaluate_dixon_coles_paired_audit(
    df: pd.DataFrame,
    target_season: str = "2425",
    half_life_days: float = 180.0,
    refit_days: int = 7,
) -> dict[str, object]:
    """Return per-match Brier scores (DC vs proportional & additive de-vigged PSC) + tau diagnostics."""
    work = df.copy()
    work["Date_dt"] = pd.to_datetime(work["Date"], dayfirst=True, format="mixed")
    work = work.sort_values("Date_dt").reset_index(drop=True)

    promo = compute_promoted_prior(work, target_season)
    promo_att = math.log(max(0.2, 0.5 * (promo[0] + promo[2])))
    promo_def = math.log(max(0.2, 0.5 * (promo[1] + promo[3])))

    seasons = sorted(work["Season"].unique())
    idx = seasons.index(target_season)
    work = work[work["Season"].isin(seasons[max(0, idx - 2) : idx + 1])].reset_index(drop=True)
    target = work[work["Season"] == target_season].copy()

    dc_errs, psc_prop_errs, psc_add_errs, week_ids = [], [], [], []
    clip_count = 0
    grid_totals: list[float] = []
    last_fit: pd.Timestamp | None = None
    team_params: dict[str, tuple[float, float]] = {}
    mu, home_adv, rho = 0.15, 0.25, -0.05
    season_start = target["Date_dt"].min()

    for match_date, day_matches in target.groupby("Date_dt", sort=True):
        if last_fit is None or (match_date - last_fit).days >= refit_days:
            hist = work[work["Date_dt"] < match_date]
            team_params, mu, home_adv, rho = fit_dixon_coles(hist, match_date, half_life_days)
            last_fit = match_date
        week_id = int((match_date - season_start).days // 7)

        for row in day_matches.itertuples():
            if not hasattr(row, "PSCH") or any(
                math.isnan(x) or x <= 1.01 for x in (row.PSCH, row.PSCD, row.PSCA)
            ):
                continue
            ha, hd = team_params.get(row.HomeTeam, (promo_att, promo_def))
            aa, ad = team_params.get(row.AwayTeam, (promo_att, promo_def))
            ph, pd_p, pa, clipped, total = dixon_coles_1x2(
                math.exp(mu + home_adv + ha + ad),
                math.exp(mu + aa + hd),
                rho,
                return_diagnostics=True,
            )
            if clipped:
                clip_count += 1
            grid_totals.append(total)

            y = (
                (1.0, 0.0, 0.0)
                if row.FTR == "H"
                else ((0.0, 1.0, 0.0) if row.FTR == "D" else (0.0, 0.0, 1.0))
            )
            dc_errs.append((ph - y[0]) ** 2 + (pd_p - y[1]) ** 2 + (pa - y[2]) ** 2)

            inv = (1.0 / row.PSCH, 1.0 / row.PSCD, 1.0 / row.PSCA)
            s_inv = sum(inv)
            # Proportional de-vig
            mh, md, ma = inv[0] / s_inv, inv[1] / s_inv, inv[2] / s_inv
            psc_prop_errs.append((mh - y[0]) ** 2 + (md - y[1]) ** 2 + (ma - y[2]) ** 2)
            # Additive de-vig (equal margin subtraction)
            vig_each = (s_inv - 1.0) / 3.0
            ah, ad_p, aa_p = (
                max(1e-4, inv[0] - vig_each),
                max(1e-4, inv[1] - vig_each),
                max(1e-4, inv[2] - vig_each),
            )
            s_add = ah + ad_p + aa_p
            psc_add_errs.append(
                (ah / s_add - y[0]) ** 2 + (ad_p / s_add - y[1]) ** 2 + (aa_p / s_add - y[2]) ** 2
            )
            week_ids.append(week_id)

    return {
        "dc_errors": np.asarray(dc_errs),
        "psc_prop_errors": np.asarray(psc_prop_errs),
        "psc_add_errors": np.asarray(psc_add_errs),
        "week_ids": np.asarray(week_ids),
        "tau_clip_count": clip_count,
        "min_grid_total": float(min(grid_totals)),
        "max_grid_total": float(max(grid_totals)),
    }
