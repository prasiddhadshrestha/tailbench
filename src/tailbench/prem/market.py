"""Walk-forward paper-betting backtest against historical closing bookmaker odds."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from tailbench.prem.dixon_coles import dixon_coles_1x2, fit_dixon_coles
from tailbench.prem.ratings import compute_promoted_prior


@dataclass(frozen=True)
class BettingSummary:
    bookmaker: str
    n_bets: int
    total_staked: float
    final_bankroll: float
    roi_pct: float
    roi_ci_low_pct: float = 0.0
    roi_ci_high_pct: float = 0.0
    compounded_return_pct: float = 0.0
    compounded_ci_low_pct: float = 0.0
    compounded_ci_high_pct: float = 0.0


def run_paper_betting(
    df: pd.DataFrame,
    target_season: str = "2425",
    odds_prefix: str = "PSC",
    min_edge: float = 0.05,
    kelly_fraction: float = 0.25,
    start_bankroll: float = 1000.0,
) -> BettingSummary:
    """Simulate leak-free walk-forward quarter-Kelly betting on target_season."""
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

    bankroll = start_bankroll
    total_staked = 0.0
    n_bets = 0
    bet_returns: list[float] = []
    bet_records: list[tuple[int, float, float]] = []  # (7-day block_id, stake_frac, unit_return)
    last_fit: pd.Timestamp | None = None
    team_params: dict[str, tuple[float, float]] = {}
    mu, home_adv, rho = 0.15, 0.25, -0.05
    season_start = target["Date_dt"].min()

    col_h, col_d, col_a = f"{odds_prefix}H", f"{odds_prefix}D", f"{odds_prefix}A"

    for match_date, day_matches in target.groupby("Date_dt", sort=True):
        if last_fit is None or (match_date - last_fit).days >= 7:
            # WHY: Strictly < match_date guarantees zero lookahead leakage from today's scores.
            hist = work[work["Date_dt"] < match_date]
            team_params, mu, home_adv, rho = fit_dixon_coles(hist, match_date, 180.0)
            last_fit = match_date
        week_id = int((match_date - season_start).days // 7)

        for row in day_matches.itertuples():
            oh, od, oa = getattr(row, col_h), getattr(row, col_d), getattr(row, col_a)
            if any(math.isnan(x) or x <= 1.01 for x in (oh, od, oa)):
                continue

            ha, hd = team_params.get(row.HomeTeam, (promo_att, promo_def))
            aa, ad = team_params.get(row.AwayTeam, (promo_att, promo_def))
            ph, pd_p, pa = dixon_coles_1x2(
                math.exp(mu + home_adv + ha + ad), math.exp(mu + aa + hd), rho
            )

            candidates = [("H", ph, oh), ("D", pd_p, od), ("A", pa, oa)]
            best_side, best_p, best_odds = max(candidates, key=lambda c: c[1] * c[2] - 1.0)
            edge = best_p * best_odds - 1.0
            if edge <= min_edge:
                continue

            full_kelly = edge / (best_odds - 1.0)
            # WHY: Quarter-Kelly (0.25) + 5% cap limits volatility drag when model edges are noisy.
            stake_frac = min(0.05, kelly_fraction * full_kelly)
            stake = bankroll * stake_frac
            total_staked += stake
            n_bets += 1
            unit_ret = (best_odds - 1.0) if row.FTR == best_side else -1.0
            bankroll += stake * unit_ret
            bet_returns.append(unit_ret)
            bet_records.append((week_id, stake_frac, unit_ret))

    # Estimand 1: Fixed-stake ROI (profit / total staked under 1-unit flat bets)
    fixed_roi = float(np.mean(bet_returns) * 100.0) if bet_returns else 0.0
    comp_ret = ((bankroll / start_bankroll) - 1.0) * 100.0
    ci_lo = ci_hi = comp_lo = comp_hi = 0.0

    if bet_returns:
        from tailbench.core.calibration import bootstrap_ci

        _, lo_f, hi_f = bootstrap_ci(bet_returns, n_boot=2000, seed=42)
        ci_lo, ci_hi = round(lo_f * 100.0, 2), round(hi_f * 100.0, 2)

        # Estimand 2: Chronological 7-day block bootstrap re-running full compounded Kelly path
        by_week: dict[int, list[tuple[float, float]]] = {}
        for wid, sf, ur in bet_records:
            by_week.setdefault(wid, []).append((sf, ur))
        weeks = list(by_week.values())
        rng = np.random.default_rng(42)
        comp_boots = np.empty(2000, dtype=float)
        for b in range(2000):
            bk = 1.0
            for idx_w in rng.integers(0, len(weeks), size=len(weeks)):
                for sf, ur in weeks[idx_w]:
                    bk *= 1.0 + sf * ur
            comp_boots[b] = (bk - 1.0) * 100.0
        comp_lo = round(float(np.quantile(comp_boots, 0.025)), 2)
        comp_hi = round(float(np.quantile(comp_boots, 0.975)), 2)

    return BettingSummary(
        bookmaker=odds_prefix,
        n_bets=n_bets,
        total_staked=round(total_staked, 2),
        final_bankroll=round(bankroll, 2),
        roi_pct=round(fixed_roi, 2),
        roi_ci_low_pct=ci_lo,
        roi_ci_high_pct=ci_hi,
        compounded_return_pct=round(comp_ret, 2),
        compounded_ci_low_pct=comp_lo,
        compounded_ci_high_pct=comp_hi,
    )
