"""Unit tests for joint Dixon-Coles Poisson model."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from tailbench.prem.dixon_coles import (
    dixon_coles_1x2,
    evaluate_dixon_coles_paired_audit,
    evaluate_dixon_coles_walk_forward,
    fit_dixon_coles,
)
from tailbench.prem.ratings import evaluate_walk_forward


def test_dixon_coles_1x2_sums_to_one():
    ph, pd_p, pa = dixon_coles_1x2(1.5, 1.1, rho=-0.08)
    assert abs((ph + pd_p + pa) - 1.0) < 1e-6


def test_dixon_coles_parameter_recovery():
    """Simulate a synthetic league from known attack/defense/home/rho and verify MLE recovery."""
    rng = np.random.default_rng(42)
    teams = [f"T{i}" for i in range(8)]
    true_att = np.array([0.45, 0.30, 0.15, 0.05, -0.05, -0.15, -0.30, -0.45])
    true_dfn = np.array([-0.35, -0.20, -0.10, -0.05, 0.05, 0.10, 0.20, 0.35])
    true_mu = 0.20
    true_home_adv = 0.30
    true_rho = -0.10

    max_g = 9
    k = np.arange(max_g + 1)
    as_of = pd.Timestamp("2025-06-01")
    rows = []
    for _ in range(30):  # 30 round-robins = 1,680 matches
        for i, ht in enumerate(teams):
            for j, at in enumerate(teams):
                if i == j:
                    continue
                lam_h = float(np.exp(true_mu + true_home_adv + true_att[i] + true_dfn[j]))
                lam_a = float(np.exp(true_mu + true_att[j] + true_dfn[i]))
                grid = np.outer(poisson.pmf(k, lam_h), poisson.pmf(k, lam_a))
                grid[0, 0] *= 1.0 - lam_h * lam_a * true_rho
                grid[1, 0] *= 1.0 + lam_a * true_rho
                grid[0, 1] *= 1.0 + lam_h * true_rho
                grid[1, 1] *= 1.0 - true_rho
                probs = grid.ravel()
                probs = probs / probs.sum()
                idx = int(rng.choice(probs.size, p=probs))
                gh, ga = divmod(idx, max_g + 1)
                rows.append(
                    {"HomeTeam": ht, "AwayTeam": at, "FTHG": gh, "FTAG": ga, "Date_dt": as_of}
                )

    hist = pd.DataFrame(rows)
    team_params, mu_hat, home_hat, rho_hat = fit_dixon_coles(
        hist, as_of=as_of, half_life_days=1e6, l2_reg=0.01
    )

    att_hat = np.array([team_params[t][0] for t in teams])
    dfn_hat = np.array([team_params[t][1] for t in teams])
    att_hat_c = att_hat - att_hat.mean()
    dfn_hat_c = dfn_hat - dfn_hat.mean()

    assert abs((mu_hat + float(att_hat.mean()) + float(dfn_hat.mean())) - true_mu) < 0.08
    assert abs(home_hat - true_home_adv) < 0.08
    assert abs(rho_hat - true_rho) < 0.08
    assert np.max(np.abs(att_hat_c - true_att)) < 0.12
    assert np.max(np.abs(dfn_hat_c - true_dfn)) < 0.12
    assert float(np.corrcoef(att_hat_c, true_att)[0, 1]) > 0.96
    assert float(np.corrcoef(dfn_hat_c, true_dfn)[0, 1]) > 0.96


@pytest.mark.slow
def test_paired_audit_skips_nan_odds():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet").copy()
    mask = df["Season"] == "2425"
    first_idx = df[mask].index[0]
    df.loc[first_idx, "PSCH"] = float("nan")
    audit = evaluate_dixon_coles_paired_audit(df, target_season="2425", refit_days=30)
    assert len(audit["dc_errors"]) == 379
    assert len(audit["psc_prop_errors"]) == 379


@pytest.mark.slow
def test_dixon_coles_beats_independent_ratings():
    df = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    indep = evaluate_walk_forward(df, target_season="2425", half_life_days=180.0)
    dc = evaluate_dixon_coles_walk_forward(df, target_season="2425", half_life_days=180.0)
    assert dc.n_matches == 380
    assert dc.model_brier <= indep.model_brier
