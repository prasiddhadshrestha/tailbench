# tailbench (`v0.3.0`)

**Stress-testing statistical models under distribution shift.**

[![CI](https://github.com/prasiddhadshrestha/tailbench/actions/workflows/ci.yml/badge.svg)](https://github.com/prasiddhadshrestha/tailbench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Case Study:** [Why 'Safe' Portfolios and Betting Models Snap in the Tail](https://prasi.dev/notes/tailbench-fat-tails) ([`prasi.dev/projects#tailbench`](https://prasi.dev/projects#tailbench))

`tailbench` investigates one core question across two completely different noisy environments (Premier League football and multi-asset financial risk):

> *How much should we trust a model trained on yesterday's world when tomorrow's world behaves differently, and when does adaptation help vs. overreact to noise?*

---

## What Actually Surprised Me (30 Seconds)

**Arena A (Premier League, `1,520` Matches + `380`-Match `2024-25` Betting Audit):**
1. **A higher edge bar did not help:** We expected filtering to larger apparent edges (`5% -> 10%`) to improve returns. Instead, flat-stake ROI on `2024-25` (`380` matches) did not improve (Pinnacle `+2.43% -> +2.17%`; Bet365 `+9.25% -> +0.10%`), and every 95% interval spans zero (Hubáček et al., 2019, only profited after deliberately decorrelating their model from bookmaker odds; this model is not decorrelated). (The `10%` Pinnacle row is platform-sensitive: a Windows run gives `+3.04%` because a few picks sit at the cutoff. Every interval spans zero either way.) One likely reason, not tested here: large disagreements with closing odds often reflect team news a score-only model cannot see.
2. **Sizing changed the sign:** We expected flat bets and quarter-Kelly sizing on identical picks to point in the same direction. Instead, on the exact same `2024-25` picks, flat `1`-unit bets ended slightly positive (`+2.43%` Pinnacle / `+9.25%` Bet365) while quarter-Kelly compounding ended negative (`-10.5%` / `-3.1%`). None of the four results is distinguishable from zero; the point is that the two estimands can disagree in sign on identical picks.

**Arena B (Equal-Weight 4-ETF Portfolio `SPY/QQQ/TLT/GLD`, `2015-2026`):**
3. **The stock-bond hedge stopped working in `2022`:** We expected Treasuries (`TLT`) to keep hedging equities (`SPY`) during a drawdown as in `2015-2019` (`-0.35` correlation). Instead, `2022` rate hikes pushed daily correlation to about zero (`+0.08`), consistent with the mechanism in Campbell, Pflueger & Viceira (2020).
4. **Adaptive volatility beat Normal VaR in `2022` (`3` vs. `15` breaks), yet `2020` COVID overnight gaps broke all 4 models (`8-11` breaks):** We expected adaptive `EWMA + Student-t` to handle both stress windows cleanly; instead, it handled a sustained rate-hike regime (`2022`) while failing an abrupt overnight jump (`2020`), and a `300`-seed synthetic regime-shift sweep illustrates the known EWMA trade-off (`lambda = 0.80` detects a vol jump in `3.8` days but over-breaks at `33.9` vs. `15` expected; `lambda = 0.99` takes `48.5` days to react; no `lambda` reached the nominal `15` breaks).

---

## Key Empirical Findings

```mermaid
flowchart LR
    P["Prem 10-Season Parquet"] --> DC["dixon_coles.py (Walk-Forward MLE)"]
    Q["Multi-Asset SPY/QQQ/TLT/GLD"] --> TR["tail_risk.py (EWMA + Student-t VaR)"]
    DC --> CI["calibration.py (Paired & 7d Block Bootstrap)"]
    TR --> CI
```

### 1. Premier League Calibration & Uncertainty (`2024-25` Season, `380` Matches)

![Premier League Calibration Ladder](docs/assets/prem_brier_ladder.png)

- **Cold-start & time-decay progression:** Freezing `2023-24` ratings gave `0.5974` Brier Score (missing Liverpool's title surge and defaulting promoted teams to `1.0`). Adding historical promoted-team priors (`~0.70x` attack, `~1.22x` defense) and a `180`-day half-life dropped Brier to `0.5839`, while `14`-day decay overreacted to noise (`0.6040`).
- **Joint Dixon-Coles vs. Pinnacle:** Daily Dixon-Coles reached **`0.5818`** (`0.5832` weekly refit) vs. **Pinnacle closing odds (`0.5751` proportional de-vig / `0.5754` additive de-vig)**, with **`0` `tau` clipping events** across all `380` matches.
- **Paired & calendar-week uncertainty:** Paired difference `DC (weekly) - PSC` is `+0.0081` with 95% match CI `[-0.0047, +0.0201]` and 95% 7-day calendar-block CI `[-0.0042, +0.0205]` (note: non-rejection does not establish equivalence, only insufficient 1-season precision).
- **Multi-season calibration gap (`2122-2425`, `1,520` matches, `refit_days=14`):** Across `4` seasons, Pinnacle closing odds were better calibrated than our score-only Dixon-Coles model in every season (`0.5566` vs. `0.5744` Brier; `7`-day block 95% CI for the gap **`[+0.0108, +0.0246]`**), as expected for a sharp closing line. The useful part is the size of the gap: about `0.018` Brier.
- **Paper-betting ROI uncertainty (`2024-25`, `380` matches, `quarter-Kelly`, `5%` min edge):** Separating the two estimands shows they can disagree in sign on identical picks: under **fixed-stake 1-unit bets**, `PSC` returned `+2.43%` (`95%` CI **`[-16.42%, +24.09%]`**) and `B365` returned `+9.25%` (`95%` CI **`[-11.87%, +30.92%]`**); under **compounded Kelly bankroll**, `PSC` returned `-10.5%` (`7d`-block CI **`[-74.0%, +203.8%]`**) and `B365` returned `-3.1%` (`7d`-block CI **`[-67.9%, +178.0%]`**). Zero sits inside all four intervals.

### 2. Quant Tail Risk, Clustering & Controlled Regime-Shift Lab (Equal-Weight 4-ETF Portfolio: `SPY`, `QQQ`, `TLT`, `GLD` + Synthetic)

*Portfolio definition:* All VaR and CVaR figures below are for an **equal-weight, daily-rebalanced portfolio of `SPY`, `QQQ`, `TLT`, and `GLD` (`25%` each)** (`rets.mean(axis=1)`).

![Quant 2022 Kupiec 99% VaR Backtest](docs/assets/quant_kupiec_2022.png)

- **2022 Rate Shock (`99% VaR`, `251` days, expected `2.51` breaks):** `Normal` (`15` breaks, `max_ex=1.81%`), `Student-t(df=4)` (`9` breaks, `max_ex=1.57%`), and `EWMA Normal` (`7` breaks, `max_ex=1.04%`) were all rejected by Kupiec. **`EWMA (0.94) + Student-t (df=4)` was not rejected by Kupiec, exact binomial (`p_binom=0.7431`), or Christoffersen** (`3 / 251` breaks, `0` consecutive-break transitions `n11`, `p_cc = 0.9214`, `max_ex = 0.69%`). With `251` days the Kupiec test has low power: Lopez (1998) found it often fails to reject a wrong model at this sample size. Passing is consistent with a good model, not proof of one.
- **2020 COVID (`253` days, expected `2.53` breaks):** All four backward-looking models were rejected (`8` to `11` breaks due to under-adaptation lag on an abrupt shock), *but* `EWMA + Student-t` cut worst-miss severity by more than half (`max_ex = 1.91%` vs. `4.27%` for `Normal`, `avg_ex = 0.67%` vs. `1.47%`). Across the full `2020-2026` stretch, `EWMA + Student-t` exhibited `n11 = 3` consecutive-break transitions (`p_ind = 0.0253`).
- **Controlled Synthetic Regime-Shift Sweep (`1% -> 3% -> 1%` + isolated `-4.5%` spikes, `300` seeds):**

![Synthetic EWMA Speed vs Stability Trade-Off](docs/assets/synthetic_ewma_tradeoff.png)

  - `lambda=0.80` (over-adaptation): detects in `3.8d` and recovers in `8.4d`, but overreacts (`33.92 / 15.0` breaks, `+1.20%` spike overshoot).
  - `lambda=0.94`–`0.97` (balanced): `22.04`–`20.37` breaks, `n11=0.29`–`0.44`, `9.6d`–`17.4d` detection.
  - `lambda=0.99` (under-adaptation): `48.5d` detection lag, `184.3d` recovery, and `n11=0.93` consecutive-break clustering.
- **Historical block bootstrap (`5`-day blocks, `21`-day horizon) vs. Parametric Monte Carlo (`50,000` paths):** Gluing real `5`-day trading weeks together yields `99% CVaR = -5.90%` on `2015-2019` (vs. `-5.12%` Normal and `-5.53%` Student-t) and **`-9.32%`** across full `2015-2026`.

### 3. Rolling Deterioration, Regime Shift & Overfitting Collapse

![Rolling Deterioration Across Prem and Quant](docs/assets/rolling_deterioration.png)

![Regime Shift and 10k Overfit Collapse](docs/assets/quant_regime_and_overfit.png)

- **Bond hedge breakdown:** `SPY` vs. `TLT` daily correlation went from **`-0.3510`** (`2015-2019`) to about zero (**`+0.0848`**, `+0.4358` shift) in `2022`.
- **10,000-rule winner's curse** *(from the Colab harvest notebook; summary in `data/harvested/`)*: Searching `10,000` random binary masks on `2015-2021` `SPY` produced a best in-sample Sharpe of **`+1.4542`**, collapsing to **`-0.5544`** out-of-sample (`2022-2026`).

---

## Quick Start

```bash
uv sync --extra dev
uv run python scripts/reproduce_readme.py  # prints every core number in this README (~1 min)
uv run tailbench --plots                   # generates the 4 CLI plots
uv run pytest -v                           # 26 passed (full suite)
```

### Repository Structure
```text
src/tailbench/
├── core/
│   ├── calibration.py   # nonparametric bootstrap 95% CIs & reliability bins
│   └── regimes.py       # calm vs. crash correlation shifts & CAPM Beta
├── prem/
│   ├── ratings.py       # walk-forward Poisson ratings + promoted-team priors
│   ├── dixon_coles.py   # joint log-rating optimizer + low-score tau/rho
│   └── market.py        # quarter-Kelly paper-betting backtest vs. PSC/B365
├── quant/
│   └── tail_risk.py     # 4-way Normal/Student-t/EWMA VaR + Kupiec POF test
└── cli.py               # reproducible CLI & chart generator
```

---

## Related Work
This project builds on Dixon & Coles (1997) for the low-score-adjusted football goal model, Hubáček, Šourek & Železný (2019) on betting against bookmaker markets, Kupiec (1995), Christoffersen (1998), and Lopez (1998) for VaR backtesting and finite-sample test power, and Campbell, Pflueger & Viceira (2020) on macroeconomic regimes that shift stock-bond correlations.

## Limitations
- Score-only football models cannot price lineup/injury news; closing odds remain sharper (`0.5751` vs. `0.5818`).
- `EWMA + Student-t` adapts cleanly to sustained volatility regimes (`2022`), not sudden overnight jumps (`2020`).
- Documented failure modes and caveats are tracked in [docs/pras/failure-nodes.md](docs/pras/failure-nodes.md).
