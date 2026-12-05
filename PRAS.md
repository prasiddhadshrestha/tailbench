# PRAS.md: Engineering Ownership Notebook (`tailbench`)

*This is my working engineering notebook for `tailbench`. Nothing is marked `UNDERSTOOD` until I can explain it, trace it, and pass a Break-It Rep.*

## Why I Built This
I wanted one probabilistic engine that connects Winter `STAT 200` (distributions, sampling, confidence intervals, hypothesis testing, correlation, regression, ANOVA) to two real markets—Premier League football and multi-asset financial tail risk—without letting AI generate black-box code I don't own.

---

## Ownership Status Map (Honest Audit)

| Module | Status | What I Know / Verified | Notebook Link |
| :--- | :--- | :--- | :--- |
| **Phase 0 Colab Harvest** | `PARTIAL` | Understand Normal vs. Student-t fat tails (Lesson 1), Poisson goals (Lesson 2), `VaR`/`CVaR` (Lesson 3), Attack/Defense -> lambda, and Brier Score. Pending live Colab run + code trace. | `notebooks/phase0_colab_harvest.ipynb` |
| `core/distributions.py` | `UNVERIFIED` | Planned for Winter Term Wk 2 (`STAT 200`). | *(not built yet)* |
| `core/montecarlo.py` | `UNVERIFIED` | Planned for Winter Term Wk 5 (`STAT 200`). | *(not built yet)* |
| `core/calibration.py` | `PARTIAL` | Built `bootstrap_ci` (`95% CI`) and `calibration_bins` reliability checker. Pending trace. | [calibration.py](src/tailbench/core/calibration.py) |
| `core/regimes.py` | `PARTIAL` | Built `correlation_regime_shift` (`SPY` vs `TLT` calm vs 2022) and `capm_beta`. Pending trace. | [regimes.py](src/tailbench/core/regimes.py) |
| `prem/dixon_coles.py` | `PARTIAL` | Built joint log-rating optimizer + Dixon-Coles `tau` adjustment (`180d` -> `0.5818` Brier vs `0.5839` independent & `0.5751` Pinnacle); pending Break-It / 1-Concept Trace on `tau` & `rho`. | [dixon_coles.py](src/tailbench/prem/dixon_coles.py) |
| `prem/market.py` | `PARTIAL` | Walk-forward quarter-Kelly paper betting on `2425`: proved `10%` edge trap (`-3.11%` PSC / `-6.82%` B365 vs `-1.50%` / `-0.60%` at `5%` edge). Pending trace. | [market.py](src/tailbench/prem/market.py) |
| `prem/ratings.py` | `UNDERSTOOD` | Verified walk-forward Poisson ratings (`half_life_days=180` -> `0.5839` Brier vs `0.5974` frozen & `0.5751` Pinnacle), historical promoted-team priors, and `shrink_k=2.5` small-sample anchor. | [ratings.py](src/tailbench/prem/ratings.py) |
| `quant/tail_risk.py` | `UNDERSTOOD` | Verified 4-way `99% VaR` Kupiec backtest + RiskMetrics `0.94` `sigma_ewma` fading-memory thermometer (`EWMA + Student-t` passed `2022` `3/251`, `p=0.7630` vs `15` Normal). | [tail_risk.py](src/tailbench/quant/tail_risk.py) |

---

## Live Data Sources Verified (`2026-12-04`)
- **Premier League:** `https://www.football-data.co.uk/mmz4281/<season>/E0.csv` (`HTTP 200`, `380` matches/season; columns `Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, B365H/D/A, PSCH/D/A`).
- **Quant Assets:** `yfinance` daily adjusted close for `SPY, QQQ, TLT, GLD`.
