# PRAS.md: Engineering Ownership Notebook (`tailbench`)

*This is my working engineering notebook for `tailbench`. Nothing is marked `UNDERSTOOD` until I can explain it, trace it, and pass a Break-It Rep. Plain-English file decoder: [VOCAB.md](docs/pras/VOCAB.md).*

## Why I Built This
I wanted one probabilistic engine that connects Winter `STAT 200` (distributions, sampling, confidence intervals, hypothesis testing, correlation, regression, ANOVA) to two real markets—Premier League football and multi-asset financial tail risk—without letting AI generate black-box code I don't own.

---

## Ownership Status Map (Honest Audit)

| Module | Status | What I Know / Verified | Notebook Link |
| :--- | :--- | :--- | :--- |
| **Phase 0 Colab Harvest** | `D1/D2` | Banked `1M` Prem seasons, `10` seasons real scores + odds, `10` yrs `SPY/QQQ/TLT/GLD`, `500k` Quant paths, `10k` overfit grid. | `notebooks/phase0_colab_harvest.ipynb` |
| `core/calibration.py` | `PARTIAL` | Built `bootstrap_ci`, `paired_bootstrap_ci`, `block_bootstrap_ci`, and `calibration_bins`. Pending trace. | [calibration.py](src/tailbench/core/calibration.py) |
| `core/deterioration.py` | `D1/D2` | Built rolling 40-match Prem Brier + rolling 6-mo Quant `99% VaR` break-rate tracker + `rolling_deterioration.png`. Scoped plumbing/extension. | [deterioration.py](src/tailbench/core/deterioration.py) |
| `core/regimes.py` | `PARTIAL` | Built `correlation_regime_shift` (`SPY` vs `TLT` calm `-0.3510` -> `2022` `+0.0848`) and `capm_beta`. Pending trace. | [regimes.py](src/tailbench/core/regimes.py) |
| `prem/dixon_coles.py` | `D1/D2` | Built joint log-rating optimizer + Dixon-Coles `tau` adjustment (`180d` -> `0.5818` Brier daily / `0.5832` weekly vs `0.5751` Pinnacle). Scoped plumbing/extension. | [dixon_coles.py](src/tailbench/prem/dixon_coles.py) |
| `prem/market.py` | `PARTIAL` | Walk-forward quarter-Kelly paper betting on `2425`: separated fixed-stake ROI (`+2.43%` PSC / `+9.25%` B365) vs compounded Kelly (`-10.47%` / `-3.14%` w/ 7d-block CI). Pending trace. | [market.py](src/tailbench/prem/market.py) |
| `prem/multiseason.py` | `D1/D2` | 4-season (`2122-2425`, `1,520` matches) paired Brier audit: `DC 0.5744` vs `PSC 0.5566` (`diff=+0.0178`, 7d-block CI `[+0.0108, +0.0246]`). Scoped plumbing/extension. | [multiseason.py](src/tailbench/prem/multiseason.py) |
| `prem/ratings.py` | `UNDERSTOOD` | Verified walk-forward Poisson ratings (`half_life_days=180` -> `0.5839` Brier vs `0.5974` frozen & `0.5751` Pinnacle), historical promoted-team priors, and `shrink_k=2.5` small-sample anchor. | [ratings.py](src/tailbench/prem/ratings.py) |
| `quant/block_bootstrap.py` | `D1/D2` | 50k-path 5-day historical block bootstrap (`2015-19` `99% CVaR=-5.90%` vs `Normal -5.12%`; full `2015-26` `CVaR=-9.32%`). Scoped plumbing/extension. | [block_bootstrap.py](src/tailbench/quant/block_bootstrap.py) |
| `quant/tail_risk.py` | `UNDERSTOOD` | Verified 4-way `99% VaR` Kupiec backtest + RiskMetrics `0.94` `sigma_ewma` fading-memory thermometer (`EWMA + Student-t` not rejected on `2022` `3/251`, `p_binom=0.7431`, `p_cc=0.9214`). | [tail_risk.py](src/tailbench/quant/tail_risk.py) |
| `quant/synthetic.py` | `PARTIAL` | Built 300-seed controlled regime-shift lab (`1%->3%->1%` + spikes) proving U-shaped EWMA `lambda` trade-off (`0.80` `33.9` breaks vs `0.97` `20.4` vs `0.99` `48.5d` lag / `0.93` `n11`). Pending trace. | [synthetic.py](src/tailbench/quant/synthetic.py) |
| `cli.py` | `D1/D2` | Built `uv run tailbench --plots` CLI generating 4 PNG charts in `docs/assets/` (`20/20` full-suite pytest, `0` ruff). Scoped plumbing/extension. | [cli.py](src/tailbench/cli.py) |
| **Failure Nodes** | `ACTIVE` | Logged `FN-01` to `FN-05` covering `v0.1.0 -> v0.2.0 -> v0.2.1` bugs, model failures, and audit fixes. | [failure-nodes.md](docs/pras/failure-nodes.md) |

---

## Live Data Sources Verified (`2026-12-04`)
- **Premier League:** `https://www.football-data.co.uk/mmz4281/<season>/E0.csv` (`HTTP 200`, `380` matches/season; columns `Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR, B365H/D/A, PSCH/D/A`).
- **Quant Assets:** `yfinance` daily adjusted close for `SPY, QQQ, TLT, GLD`.
