# tailbench: End-to-End Technical Dossier (`v0.1.0`)

Complete technical specification, data provenance, mathematical formulations, measured outputs, and known limitations for `prasiddhadshrestha/tailbench`.

---

## 1. System Architecture & File Map

```text
tailbench/
├── notebooks/
│   └── phase0_colab_harvest.ipynb      # T4 GPU data & Monte Carlo harvest
├── data/harvested/
│   ├── prem_10seasons.parquet          # 3,800 Premier League matches (1516-2425) + odds
│   ├── prem_1m_season_summary.parquet  # 1,000,000 simulated 2425 seasons (GPU)
│   ├── quant_daily_returns.parquet     # Daily returns: SPY, QQQ, TLT, GLD (2015-2026)
│   ├── quant_500k_tail_summary.json    # 500,000-path Normal vs Student-t VaR/CVaR
│   └── quant_10k_overfit_summary.json  # 10,000-rule in-sample vs out-of-sample Sharpe
├── src/tailbench/
│   ├── core/
│   │   ├── calibration.py              # bootstrap_ci(), calibration_bins()
│   │   └── regimes.py                  # correlation_regime_shift(), capm_beta()
│   ├── prem/
│   │   ├── ratings.py                  # Walk-forward independent Poisson + promoted priors
│   │   ├── dixon_coles.py              # Joint log-rating L-BFGS-B + low-score tau(x,y,rho)
│   │   └── market.py                   # Quarter-Kelly walk-forward betting vs PSC / B365
│   ├── quant/
│   │   └── tail_risk.py                # 4-way VaR backtester (Normal/t/EWMA) + Kupiec POF
│   └── cli.py                          # Reproducible CLI + 3 matplotlib PNG generators
├── docs/assets/
│   ├── prem_brier_ladder.png
│   ├── quant_kupiec_2022.png
│   └── quant_regime_and_overfit.png
├── tests/                              # 11 pytest tests across core, prem, quant, cli
└── PRAS.md                             # Module-by-module ownership ledger
```

---

## 2. Data Provenance & Phase 0 GPU Harvest

### 2.1 Premier League Dataset (`prem_10seasons.parquet`)
- **Source:** `https://www.football-data.co.uk/mmz4281/<season>/E0.csv` across 10 seasons (`1516` through `2425`, `380` matches/season = `3,800` rows).
- **Columns Retained:** `Season`, `Date`, `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`, `B365H`, `B365D`, `B365A`, `PSCH`, `PSCD`, `PSCA`.
- **Colab GPU Baseline (`prem_1m_season_summary.parquet`):**
  - Trained exclusively on `2324` (`att_h`, `def_a`, `att_a`, `def_h` relative to `2324` mean home/away goals) and simulated `1,000,000` `2425` seasons on NVIDIA `T4` in `10` chunks of `100,000` (`torch.poisson`).
  - **Key Artifact Finding:** Missing teams (`Leicester`, `Ipswich`, `Southampton`) defaulted to `1.0` via `.get(team, 1.0)`, predicting `~48.9` pts for all three (actual `2425` points: `25`, `22`, `12`). Frozen `2324` also missed `Liverpool` winning (`75.7` predicted vs `84` actual) and `Nott'm Forest` surging (`37.9` predicted vs `65` actual).

### 2.2 Multi-Asset Returns (`quant_daily_returns.parquet`)
- **Source:** Yahoo Finance (`yfinance`, `auto_adjust=True`, `2015-01-01` to `2026-12-01`), daily simple returns (`pct_change().dropna()`) for `SPY`, `QQQ`, `TLT`, `GLD`.
- **500k-Path 21-Day Portfolio Simulation (`quant_500k_tail_summary.json`, `2.23s` on `T4`):**
  - Equal-weight (`0.25` each), fitted on `2015-2019` (`mu`, Cholesky `L` of `cov`), `500,000` x `21`-day paths:
    - `Normal`: `VaR95 = -2.89%`, `CVaR95 = -3.80%`, `VaR99 = -4.37%`, `CVaR99 = -5.12%`
    - `Student-t (df=4, variance-matched)`: `VaR95 = -2.84%`, `CVaR95 = -3.89%`, `VaR99 = -4.49%`, `CVaR99 = -5.53%`
- **10k-Rule Overfitting Grid (`quant_10k_overfit_summary.json`):**
  - `10,000` random binary `{-1, +1}` masks on `SPY` (`60/40` split):
    - `best_in_sample_sharpe`: **`+1.4542`**
    - `same_rule_out_of_sample_sharpe`: **`-0.5544`**
    - `median_in_sample_sharpe`: **`-0.0025`**

---

## 3. Mathematical Formulations & Implementation Details

### 3.1 Walk-Forward Poisson Ratings (`src/tailbench/prem/ratings.py`)
- **Zero-Leakage Loop:** Groups `target_season` (`2425`) by `Date_dt` and fits strictly on `work["Date_dt"] < match_date`.
- **Promoted-Team Prior (`compute_promoted_prior`):** Measures average `(att_h, def_h, att_a, def_a)` of teams entering each season `1..idx-1` that were absent in `i-1`. On `2425` (`1516-2324` history), empirical prior = **`[0.721, 1.263, 0.680, 1.184]`**.
- **Exponential Time Decay + Shrinkage:**
  - Match weight: $w_i = 0.5^{\text{days\_ago}_i / \text{half\_life\_days}}$.
  - Small-sample shrinkage (`shrink_k = 2.5`) pulls team multipliers toward `(1.0, 1.0, 1.0, 1.0)` for returning teams and `promo_prior` for promoted teams.
- **1X2 Conversion (`poisson_1x2`):** Outer product of `poisson.pmf(0..10, lam_h)` and `poisson.pmf(0..10, lam_a)`; sums lower triangle (`Home`), diagonal (`Draw`), upper triangle (`Away`), normalized to `1.0`.

### 3.2 Joint Dixon-Coles Model (`src/tailbench/prem/dixon_coles.py`)
- **Log-Linear Rates:**
  - $\lambda_h = \exp(\mu + \text{home\_adv} + \text{att}_h + \text{def}_a)$
  - $\lambda_a = \exp(\mu + \text{att}_a + \text{def}_h)$
  - Negative `def` = stronger defense (concedes fewer goals).
- **Low-Score Adjustment $\tau(x, y, \lambda_h, \lambda_a, \rho)$:**
  - `(0,0)`: $1 - \lambda_h \lambda_a \rho$
  - `(1,0)`: $1 + \lambda_a \rho$
  - `(0,1)`: $1 + \lambda_h \rho$
  - `(1,1)`: $1 - \rho$
  - All factors clipped at `1e-6` floor to prevent invalid `log` / negative probabilities.
- **Optimization:** Weighted negative log-likelihood + L2 penalty (`l2_reg = 0.05`) minimized via `scipy.optimize.minimize(..., method="L-BFGS-B", maxiter=80)` over a rolling 3-season window (`2223-2425`).

### 3.3 Paper Betting (`src/tailbench/prem/market.py`)
- Refits Dixon-Coles every `7` days (`half_life = 180d`), converts decimal odds `O` to edge `p * O - 1.0`, selects highest-edge outcome above `min_edge`, and stakes `min(0.05, 0.25 * edge / (O - 1.0)) * bankroll` on a `$1,000` starting bankroll.

### 3.4 Quant VaR Backtest & Kupiec POF (`src/tailbench/quant/tail_risk.py`)
- Equal-weight daily portfolio `rets.mean(axis=1)`, rolling `252`-day mean `mu` and std `sigma`.
- **4 Models Evaluated Strictly Out-of-Sample (`i` predicted using `[:i]`):**
  1. `Normal`: `mu + norm.ppf(alpha) * sigma`
  2. `Student-t (df=4)`: `mu + (t.ppf(alpha, df=4) / sqrt(2)) * sigma`
  3. `EWMA Normal`: uses `ewma_var = 0.94 * ewma_var + 0.06 * (r_{i-1} - mu)^2`
  4. `EWMA Student-t (df=4)`: combines `sigma_ewma` with `t.ppf(alpha, df=4) / sqrt(2)`
- **Kupiec POF Test (`kupiec_pof_test`):** Likelihood-ratio test comparing empirical break rate $\hat{p} = x/N$ against promised $\alpha$ under $\chi^2_1$; rejects at `p < 0.05`.

### 3.5 Core Helpers (`src/tailbench/core/`)
- `bootstrap_ci`: `n_boot=2000`, `seed=42`, percentile `2.5%` / `97.5%` CI.
- `calibration_bins`: bins probabilities into `n_bins=5` intervals and computes empirical hit rates.
- `correlation_regime_shift`: Pearson correlation between `SPY` and `TLT` in `<= 2019-12-31` vs `2022-01-01..2022-12-31`.
- `capm_beta`: OLS slope `Cov(asset, market) / Var(market)`.

---

## 4. Complete Measured Results

### 4.1 Premier League `2425` (`380` Matches)
| Model / Benchmark | Brier Score | Notes |
| :--- | :---: | :--- |
| `Half-life 14d` (over-reactive) | `0.6040` | Recency bias hurts predictions |
| `Frozen 2324` | `0.5974` | Baseline |
| `Half-life 365d` | `0.5896` | Too slow |
| `Half-life 90d` | `0.5866` | - |
| `Walk-Forward Poisson 180d` | `0.5839` | Best independent Poisson |
| `Dixon-Coles 180d (weekly refit)` | `0.5832` | Fast CLI mode (`refit_days=7`) |
| **`Dixon-Coles 180d (daily refit)`** | **`0.5818`** | Best model (~70% of gap closed) |
| **Pinnacle Closing Odds (`PSC`)** | **`0.5751`** | Sharp market benchmark |

- **Quarter-Kelly Paper Betting (`2425`):**
  - `PSC`: `3%` edge -> `-2.22%` ROI (`322` bets) | `5%` edge -> `-1.50%` ROI (`295` bets) | `10%` edge -> `-3.11%` ROI (`233` bets)
  - `B365`: `3%` edge -> `-1.36%` ROI (`281` bets) | `5%` edge -> `-0.60%` ROI (`249` bets) | `10%` edge -> `-6.82%` ROI (`184` bets)

### 4.2 Quant `99% VaR` (`alpha = 0.01`) Kupiec Backtest
| Period (`Days`, Expected) | `Normal` | `Student-t (df=4)` | `EWMA Normal` | `EWMA Student-t (df=4)` |
| :--- | :---: | :---: | :---: | :---: |
| **`2020 COVID`** (`253`, exp `2.5`) | `11` (`p=0.0001`) REJ | `8` (`p=0.0058`) REJ | `10` (`p=0.0004`) REJ | `10` (`p=0.0004`) REJ |
| **`2022 Rate Shock`** (`251`, exp `2.5`) | `15` (`p=0.0000`) REJ | `9` (`p=0.0014`) REJ | `7` (`p=0.0195`) REJ | **`3` (`p=0.7630`) PASS** |
| **`Full 2020-2026`** (`1737`, exp `17.4`) | `48` (`p=0.0000`) REJ | `31` (`p=0.0031`) REJ | `45` (`p=0.0000`) REJ | `33` (`p=0.0008`) REJ |

- **Regime Correlation (`SPY` vs `TLT`):** `-0.3510` (`2015-2019`) -> `+0.0848` (`2022`), delta `+0.4358`.
- **CAPM Beta vs `SPY`:** `QQQ = 1.1724`, `GLD = 0.0818`, `TLT = -0.1403`.

---

## 5. Known Limitations, Edge Cases & Engineering Tradeoffs

1. **Optimizer Runtime (`dixon_coles.py`):** `fit_dixon_coles` uses numerical finite-difference gradients in `L-BFGS-B` (`~45` parameters), so daily refits across `120+` matchdates take `~3 minutes` on CPU (`refit_days=7` cuts CLI runtime while shifting `2425` Brier from `0.5818` to `0.5832`). Adding an analytic gradient would cut runtime ~20x.
2. **Score-Only Ceiling (`prem/`):** Dixon-Coles cannot observe injuries, suspensions, or managerial changes; large model-vs-market divergences (`>=10%` edge) reflect missing team news rather than market inefficiency.
3. **Exogenous Jump Risk (`quant/`):** `EWMA (0.94)` adapts cleanly to sustained volatility regimes (`2022`) but cannot anticipate sudden overnight discontinuities (`2020` COVID).
4. **Independence vs. Serial Dependence in Kupiec:** Kupiec POF tests unconditional coverage (total breaks), not whether breaks cluster on consecutive days (Christoffersen independence test is not yet implemented).
5. **Test & Sensor Status:** `11/11` `pytest` passing, `0` `ruff` errors, `owngit_sensor.py --strict` exit `0` (`0` drift, `0` traps; `2` `UNDERSTOOD`, `6` `PARTIAL`).
