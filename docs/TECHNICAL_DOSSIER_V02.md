# tailbench: Technical Dossier (`v0.2.1`)

Complete end-to-end technical specification, methodology upgrades, measured outputs, statistical uncertainty bounds, provenance controls, and open limitations for `prasiddhadshrestha/tailbench` (`v0.2.1`, `dad0531` + `docs(pras)` `3a8d857`).

---

## 1. Research Thesis & Positioning (`v0.1.0` -> `v0.2.0`)

`v0.2.0` shifts `tailbench` from a dual-domain forecasting demo to a unified investigation of **model reliability under distribution shift**:

> *How much should we trust a model trained on yesterday's world when tomorrow's world behaves differently, and when does adaptation improve reliability vs. overreact to noise?*

| Shared Research Concept | Premier League (`prem/`) | Quant Tail Risk (`quant/`) |
| :--- | :--- | :--- |
| **Forecast Target** | `1X2` match probabilities | Daily portfolio loss quantile (`99% VaR`) |
| **Calibration Metric** | Brier Score (`0.5818` vs `0.5751` Pinnacle) | Break rate, Christoffersen `p_ind` / `p_cc`, excess severity |
| **Distribution Shift** | Team form, injuries, promoted-team cold start | Volatility clustering, correlation regime flips (`SPY`/`TLT`) |
| **Adaptation Mechanism** | Time-decayed ratings (`half_life_days = 180`) | RiskMetrics `0.94` EWMA variance (`sigma_ewma`) |
| **Over-Adaptation Failure** | `14`-day half-life (`0.6040` Brier, reacts to noise) | *(not tested on short `lambda < 0.94` yet)* |
| **Under-Adaptation Failure** | `Frozen 2324` (`0.5974` Brier) | Abrupt overnight shock (`2020 COVID`, `10` breaks) |
| **Decision Consequence** | Quarter-Kelly paper-betting ROI (`[-16.4%, +24.1%]`) | Unhedged tail exposure & `10k`-rule overfitting (`+1.45 -> -0.55`) |

---

## 2. Updated Architecture & Provenance (`v0.2.0`)

```text
tailbench/
├── notebooks/phase0_colab_harvest.ipynb        # T4 GPU data & Monte Carlo harvest
├── data/harvested/
│   ├── manifest.json                           # NEW v0.2: SHA-256 hashes, sizes, schemas, URLs
│   ├── prem_10seasons.parquet                  # 3,800 matches (1516-2425) + B365/PSC odds
│   ├── prem_1m_season_summary.parquet          # 1,000,000 simulated 2425 seasons (frozen 2324)
│   ├── quant_daily_returns.parquet             # 2015-2026 daily returns (SPY, QQQ, TLT, GLD)
│   ├── quant_500k_tail_summary.json            # 500k-path Normal vs Student-t VaR/CVaR
│   └── quant_10k_overfit_summary.json          # 10k random-rule Sharpe collapse
├── src/tailbench/
│   ├── core/
│   │   ├── calibration.py                      # bootstrap_ci, paired_bootstrap_ci, block_bootstrap_ci, calibration_bins
│   │   ├── deterioration.py                    # NEW v0.2: rolling_prem_brier, rolling_quant_break_rate, plot
│   │   └── regimes.py                          # correlation_regime_shift, capm_beta
│   ├── prem/
│   │   ├── ratings.py                          # Walk-forward Poisson + promoted priors + shrink_k=2.5
│   │   ├── dixon_coles.py                      # Joint log-rating L-BFGS-B + tau audit + paired eval
│   │   └── market.py                           # Quarter-Kelly walk-forward betting + ROI bootstrap CI
│   ├── quant/
│   │   └── tail_risk.py                        # 4-way VaR + Kupiec POF + Christoffersen ind/CC + severity
│   └── cli.py                                  # Reproducible CLI + 4 PNG charts
├── docs/assets/
│   ├── prem_brier_ladder.png
│   ├── quant_kupiec_2022.png
│   ├── quant_regime_and_overfit.png
│   └── rolling_deterioration.png               # NEW v0.2: rolling Prem Brier & Quant 6-mo VaR break %
├── tests/                                      # test_core, test_prem_ratings, test_dixon_coles, test_market,
│                                               # test_tail_risk, test_cli, test_v02_priority1/2/3
└── PRAS.md                                     # 2 UNDERSTOOD, 7 PARTIAL, 0 UNVERIFIED, 0 drift
```

---

## 3. Priority 1: Statistical Validity & Admissibility (`1b5d364`)

### 3.1 Paired & Matchweek-Block Bootstrap (`core/calibration.py`, `prem/dixon_coles.py`)
- Computed per-match Brier scores for `Dixon-Coles (180d, refit_days=7)` and `Pinnacle Closing (PSC)` across `380` `2425` matches.
- Tested sensitivity to odds de-vigging method:
  - **Proportional margin removal:** `PSC Brier = 0.5751`
  - **Additive margin removal:** `PSC Brier = 0.5754` (`0.0003` delta; benchmark is insensitive to de-vigging choice).
- **Mean paired difference (`DC - PSC_prop`):** **`+0.0081`** (`DC = 0.5832` vs `PSC = 0.5751`)
  - **Match-level 95% paired bootstrap CI (`n_boot=2000`):** `[-0.0047, +0.0201]`
  - **Matchweek-block 95% bootstrap CI (`7`-day clusters):** `[-0.0042, +0.0205]`
- **Interpretation:** Because `0.0000` lies inside both intervals, Pinnacle's `0.0081` edge over 1 season is directional rather than statistically separated at `p < 0.05`.

### 3.2 Paper-Betting ROI Uncertainty (`prem/market.py`)
- Quarter-Kelly (`0.25`, capped at `5%` bankroll/bet, `5%` min edge) on `$1,000` starting bankroll:
  - **`PSC`:** `ROI = -1.50%`, 95% per-bet bootstrap CI = **`[-16.42%, +24.09%]`** (`295` bets)
  - **`B365`:** `ROI = -0.60%`, 95% per-bet bootstrap CI = **`[-11.87%, +30.92%]`** (`249` bets)
- **Interpretation:** Single-season `380`-match ROI cannot statistically reject `0%` expected return; the wide CI reflects binary/skewed payout variance.

### 3.3 Dixon-Coles `tau` Admissibility & Truncation Audit (`prem/dixon_coles.py`)
- Audited all `380` `2425` match predictions in `evaluate_dixon_coles_paired_audit`:
  - **`tau_clip_count = 0`** (`1e-6` safety floor never activated; all four $\tau$ factors stayed naturally positive).
  - **Pre-normalization `11x11` goal grid (`0..10` goals per team) mass range (measured after `tau` adjustment & truncation):** `[0.997954, 1.000000]` (maximum truncation loss `0.205%`).

---

## 4. Priority 2: Christoffersen Independence & Severity (`9c6616e`)

Added `christoffersen_ind_test` (1998 Markov transition likelihood-ratio test on binary hit sequences `I_t`), conditional coverage `p_cc` (`chi2` `df=2` on `LR_uc + LR_ind`), and empirical excess loss (`cutoff - r_today` on break days) to `src/tailbench/quant/tail_risk.py`.

### Live `99% VaR` (`alpha = 0.01`) Results

| Period (`Days`, Exp) | Model | Breaks (`n11` consecutive-break transitions) | `p_uc` (Kupiec) | `p_ind` (Christoffersen) | `p_cc` (Combined) | `avg_ex` / `max_ex` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`2020 COVID`** (`253`, `2.5`) | `Normal` | `11` (`2`) | `0.0001` | `0.0764` | `0.0001` | `1.47%` / `4.27%` | REJECTED |
| **`2020 COVID`** (`253`, `2.5`) | `Student-t(df=4)` | `8` (`2`) | `0.0058` | `0.0177` | `0.0013` | `1.80%` / `4.09%` | REJECTED |
| **`2020 COVID`** (`253`, `2.5`) | `EWMA Normal` | `10` (`2`) | `0.0004` | `0.0500` | `0.0002` | `0.91%` / `2.36%` | REJECTED |
| **`2020 COVID`** (`253`, `2.5`) | `EWMA Student-t(df=4)` | `10` (`2`) | `0.0004` | `0.0500` | `0.0002` | **`0.67%` / `1.91%`** | REJECTED |
| **`2022 Rate Shock`** (`251`, `2.5`) | `Normal` | `15` (`0`) | `0.0000` | `0.1663` | `0.0000` | `0.43%` / `1.81%` | REJECTED |
| **`2022 Rate Shock`** (`251`, `2.5`) | `Student-t(df=4)` | `9` (`0`) | `0.0014` | `0.4122` | `0.0044` | `0.46%` / `1.57%` | REJECTED |
| **`2022 Rate Shock`** (`251`, `2.5`) | `EWMA Normal` | `7` (`0`) | `0.0195` | `0.5254` | `0.0533` | `0.34%` / `1.04%` | REJECTED |
| **`2022 Rate Shock`** (`251`, `2.5`) | **`EWMA Student-t(df=4)`** | **`3` (`0`)** | **`0.7630`** | **`0.7872`** | **`0.9214`** | **`0.30%` / `0.69%`** | **PASS** |
| **`Full 2020-2026`** (`1737`, `17.4`) | `Normal` | `48` (`3`) | `0.0000` | `0.1962` | `0.0000` | `0.71%` / `4.27%` | REJECTED |
| **`Full 2020-2026`** (`1737`, `17.4`) | `Student-t(df=4)` | `31` (`3`) | `0.0031` | `0.0174` | `0.0007` | `0.82%` / `4.09%` | REJECTED |
| **`Full 2020-2026`** (`1737`, `17.4`) | `EWMA Normal` | `45` (`3`) | `0.0000` | `0.1418` | `0.0000` | `0.57%` / `2.36%` | REJECTED |
| **`Full 2020-2026`** (`1737`, `17.4`) | `EWMA Student-t(df=4)` | `33` (`3`) | `0.0008` | `0.0253` | `0.0003` | **`0.53%` / `1.91%`** | REJECTED |

### Key Takeaways From Priority 2
- **`2022` Non-Rejection (Sparse-Sample Caveat):** `EWMA Student-t(df=4)` was not rejected by Kupiec (`0.7630`), exact binomial (`p_binom = 0.7431`), Christoffersen independence (`0.7872`), or combined coverage (`0.9214`) with `0` consecutive-break transitions and `0.69%` max excess loss (vs `1.81%` for `Normal`, where `p_binom = 0.0000`). Failure to reject on `251` days (`E[X]=2.51`) is not proof of universal calibration.
- **`2020` Severity Gap:** Counting alone (`11` vs `10` breaks) hid that `EWMA Student-t` cut worst-case overshoot in half (`1.91%` vs `4.27%`) and average overshoot by >50% (`0.67%` vs `1.47%`).
- **`2020-2026` Consecutive-Break Transitions:** All models exhibited `n11 = 3` consecutive-break transitions over `1,737` days (`p_ind = 0.0253` for `EWMA Student-t`), confirming short-term under-adaptation lag during sudden regime jumps.

---

## 5. Priority 3: Rolling Deterioration & SHA-256 Provenance (`a9ae128`)

- **Provenance Manifest (`data/harvested/manifest.json`):** Stores `generated_utc`, source URLs/specs, byte counts, row/column metadata, and `SHA-256` digests for all 5 harvested artifacts, enforced by `tests/test_v02_priority3.py::test_harvested_manifest_hashes_match`.
- **Rolling Deterioration (`src/tailbench/core/deterioration.py`):**
  - `rolling_prem_brier`: `40`-match rolling Brier across `2425` (`Frozen 2324` vs `Dixon-Coles 180d` vs `Pinnacle`).
  - `rolling_quant_break_rate`: `126`-day (~6-month) rolling `99% VaR` break rate (`Normal` vs `EWMA Student-t`) across `2020-2026`, rendered to `docs/assets/rolling_deterioration.png`.

---

## 6. Verification & Open Gaps Remaining After `v0.2.1`

- **Verified Checks (`dad0531` / `3a8d857`):**
  - `uv run ruff check src tests`: `0` errors
  - `uv run pytest -v` (full repository suite): **`20/20` passed** (`596.78s`)
  - `owngit_sensor.py --strict`: exit `0` (`0` drift, `0` traps, `0` `UNVERIFIED`; `2` `UNDERSTOOD`, `7` `PARTIAL`, `5` logged Failure Nodes `FN-01`..`FN-05` in `docs/pras/failure-nodes.md`)
- **Still Open for Future `v0.3.0`:**
  1. Historical block bootstrap vs. parametric `500k` Monte Carlo in `quant/`.
  2. Multi-season (`1516-2425`) walk-forward Brier & ROI aggregation in `prem/` (to shrink the `[-16%, +24%]` 1-season ROI CI).
  3. Analytic gradient for `fit_dixon_coles` to cut daily-refit runtime (`~2-3 min` -> `<10s`).
  4. Completing `PRAS.md` traces for the `7` remaining `PARTIAL` modules during Winter `STAT 200` to reach `ZONE 2: OWNED`.
