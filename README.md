# tailbench

**One probabilistic modeling and calibration engine tested on two noisy real-world markets:** Premier League football and multi-asset financial tail risk.

Instead of building black-box predictors that leak future data, `tailbench` measures whether standard statistical models actually stay calibrated when real regimes shift.

---

## Key Empirical Findings

### 1. Premier League Calibration (`2024-25` Season, `380` Matches)

![Premier League Calibration Ladder](docs/assets/prem_brier_ladder.png)

- **Walk-forward updating + promoted-team priors matter:** Freezing `2023-24` ratings gave `0.5974` Brier Score (missing Liverpool's title surge and treating promoted teams as mid-table). Adding historical promoted-team priors (`~0.70x` attack, `~1.22x` defense) and a `180`-day half-life dropped Brier to `0.5839`.
- **Joint schedule-adjusted Dixon-Coles:** Fitting team Attack/Defense ratings jointly with a low-score draw adjustment (`rho`) improved Brier to **`0.5818`** (`0.5832` with weekly refits), closing ~70% of the gap toward **Pinnacle closing odds (`0.5751`)**.
- **Paper-betting reality check (`quarter-Kelly`, `5%` min edge):** Even at `0.5818` Brier, score-only betting returned **`-1.50%` ROI** vs. Pinnacle and **`-0.60%` ROI** vs. Bet365. Demanding a larger `10%` edge actually performed *worse* (`-3.11%` PSC / `-6.82%` B365) because large model-vs-market gaps usually reflect team news (injuries/rotations) that past scores cannot see.

### 2. Quant Tail Risk & Kupiec Backtesting (`SPY`, `QQQ`, `TLT`, `GLD`)

![Quant 2022 Kupiec 99% VaR Backtest](docs/assets/quant_kupiec_2022.png)

- **Neither fat tails alone nor fast volatility alone passed `2022`:** On `99% VaR` (`alpha = 1%`, expected `2.5` breaks across `251` days), `Normal` broke `15` times (`p = 0.0000`), `Student-t (df=4)` broke `9` times (`p = 0.0014`), and `EWMA Normal` broke `7` times (`p = 0.0195`). Combining **`EWMA (0.94) + Student-t (df=4)`** dropped breaks to **`3 / 251` (`p = 0.7630`, PASS)**.
- **Honest limit (`2020 COVID`):** During the sudden overnight shock in `2020`, all four backward-looking models failed Kupiec (`8` to `11` breaks vs. `2.5` expected). No rolling window can foresee an exogenous shock before the first crash week lands.

### 3. Correlation Regime Flip & Overfitting Collapse

![Regime Shift and 10k Overfit Collapse](docs/assets/quant_regime_and_overfit.png)

- **Bond hedge breakdown:** `SPY` vs. `TLT` daily correlation flipped from **`-0.3510`** in calm `2015-2019` to **`+0.0848`** in `2022` (`+0.4358` shift).
- **10,000-rule overfitting demo:** Testing `10,000` random rules on `2015-2021` `SPY` produced a best in-sample Sharpe of **`1.45`**, which immediately collapsed to **`-0.55`** out-of-sample (`2022-2026`).

---

## Quick Start

```bash
uv sync --extra dev
uv run tailbench --plots
uv run pytest -v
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

## Limitations & Ownership
- Score-only football models cannot price lineup/injury news; closing odds remain sharper (`0.5751` vs. `0.5818`).
- `EWMA + Student-t` adapts cleanly to sustained volatility regimes (`2022`), not sudden overnight jumps (`2020`).
- Ownership & verification status for every module is tracked in `PRAS.md`.
