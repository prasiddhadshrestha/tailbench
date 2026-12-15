# Failure Nodes & Progression Log (`tailbench`: `v0.1.0 -> v0.2.0 -> v0.2.1`)

Every real failure, bug, and methodological correction observed during the build—kept verbatim so the repository reflects genuine engineering and research progression.

---

## `FN-01`: Cold-Start `1.0` Default for Promoted Teams (`v0.1.0` Phase 0)
- **Observed:** `notebooks/phase0_colab_harvest.ipynb` used `.get(team, 1.0)` for teams absent from `2023-24`, predicting `~48.9` points (`8th-10th` place) for `Leicester`, `Southampton`, and `Ipswich`. Actual `2024-25` totals were `25`, `12`, and `22` (all three relegated).
- **Root Cause:** Unseen teams received an average mid-table Premier League prior (`1.0`).
- **Fix:** Added `compute_promoted_prior()` in `src/tailbench/prem/ratings.py` measuring historical promoted-team multipliers strictly prior to `target_season` (`[0.721, 1.263, 0.680, 1.184]`).

---

## `FN-02`: `shrink_k = 8.0` Drowning Out Time-Decayed Weights (`v0.1.0`)
- **Observed:** First `pytest` run of `test_walk_forward_beats_frozen_baseline` failed: `90d` walk-forward scored **`0.6062` Brier**, worse than `Frozen 2324` (`0.5974`).
- **Root Cause:** With `90d` exponential decay, effective sample weights per team summed to `~4.0`, so `shrink_k = 8.0` forced ~67% of every team's rating back toward `1.0`.
- **Fix:** Lowered `shrink_k` to `2.5` and anchored promoted teams toward `promo_prior` (`2425` Brier improved to `0.5839`).

---

## `FN-03`: Over-Adaptation (`14d` Half-Life) & the `10%` Edge Bar (`v0.1.0` model, superseded)
- **Observed:** Setting `half_life_days = 14.0` degraded Brier to `0.6040` (worse than `Frozen 2324` `0.5974`). In the superseded `v0.1.0` ratings model, raising `min_edge` from `5%` to `10%` moved ROI from `-1.50% -> -3.11%` (`PSC`) and `-0.60% -> -6.82%` (`B365`). On the current `v0.3.0` Dixon-Coles model (`2024-25`, `380` matches), flat-stake ROI moves `+2.43% -> +2.17%` (`PSC`) and `+9.25% -> +0.10%` (`B365`), with every 95% CI spanning zero.
- **Root Cause:** `14d` decay over-adapts to 2-week score noise; on one season of betting, raising the edge bar did not improve ROI and every interval includes zero.
- **Decision:** Kept as an explicit negative finding; `180d` half-life retained (`0.5818` daily / `0.5832` weekly Dixon-Coles).

---

## `FN-04`: Flat `252d` Window Lag & Overnight Exogenous Shocks (`v0.1.0 -> v0.2.0`)
- **Observed:** Rolling `252d` `Normal` (`15` breaks) and `Student-t` (`9` breaks) were both rejected in `2022` (`99% VaR`). Adding RiskMetrics `0.94` EWMA + `Student-t(df=4)` dropped `2022` breaks to `3/251` (`0` consecutive-break transitions, `p_cc=0.9214`). However, all 4 models were rejected on `2020 COVID` (`8-11` breaks) and showed `n11=3` consecutive-break transitions across `2020-2026`.
- **Root Cause:** Backward-looking windows suffer **under-adaptation lag** during abrupt overnight discontinuities (`2020`), even though `EWMA + Student-t` cut worst-case overshoot severity by >50% (`max_ex = 1.91%` vs `4.27%` Normal).

---

## `FN-05`: Statistical Precision & Uncertainty Corrections (`v0.2.0 -> v0.2.1`)
- **Observed (via V2 Audit):**
  1. Point estimates reported without uncertainty (`DC - PSC`, `ROI`).
  2. `n11` mislabeled as `"clusters"` instead of `consecutive-break transitions`.
  3. Sparse `2022` (`3/251`, `E[X]=2.51`) relied only on asymptotic chi-square Kupiec/Christoffersen tests.
  4. `2020 COVID` mislabeled as over-reaction instead of under-adaptation; `11x11` goal grid (`0..10`) mislabeled `10x10`.
- **Fix (`1b5d364`, `9c6616e`, `dad0531`):** Added paired & 7-day block bootstrap CIs (`[-0.0042, +0.0205]`), per-bet ROI CIs (`PSC [-16.42%, +24.09%]`), exact binomial coverage check (`binom_p_value=0.7431`), SHA-256 `manifest.json`, and corrected all terminology (`20/20` full-suite pytest).
