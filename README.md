# tailbench

Ownership-first probabilistic modeling and calibration engine tested on two noisy real-world markets:
1. **Premier League (`prem/`):** Poisson / Dixon-Coles goal modeling, 1,000,000-season GPU Monte Carlo simulations, and Brier / Log-Loss calibration against closing bookmaker odds.
2. **Quant Tail Risk (`quant/`):** Multi-asset Normal vs. Student-t fat-tail `VaR` / `CVaR` simulations (`500,000` GPU paths), crash-regime correlations, Kupiec coverage tests, and a `10,000`-rule overfitting lab.

*(Currently in Phase 0: Colab GPU data harvest and ownership-first Winter Term build.)*
