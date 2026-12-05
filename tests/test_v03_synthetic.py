"""v0.3.0 P1 tests: controlled synthetic EWMA regime-shift adaptation trade-off."""

from tailbench.quant.synthetic import evaluate_ewma_lambda, generate_regime_series


def test_generate_regime_series_shape_and_spikes():
    rets, sig = generate_regime_series(seed=7, inject_spikes=True)
    assert len(rets) == 1500
    assert sig[0] == 0.01 and sig[600] == 0.03 and sig[1100] == 0.01
    assert rets[150] == -0.045


def test_synthetic_ewma_adaptation_tradeoff():
    res = evaluate_ewma_lambda(lambdas=(0.80, 0.94, 0.99), n_seeds=40)
    fast, mid, slow = res[0], res[1], res[2]
    # Fast lambda (0.80) detects & recovers faster, but overshoots way more on isolated spikes
    assert fast.detection_delay_days < slow.detection_delay_days
    assert fast.recovery_days < slow.recovery_days
    assert fast.spike_overshoot_pct > mid.spike_overshoot_pct > slow.spike_overshoot_pct
