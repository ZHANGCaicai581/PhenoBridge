import numpy as np

from phenobridge.core import PhenoBridgeConfig, derive_probability_thresholds, fit_gmm_probability_thresholds


def test_gmm_thresholds_are_ordered():
    probs = np.array([0.05, 0.08, 0.1, 0.45, 0.5, 0.55, 0.85, 0.9, 0.95], dtype=np.float32)
    pred_thr, low_thr, high_thr = fit_gmm_probability_thresholds(probs)
    assert 0.0 < pred_thr < 1.0
    assert 0.0 < low_thr < high_thr < 1.0


def test_quantile_thresholds_are_monotonic():
    config = PhenoBridgeConfig(
        results_dir="out",
        bulk_csv="bulk.csv",
        sc_h5ad="target.h5ad",
        prediction_threshold_method="quantile",
        cluster_threshold_method="quantile",
    )
    probs = np.linspace(0.01, 0.99, 100, dtype=np.float32)
    thresholds = derive_probability_thresholds(probs, config=config, val_best_threshold=0.5)
    assert 0.0 < thresholds["prediction_threshold"] < 1.0
    assert thresholds["cluster_low_threshold"] < thresholds["cluster_high_threshold"]
