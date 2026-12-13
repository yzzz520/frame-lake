"""Drift statistics and the verdict logic."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from framelake.config import get_settings
from framelake.drift.monitor import monitor_categorical, monitor_features, monitor_numeric
from framelake.drift.stats import (
    compare_numeric,
    js_divergence,
    js_divergence_categorical,
    ks_pvalue_critical,
    ks_statistic,
    psi,
    psi_categorical,
)

RNG = np.random.default_rng(20240517)


def test_psi_near_zero_for_same_distribution() -> None:
    base = RNG.normal(120, 15, size=500)
    cur = RNG.normal(120, 15, size=500)
    assert psi(base, cur) < 0.05


def test_psi_detects_shift() -> None:
    base = RNG.normal(120, 15, size=500)
    cur = RNG.normal(160, 15, size=500)
    assert psi(base, cur) > 0.25


def test_psi_categorical() -> None:
    base = {"pano": 60, "sport": 30, "night": 10}
    same = {"pano": 58, "sport": 32, "night": 10}
    shifted = {"pano": 10, "sport": 20, "night": 70}
    assert psi_categorical(base, same) < 0.05
    assert psi_categorical(base, shifted) > 0.25


def test_ks_statistic_known_values() -> None:
    assert ks_statistic([1, 2, 3, 4], [1, 2, 3, 4]) == 0.0
    # disjoint samples → maximum possible gap of 1.0
    assert ks_statistic([1, 2, 3], [10, 11, 12]) == pytest.approx(1.0)
    # half-shifted samples → 0.5
    assert ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]) == pytest.approx(0.5)


def test_ks_grows_with_sample_size_significance() -> None:
    small = ks_pvalue_critical(10, 10)
    large = ks_pvalue_critical(1000, 1000)
    assert small > large


def test_js_is_bounded_and_symmetric() -> None:
    a = RNG.normal(0, 1, size=400)
    b = RNG.normal(0.5, 1, size=400)
    same = RNG.normal(0, 1, size=400)
    assert js_divergence(a, same) < 0.1
    assert js_divergence(a, b) > js_divergence(a, same)
    assert 0.0 <= js_divergence(a, b) <= 1.0
    assert js_divergence(a, b) == pytest.approx(js_divergence(b, a))


def test_js_categorical() -> None:
    assert js_divergence_categorical({"a": 50, "b": 50}, {"a": 50, "b": 50}) == pytest.approx(0.0)
    assert js_divergence_categorical({"a": 50, "b": 50}, {"a": 1, "b": 99}) > 0.2


def test_compare_numeric_bundles_statistics() -> None:
    base = RNG.normal(100, 10, size=300)
    cur = RNG.normal(101, 10, size=300)
    results = compare_numeric(base, cur)
    assert set(results) == {"psi", "ks", "js"}
    assert results["psi"].baseline_n == 300
    assert "ks_critical_0.05" in results["ks"].extra


def test_monitor_reports_insufficient_data_below_threshold() -> None:
    cfg = get_settings()
    small = [1.0] * (cfg.drift_min_samples - 1)
    verdict = monitor_numeric("brightness", small, small + [2.0])
    assert verdict.verdict == "insufficient_data"
    assert verdict.detail["min_samples"] == cfg.drift_min_samples


def test_monitor_ok_for_same_distribution() -> None:
    base = RNG.normal(120, 12, size=400)
    cur = RNG.normal(120, 12, size=400)
    verdict = monitor_numeric("brightness", base, cur)
    assert verdict.verdict == "ok", verdict.as_dict()
    assert verdict.baseline_n == 400


def test_monitor_alert_for_shifted_distribution() -> None:
    base = RNG.normal(120, 12, size=400)
    cur = RNG.normal(175, 12, size=400)
    verdict = monitor_numeric("brightness", base, cur)
    assert verdict.verdict == "alert"
    assert verdict.stats["psi"] > 0.25
    assert verdict.stats["ks"] > 0.3


def test_monitor_categorical_alert() -> None:
    base = Counter({"pano": 200, "sport": 150, "night": 150})
    cur = Counter({"pano": 30, "sport": 60, "night": 410})
    verdict = monitor_categorical("label__cat", base, cur)
    assert verdict.verdict == "alert"
    assert verdict.stats["js"] > 0.1


def test_monitor_features_rolls_up_worst_verdict() -> None:
    base = {
        "brightness": list(RNG.normal(120, 12, size=200)),
        "resolution": [288.0] * 200,
        "label__cat": Counter({"pano": 100, "sport": 100}),
    }
    same = {
        "brightness": list(RNG.normal(120, 12, size=200)),
        "resolution": [288.0] * 200,
        "label__cat": Counter({"pano": 100, "sport": 100}),
    }
    shifted = {
        "brightness": list(RNG.normal(180, 12, size=200)),
        "resolution": [288.0] * 200,
        "label__cat": Counter({"pano": 20, "sport": 180}),
    }
    assert monitor_features(base, same).overall == "ok"
    verdict = monitor_features(base, shifted)
    assert verdict.overall == "alert"
    assert "brightness" in {f.feature for f in verdict.features}


def test_empty_input_rejected() -> None:
    with pytest.raises(ValueError):
        psi([], [1.0, 2.0])
    with pytest.raises(ValueError):
        ks_statistic([1.0], [])
