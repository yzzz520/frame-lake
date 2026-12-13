"""Distribution-comparison statistics, implemented on numpy only.

Three complementary views of "did this distribution move?":

* **PSI** (population stability index) — bucketed, the standard monitoring metric;
  insensitive to sample size, which is exactly why it needs a guard rail.
* **KS** (two-sample Kolmogorov–Smirnov) — max CDF gap, sensitive to shifts
  anywhere in the distribution, sample-size aware (``sqrt(n)`` in the statistic).
* **JS** (Jensen–Shannon divergence) — symmetric, bounded in ``[0, ln 2]``, works
  on both numeric histograms and categorical proportions.

Every function returns the statistic and the sample sizes it was computed from,
so the caller can refuse to alert on thin data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

EPS = 1e-12


def _as_1d(values: Sequence[float] | np.ndarray, name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN/inf")
    return arr


def histogram_proportions(
    values: Sequence[float] | np.ndarray,
    bins: int | np.ndarray = 10,
    value_range: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised histogram (density sums to 1) plus bin edges."""
    arr = _as_1d(values)
    counts, edges = np.histogram(arr, bins=bins, range=value_range)
    total = counts.sum()
    if total == 0:  # pragma: no cover - impossible with a non-empty array
        raise ValueError("empty histogram")
    return counts.astype(np.float64) / total, edges


def psi(
    baseline: Sequence[float],
    current: Sequence[float],
    bins: int = 10,
    bucket_edges: np.ndarray | None = None,
    smoothing: float = 0.5,
) -> float:
    """Population stability index.

    Buckets come from the **baseline** quantiles (or explicit edges), so a
    distribution shift shows up as mass moving between fixed buckets instead of
    the buckets silently following the new data.

    Proportions get additive (Laplace) smoothing, ``(count + s) / (n + s*bins)``.
    Without it a single empty bucket multiplies a ``1e-12`` floor by ``ln(1e11)``
    and reports PSI in the tens for two *identical* small samples — the classic
    small-sample false positive this platform exists to avoid.
    """
    base = _as_1d(baseline, "baseline")
    cur = _as_1d(current, "current")
    if bucket_edges is None:
        quantiles = np.linspace(0, 100, bins + 1)
        edges = np.unique(np.percentile(base, quantiles))
        if edges.size < 2:  # constant baseline: one bucket covers everything
            edges = np.array([base[0] - 0.5, base[0] + 0.5], dtype=np.float64)
    else:
        edges = np.asarray(bucket_edges, dtype=np.float64)
    edges = edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf

    base_counts, _ = np.histogram(base, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    n_buckets = len(base_counts)
    if smoothing < 0:
        raise ValueError("smoothing must be non-negative")
    base_p = (base_counts + smoothing) / (base.size + smoothing * n_buckets)
    cur_p = (cur_counts + smoothing) / (cur.size + smoothing * n_buckets)
    return float(np.sum((cur_p - base_p) * np.log(cur_p / base_p)))


def psi_categorical(
    baseline_counts: dict[str, float] | Sequence[float],
    current_counts: dict[str, float] | Sequence[float],
    smoothing: float = 0.5,
) -> float:
    """PSI over categorical proportions (label distribution, device model, ...)."""
    if isinstance(baseline_counts, dict):
        keys = sorted(set(baseline_counts) | set(current_counts))
        base = np.array([float(baseline_counts.get(k, 0.0)) for k in keys])
        cur = np.array([float(current_counts.get(k, 0.0)) for k in keys])
    else:
        base = np.asarray(baseline_counts, dtype=np.float64)
        cur = np.asarray(current_counts, dtype=np.float64)
    if base.sum() <= 0 or cur.sum() <= 0:
        raise ValueError("counts must sum to a positive value")
    n_cat = base.size
    base_p = (base + smoothing) / (base.sum() + smoothing * n_cat)
    cur_p = (cur + smoothing) / (cur.sum() + smoothing * n_cat)
    return float(np.sum((cur_p - base_p) * np.log(cur_p / base_p)))


def ks_statistic(baseline: Sequence[float], current: Sequence[float]) -> float:
    """Two-sample Kolmogorov–Smirnov statistic — max gap of the empirical CDFs.

    Implemented as a merge over the two sorted samples, ``O(n log n)`` with no
    dependence on scipy.
    """
    base = np.sort(_as_1d(baseline, "baseline"))
    cur = np.sort(_as_1d(current, "current"))
    grid = np.concatenate([base, cur])
    cdf_base = np.searchsorted(base, grid, side="right") / base.size
    cdf_cur = np.searchsorted(cur, grid, side="right") / cur.size
    return float(np.max(np.abs(cdf_base - cdf_cur)))


def ks_pvalue_critical(n_base: int, n_cur: int, alpha: float = 0.05) -> float:
    """Asymptotic KS critical value ``c(alpha) * sqrt((n+m)/(nm))``.

    Used as a scale reference so an alert can require both a statistic above the
    threshold *and* a value above the critical band for the available sample size.
    """
    if n_base <= 0 or n_cur <= 0:
        raise ValueError("sample sizes must be positive")
    c_alpha = float(np.sqrt(-0.5 * np.log(alpha / 2.0)))
    return c_alpha * float(np.sqrt((n_base + n_cur) / (n_base * n_cur)))


def js_divergence(
    baseline: Sequence[float],
    current: Sequence[float],
    bins: int = 20,
    bucket_edges: np.ndarray | None = None,
    epsilon: float = EPS,
) -> float:
    """Jensen–Shannon divergence (base-2 log, so the result is in ``[0, 1]``)."""
    base = _as_1d(baseline, "baseline")
    cur = _as_1d(current, "current")
    if bucket_edges is None:
        edges = np.unique(np.percentile(np.concatenate([base, cur]), np.linspace(0, 100, bins + 1)))
        if edges.size < 2:
            return 0.0
    else:
        edges = np.asarray(bucket_edges, dtype=np.float64)
    edges = edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    base_counts, _ = np.histogram(base, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    base_p = np.maximum(base_counts / base.size, epsilon)
    cur_p = np.maximum(cur_counts / cur.size, epsilon)
    mid = 0.5 * (base_p + cur_p)

    def _kl(p: np.ndarray, q: np.ndarray) -> float:
        return float(np.sum(p * np.log2(p / q)))

    return max(0.0, 0.5 * _kl(base_p, mid) + 0.5 * _kl(cur_p, mid))


def js_divergence_categorical(
    baseline_counts: dict[str, float] | Sequence[float],
    current_counts: dict[str, float] | Sequence[float],
    epsilon: float = EPS,
) -> float:
    if isinstance(baseline_counts, dict):
        keys = sorted(set(baseline_counts) | set(current_counts))
        base = np.array([float(baseline_counts.get(k, 0.0)) for k in keys])
        cur = np.array([float(current_counts.get(k, 0.0)) for k in keys])
    else:
        base = np.asarray(baseline_counts, dtype=np.float64)
        cur = np.asarray(current_counts, dtype=np.float64)
    if base.sum() <= 0 or cur.sum() <= 0:
        raise ValueError("counts must sum to a positive value")
    base_p = np.maximum(base / base.sum(), epsilon)
    cur_p = np.maximum(cur / cur.sum(), epsilon)
    mid = 0.5 * (base_p + cur_p)
    return max(
        0.0,
        0.5 * float(np.sum(base_p * np.log2(base_p / mid)))
        + 0.5 * float(np.sum(cur_p * np.log2(cur_p / mid))),
    )


@dataclass(slots=True)
class StatResult:
    statistic: str
    value: float
    baseline_n: int
    current_n: int
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "statistic": self.statistic,
            "value": round(self.value, 6),
            "baseline_n": self.baseline_n,
            "current_n": self.current_n,
            **self.extra,
        }


def compare_numeric(
    baseline: Sequence[float], current: Sequence[float], bins: int = 10
) -> dict[str, StatResult]:
    """PSI + KS + JS in one pass over the same two samples."""
    base = _as_1d(baseline, "baseline")
    cur = _as_1d(current, "current")
    return {
        "psi": StatResult("psi", psi(base, cur, bins=bins), base.size, cur.size),
        "ks": StatResult(
            "ks",
            ks_statistic(base, cur),
            base.size,
            cur.size,
            {
                "ks_critical_0.05": round(
                    ks_pvalue_critical(base.size, cur.size), 6
                )
            },
        ),
        "js": StatResult("js", js_divergence(base, cur, bins=bins), base.size, cur.size),
    }
