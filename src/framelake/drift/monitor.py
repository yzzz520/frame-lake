"""Drift monitoring with explicit sample-size guards.

The failure mode of naive drift alerting is noise: a val split with 12 samples
produces a huge PSI from one new label and wakes somebody up at 3am.  So every
feature is evaluated under four rules:

1. **minimum sample size** — below ``drift_min_samples`` the verdict is
   ``insufficient_data``, which is *not* an alert;
2. **sample-size-aware thresholds** — KS additionally has to exceed its
   ``alpha=0.05`` critical value for the observed ``n``;
3. **three statistics** — PSI, KS and JS must agree before the feature escalates
   to ``alert``; a single metric crossing its threshold only yields ``warn``;
4. **worst-case roll-up** — the overall verdict is the worst feature verdict, with
   ``insufficient_data`` never outranking a real signal.
"""

from __future__ import annotations

import datetime as _dt
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from framelake.config import Settings, get_settings
from framelake.db.models import DatasetVersion, DriftReport, QualityReport, VersionItem
from framelake.drift.stats import (
    StatResult,
    compare_numeric,
    js_divergence_categorical,
    ks_pvalue_critical,
    psi_categorical,
)

VERDICT_ORDER = {"ok": 0, "warn": 1, "alert": 2}


@dataclass(slots=True)
class FeatureVerdict:
    feature: str
    kind: str  # "numeric" | "categorical"
    verdict: str
    statistic: str
    value: float
    threshold: float
    baseline_n: int
    current_n: int
    stats: dict[str, float] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "kind": self.kind,
            "verdict": self.verdict,
            "statistic": self.statistic,
            "value": round(self.value, 6),
            "threshold": self.threshold,
            "baseline_n": self.baseline_n,
            "current_n": self.current_n,
            "stats": {k: round(v, 6) for k, v in sorted(self.stats.items())},
            "detail": self.detail,
        }


@dataclass(slots=True)
class DriftVerdict:
    overall: str
    features: list[FeatureVerdict] = field(default_factory=list)
    insufficient: list[str] = field(default_factory=list)
    generated_at: str = ""

    def add(self, feature: FeatureVerdict) -> None:
        self.features.append(feature)
        if feature.verdict == "insufficient_data":
            self.insufficient.append(feature.feature)
            return
        if VERDICT_ORDER.get(feature.verdict, 0) > VERDICT_ORDER.get(self.overall, 0):
            self.overall = feature.verdict

    def as_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall,
            "insufficient": self.insufficient,
            "generated_at": self.generated_at,
            "features": [f.as_dict() for f in self.features],
        }


def _level(value: float, warn: float, alert: float) -> str:
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warn"
    return "ok"


def monitor_numeric(
    feature: str,
    baseline: Sequence[float],
    current: Sequence[float],
    settings: Settings | None = None,
    bins: int = 10,
) -> FeatureVerdict:
    """Compare one numeric feature across two windows."""
    cfg = settings or get_settings()
    base = list(baseline)
    cur = list(current)
    n_base, n_cur = len(base), len(cur)
    if n_base < cfg.drift_min_samples or n_cur < cfg.drift_min_samples:
        return FeatureVerdict(
            feature=feature,
            kind="numeric",
            verdict="insufficient_data",
            statistic="psi",
            value=0.0,
            threshold=cfg.psi_alert,
            baseline_n=n_base,
            current_n=n_cur,
            detail={"min_samples": cfg.drift_min_samples},
        )

    results: dict[str, StatResult] = compare_numeric(base, cur, bins=bins)
    psi_value = results["psi"].value
    ks_value = results["ks"].value
    js_value = results["js"].value
    critical = ks_pvalue_critical(n_base, n_cur)

    psi_level = _level(psi_value, cfg.psi_warn, cfg.psi_alert)
    ks_level = _level(ks_value, max(cfg.ks_warn, critical), max(cfg.ks_alert, critical))
    js_level = _level(js_value, cfg.js_warn, cfg.js_alert)
    levels = {"psi": psi_level, "ks": ks_level, "js": js_level}
    n_alert = sum(1 for level in levels.values() if level == "alert")
    n_warn = sum(1 for level in levels.values() if level == "warn")

    if n_alert >= 2:
        verdict = "alert"
    elif n_alert == 1 or n_warn >= 2:
        verdict = "warn"
    else:
        verdict = "ok"

    dominant = max(
        (("psi", psi_value, cfg.psi_alert), ("ks", ks_value, cfg.ks_alert), ("js", js_value, cfg.js_alert)),
        key=lambda item: item[1] / max(item[2], 1e-9),
    )
    return FeatureVerdict(
        feature=feature,
        kind="numeric",
        verdict=verdict,
        statistic=dominant[0],
        value=dominant[1],
        threshold=dominant[2],
        baseline_n=n_base,
        current_n=n_cur,
        stats={
            "psi": psi_value,
            "ks": ks_value,
            "js": js_value,
            "ks_critical": critical,
            "baseline_mean": sum(base) / n_base,
            "current_mean": sum(cur) / n_cur,
        },
        detail={"levels": levels, "min_samples": cfg.drift_min_samples},
    )


def monitor_categorical(
    feature: str,
    baseline_counts: Mapping[str, int] | Counter[str],
    current_counts: Mapping[str, int] | Counter[str],
    settings: Settings | None = None,
) -> FeatureVerdict:
    """Compare one categorical distribution (labels, device model, ...)."""
    cfg = settings or get_settings()
    base = Counter(baseline_counts)
    cur = Counter(current_counts)
    n_base, n_cur = sum(base.values()), sum(cur.values())
    if n_base < cfg.drift_min_samples or n_cur < cfg.drift_min_samples:
        return FeatureVerdict(
            feature=feature,
            kind="categorical",
            verdict="insufficient_data",
            statistic="psi",
            value=0.0,
            threshold=cfg.psi_alert,
            baseline_n=n_base,
            current_n=n_cur,
            detail={"min_samples": cfg.drift_min_samples},
        )

    psi_value = psi_categorical(dict(base), dict(cur))
    js_value = js_divergence_categorical(dict(base), dict(cur))
    # Label-set churn: fraction of current mass in labels the baseline never saw.
    unseen = sum(count for label, count in cur.items() if label not in base) / n_cur
    psi_level = _level(psi_value, cfg.psi_warn, cfg.psi_alert)
    js_level = _level(js_value, cfg.js_warn, cfg.js_alert)
    levels = {"psi": psi_level, "js": js_level}
    n_alert = sum(1 for level in levels.values() if level == "alert")
    n_warn = sum(1 for level in levels.values() if level == "warn")
    if n_alert >= 2:
        verdict = "alert"
    elif n_alert == 1 or n_warn >= 2:
        verdict = "warn"
    else:
        verdict = "ok"

    return FeatureVerdict(
        feature=feature,
        kind="categorical",
        verdict=verdict,
        statistic="psi"
        if VERDICT_ORDER[psi_level] >= VERDICT_ORDER[js_level]
        else "js",
        value=psi_value,
        threshold=cfg.psi_alert,
        baseline_n=n_base,
        current_n=n_cur,
        stats={"psi": psi_value, "js": js_value, "unseen_mass": unseen},
        detail={
            "levels": levels,
            "baseline_labels": dict(sorted(base.items())),
            "current_labels": dict(sorted(cur.items())),
        },
    )


def monitor_features(
    baseline: Mapping[str, Any],
    current: Mapping[str, Any],
    settings: Settings | None = None,
) -> DriftVerdict:
    """Evaluate every feature present in both windows.

    Keys ending in ``__cat`` are treated as categorical Counters; everything else
    must be a numeric sequence.
    """
    cfg = settings or get_settings()
    verdict = DriftVerdict(
        overall="ok",
        generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    )
    for name in sorted(set(baseline) & set(current)):
        base_value = baseline[name]
        cur_value = current[name]
        if name.endswith("__cat"):
            verdict.add(monitor_categorical(name, base_value, cur_value, settings=cfg))
        else:
            verdict.add(monitor_numeric(name, base_value, cur_value, settings=cfg))
    return verdict


def version_features(session: Session, version_id: int) -> dict[str, Any]:
    """Extract the monitored feature vectors of one frozen version.

    Numeric features come from the persisted quality metrics (brightness = mean
    luminance, resolution = min side); the categorical one is the label mix.
    """
    stmt = (
        select(QualityReport.metrics, VersionItem.label_ref)
        .join(VersionItem, VersionItem.frame_id == QualityReport.frame_id)
        .where(VersionItem.version_id == version_id)
    )
    brightness: list[float] = []
    resolution: list[float] = []
    labels: Counter[str] = Counter()
    for metrics, label in session.execute(stmt).all():
        data = metrics or {}
        mean = data.get("mean")
        if mean is not None:
            brightness.append(float(mean))
        min_side = data.get("min_side")
        if min_side is not None:
            resolution.append(float(min_side))
        labels[str(label or "unknown")] += 1
    return {
        "brightness": brightness,
        "resolution": resolution,
        "label__cat": labels,
    }


def compare_versions(
    session: Session,
    baseline_version_id: int,
    current_version_id: int,
    settings: Settings | None = None,
) -> DriftVerdict:
    baseline = version_features(session, baseline_version_id)
    current = version_features(session, current_version_id)
    return monitor_features(baseline, current, settings=settings)


def latest_version_id(session: Session, dataset_id: int) -> int | None:
    return session.execute(
        select(DatasetVersion.id)
        .where(DatasetVersion.dataset_id == dataset_id, DatasetVersion.frozen_at.is_not(None))
        .order_by(DatasetVersion.id.desc())
    ).scalars().first()


def persist_verdict(session: Session, version_id: int, verdict: DriftVerdict) -> int:
    """Write one ``drift_report`` row per feature (idempotent per version+feature)."""
    written = 0
    for feature in verdict.features:
        row = session.execute(
            select(DriftReport).where(
                DriftReport.version_id == version_id, DriftReport.feature == feature.feature
            )
        ).scalar_one_or_none()
        report = row or DriftReport(version_id=version_id, feature=feature.feature)
        report.statistic = feature.statistic
        report.value = float(feature.value)
        report.threshold = float(feature.threshold)
        report.verdict = feature.verdict
        report.window = "baseline_vs_current"
        report.n_baseline = feature.baseline_n
        report.n_current = feature.current_n
        report.detail = {
            "kind": feature.kind,
            "stats": feature.stats,
            "detail": feature.detail,
            "overall": verdict.overall,
        }
        session.add(report)
        written += 1
    session.flush()
    return written


def frame_luma(session: Session, version_id: int) -> list[float]:
    """Mean luminance per item — used for ad-hoc drift checks in the CLI."""
    stmt = (
        select(QualityReport.metrics)
        .join(VersionItem, VersionItem.frame_id == QualityReport.frame_id)
        .where(VersionItem.version_id == version_id)
    )
    out: list[float] = []
    for (metrics,) in session.execute(stmt).all():
        if metrics and metrics.get("mean") is not None:
            out.append(float(metrics["mean"]))
    return out
