"""The gate that turns a score into a decision, and persists it.

A sample passes when its score clears ``quality_pass_score`` *and* it carries no
hard failure (dead frame, too small, absurd aspect ratio).  Passing samples are
still bucketed A/B/C so downstream splitting can stratify on quality instead of
treating "pass" as one homogeneous pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from framelake.config import Settings, get_settings
from framelake.db.models import Frame, QualityReport
from framelake.quality.scorers import QualityScore, score_path

BUCKET_A = 0.80
BUCKET_B = 0.65
BUCKET_C = 0.50


def bucket_for(score: float) -> str:
    if score >= BUCKET_A:
        return "A"
    if score >= BUCKET_B:
        return "B"
    if score >= BUCKET_C:
        return "C"
    return "D"


@dataclass(slots=True)
class GateDecision:
    verdict: str
    bucket: str
    score: float
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def decide(scored: QualityScore, settings: Settings | None = None) -> GateDecision:
    cfg = settings or get_settings()
    passed = (not scored.hard_fail) and scored.score >= cfg.quality_pass_score
    return GateDecision(
        verdict="pass" if passed else "reject",
        bucket=bucket_for(scored.score) if passed else "reject",
        score=scored.score,
        reasons=list(scored.reasons),
        metrics=dict(scored.metrics),
    )


@dataclass(slots=True)
class GateSummary:
    evaluated: int = 0
    passed: int = 0
    rejected: int = 0
    missing_path: int = 0
    unreadable: int = 0
    reason_counts: dict[str, int] = field(default_factory=dict)
    buckets: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "evaluated": self.evaluated,
            "passed": self.passed,
            "rejected": self.rejected,
            "missing_path": self.missing_path,
            "unreadable": self.unreadable,
            "reason_counts": dict(sorted(self.reason_counts.items())),
            "buckets": dict(sorted(self.buckets.items())),
        }


def run_quality_gate(
    session: Session,
    settings: Settings | None = None,
    only_missing: bool = True,
) -> GateSummary:
    """Score every frame (or only the unscored ones) and persist quality rows."""
    cfg = settings or get_settings()
    summary = GateSummary()

    stmt = select(Frame)
    if only_missing:
        stmt = stmt.outerjoin(QualityReport).where(QualityReport.id.is_(None))
    stmt = stmt.options(joinedload(Frame.asset)).order_by(Frame.id)

    for frame in session.execute(stmt).unique().scalars():
        path = frame.path or (frame.asset.uri if frame.asset else None)
        if not path or not Path(path).exists():
            summary.missing_path += 1
            continue
        try:
            scored = score_path(path, settings=cfg)
        except Exception:
            summary.unreadable += 1
            continue
        decision = decide(scored, settings=cfg)
        summary.evaluated += 1
        if decision.verdict == "pass":
            summary.passed += 1
        else:
            summary.rejected += 1
        summary.buckets[decision.bucket] = summary.buckets.get(decision.bucket, 0) + 1
        for reason in decision.reasons:
            key = reason.split(":", 1)[0]
            summary.reason_counts[key] = summary.reason_counts.get(key, 0) + 1

        existing = session.get(QualityReport, frame.id) if frame.quality else None
        report = existing or QualityReport(frame_id=frame.id)
        report.score = decision.score
        report.gate = decision.verdict
        report.bucket = decision.bucket
        report.reasons = list(decision.reasons)
        report.metrics = dict(decision.metrics)
        session.add(report)
        frame.blur_score = float(decision.metrics.get("laplacian_var", 0.0))
        frame.exposure_score = float(decision.metrics.get("exposure_score", 0.0))

    session.flush()
    return summary
