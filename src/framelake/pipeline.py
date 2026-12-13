"""Pipeline orchestration shared by the CLI, the API and the benchmark.

Stage order is fixed and every stage is re-runnable on its own:

``synth → ingest → quality gate → dedup → split → freeze → drift → export``

The functions here are thin: each one loads the rows it needs, calls the stage
module, persists the result and returns a plain dict.  Keeping them out of the API
layer means the CLI demo and ``POST /datasets/{id}/versions`` execute *the same*
code path — the benchmark numbers therefore describe the service, not a script.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from framelake.config import Settings, get_settings
from framelake.db.models import (
    Asset,
    DatasetVersion,
    Frame,
    Label,
    QualityReport,
    VersionItem,
)
from framelake.dedup.cluster import run_dedup
from framelake.drift.monitor import (
    DriftVerdict,
    compare_versions,
    persist_verdict,
)
from framelake.export.exporter import export_version
from framelake.ingest.scanner import ingest_directory
from framelake.quality.gate import run_quality_gate
from framelake.quality.labels import find_conflicting_groups, label_distribution
from framelake.split.group_split import (
    SplitItem,
    assert_no_leakage,
    group_split,
    leakage_report,
    naive_random_split,
)
from framelake.version.freeze import ensure_dataset, freeze_version


@dataclass(slots=True)
class Stage:
    name: str
    seconds: float = 0.0
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "seconds": round(self.seconds, 4), "stats": self.payload}


class StageTimer:
    """Context manager that records wall-clock time per stage."""

    def __init__(self, name: str) -> None:
        self.stage = Stage(name=name)
        self._start = 0.0

    def __enter__(self) -> Stage:
        self._start = time.perf_counter()
        return self.stage

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stage.seconds = time.perf_counter() - self._start
        return False


def split_items_for_frames(
    session: Session, frame_ids: Sequence[int] | None = None
) -> list[SplitItem]:
    """Build split units from gated frames (quality pass only)."""
    stmt = (
        select(
            Frame.id,
            Frame.group_id,
            Frame.phash,
            QualityReport.bucket,
            Label.label,
        )
        .join(QualityReport, QualityReport.frame_id == Frame.id)
        .outerjoin(Label, (Label.frame_id == Frame.id) & (Label.task == "scene"))
        .where(QualityReport.gate == "pass")
        .order_by(Frame.id)
    )
    if frame_ids is not None:
        ids = list(frame_ids)
        if not ids:
            return []
        stmt = stmt.where(Frame.id.in_(ids))
    items: list[SplitItem] = []
    for row in session.execute(stmt).all():
        frame_id = int(row[0])
        items.append(
            SplitItem(
                frame_id=frame_id,
                group_id=str(row[1] or f"single:{frame_id}"),
                label=str(row[4] or "unknown"),
                bucket=str(row[3] or "B"),
                phash=row[2],
            )
        )
    return items


def phash_map(session: Session, frame_ids: Sequence[int] | None = None) -> dict[int, str]:
    stmt = select(Frame.id, Frame.phash).where(Frame.phash.is_not(None))
    if frame_ids is not None:
        ids = list(frame_ids)
        if not ids:
            return {}
        stmt = stmt.where(Frame.id.in_(ids))
    return {int(fid): str(digest) for fid, digest in session.execute(stmt).all()}


def frame_ids_since(session: Session, after_frame_id: int = 0) -> list[int]:
    return [
        int(fid)
        for (fid,) in session.execute(
            select(Frame.id).where(Frame.id > int(after_frame_id)).order_by(Frame.id)
        ).all()
    ]


def max_frame_id(session: Session) -> int:
    value = session.execute(select(func.max(Frame.id))).scalar()
    return int(value or 0)


def attach_labels(
    session: Session,
    label_map: dict[str, str],
    source: str = "synth",
    task: str = "scene",
    confidence: float = 1.0,
) -> int:
    """Upsert annotations for already-ingested assets.

    ``label_map`` keys are absolute media paths (what ingest stored in
    ``asset.uri``).  This is where an annotation pipeline would plug in; the demo
    feeds it the synthetic generator's ground truth so the label mix — and
    therefore label drift and stratified splitting — is real data, not a stub.
    """
    from framelake.quality.labels import normalize_label

    written = 0
    for raw_path, raw_label in label_map.items():
        canonical = normalize_label(raw_label) or "unknown"
        row = session.execute(
            select(Asset.id, Frame.id)
            .join(Frame, Frame.asset_id == Asset.id)
            .where(Asset.uri == str(Path(raw_path).resolve()))
        ).first()
        if row is None:
            continue
        frame_id = int(row[1])
        existing = session.execute(
            select(Label).where(Label.frame_id == frame_id, Label.task == task)
        ).scalar_one_or_none()
        label_row = existing or Label(frame_id=frame_id, task=task)
        if existing is None:
            label_row.label = canonical
            label_row.source = source
            label_row.confidence = confidence
            session.add(label_row)
        written += 1
    session.flush()
    return written


def labels_from_synth_manifest(path: str | Path) -> dict[str, str]:
    """Read ``synth_manifest.json`` and return ``{absolute_path: label}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for row in data.get("records", []):
        out[str(Path(row["path"]).resolve())] = str(row["label"])
    return out


@dataclass(slots=True)
class PipelineReport:
    stages: list[Stage] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def add(self, stage: Stage) -> None:
        self.stages.append(stage)

    def total_seconds(self) -> float:
        return sum(stage.seconds for stage in self.stages)

    def as_dict(self) -> dict[str, Any]:
        return {
            "stages": [s.as_dict() for s in self.stages],
            "total_seconds": round(self.total_seconds(), 4),
            **self.extra,
        }


def materialize_version(
    session: Session,
    dataset_id: int,
    frame_ids: Sequence[int] | None = None,
    ratios: dict[str, float] | None = None,
    seed: int | None = None,
    strategy: str = "group",
    semver: str | None = None,
    run_id: str | None = None,
    created_by: str = "pipeline",
) -> dict[str, Any]:
    """Split gated frames and freeze them into a new version."""
    cfg = get_settings()
    ratio_map = ratios or cfg.split_ratios
    split_seed = cfg.split_seed if seed is None else int(seed)

    items = split_items_for_frames(session, frame_ids)
    if not items:
        raise ValueError("no gated frames available to split")

    if strategy == "naive":
        outcome = naive_random_split(items, ratios=ratio_map, seed=split_seed)
    else:
        outcome = group_split(items, ratios=ratio_map, seed=split_seed, strategy=strategy)

    hashes = phash_map(session, [item.frame_id for item in items])
    report = leakage_report(outcome, hashes, threshold=cfg.phash_hamming_threshold)
    if strategy != "naive":
        assert_no_leakage(outcome, hashes, threshold=cfg.phash_hamming_threshold)

    rows = [
        {
            "frame_id": item.frame_id,
            "split": outcome.split_of()[item.frame_id],
            "group_id": item.group_id,
            "label": item.label,
            "bucket": item.bucket,
        }
        for item in items
    ]
    frozen = freeze_version(
        session,
        dataset_id=dataset_id,
        items=rows,
        semver=semver,
        ratios=ratio_map,
        seed=split_seed,
        strategy=strategy,
        phash_threshold=cfg.phash_hamming_threshold,
        group_key="group_id",
        created_by=created_by,
        run_id=run_id,
    )
    return {
        "freeze": frozen.as_dict(),
        "split": outcome.as_dict(),
        "leakage": {
            "n_shared_groups": report["n_shared_groups"],
            "n_neighbor_leaks": report["n_neighbor_leaks"],
            "leak_rate": round(report["leak_rate"], 4),
            "held_out_items": report["held_out_items"],
            "leaked_held_out_items": report["leaked_held_out_items"],
            "threshold": report["threshold"],
        },
    }


def dataset_summary(session: Session, dataset_id: int) -> dict[str, Any]:
    versions = [
        {
            "version_id": int(v.id),
            "semver": v.semver,
            "manifest_hash": v.manifest_hash,
            "item_count": int(v.item_count),
            "frozen": v.frozen_at is not None,
            "created_at": v.created_at.isoformat(timespec="seconds") if v.created_at else None,
        }
        for v in session.execute(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == dataset_id)
            .order_by(DatasetVersion.id)
        ).scalars()
    ]
    per_split: dict[str, int] = {}
    if versions:
        last = versions[-1]["version_id"]
        for split, count in session.execute(
            select(VersionItem.split, func.count(VersionItem.id))
            .where(VersionItem.version_id == last)
            .group_by(VersionItem.split)
        ).all():
            per_split[str(split)] = int(count)
    return {"dataset_id": dataset_id, "versions": versions, "latest_per_split": per_split}


def quality_summary(session: Session) -> dict[str, Any]:
    rows = session.execute(
        select(QualityReport.gate, QualityReport.bucket, func.count(QualityReport.id)).group_by(
            QualityReport.gate, QualityReport.bucket
        )
    ).all()
    buckets = {f"{gate}:{bucket}": int(count) for gate, bucket, count in rows}
    by_gate: dict[str, int] = {}
    for gate, bucket, count in rows:
        by_gate[str(gate)] = by_gate.get(str(gate), 0) + int(count)

    reasons: dict[str, int] = {}
    for (payload,) in session.execute(select(QualityReport.reasons)).all():
        for reason in payload or []:
            key = str(reason).split(":", 1)[0]
            reasons[key] = reasons.get(key, 0) + 1
    scores = [
        float(v)
        for (v,) in session.execute(select(QualityReport.score)).all()
    ]
    return {
        "frames_scored": len(scores),
        "by_gate": dict(sorted(by_gate.items())),
        "buckets": dict(sorted(buckets.items())),
        "reason_counts": dict(sorted(reasons.items())),
        "score_mean": round(sum(scores) / len(scores), 4) if scores else 0.0,
        "score_min": round(min(scores), 4) if scores else 0.0,
        "score_max": round(max(scores), 4) if scores else 0.0,
    }


def drift_between_versions(
    session: Session,
    baseline_version_id: int,
    current_version_id: int,
    persist: bool = True,
) -> DriftVerdict:
    verdict = compare_versions(session, baseline_version_id, current_version_id)
    if persist:
        persist_verdict(session, current_version_id, verdict)
    return verdict


def run_demo(
    n: int = 500,
    seed: int = 7,
    out_dir: str | Path | None = None,
    settings: Settings | None = None,
    session: Session | None = None,
    drift_gain: float = 1.35,
    ratios: dict[str, float] | None = None,
    export: bool = True,
) -> dict[str, Any]:
    """End-to-end demo: synth → ingest → quality → dedup → split → freeze → drift.

    Returns a JSON-serialisable report.  Both the drift windows and the leakage
    comparison are produced here, so ``docs/benchmark.md`` can quote them verbatim.
    """
    cfg = settings or get_settings()
    root = Path(out_dir) if out_dir else cfg.workspace_dir / "demo"
    root.mkdir(parents=True, exist_ok=True)

    report = PipelineReport()
    if session is not None:
        _execute(session, report, root, n, seed, cfg, drift_gain, ratios, export)
        return report.as_dict()

    from framelake.db.session import session_scope

    with session_scope() as scoped:
        _execute(scoped, report, root, n, seed, cfg, drift_gain, ratios, export)
    return report.as_dict()


def _execute(
    session: Session,
    report: PipelineReport,
    root: Path,
    n: int,
    seed: int,
    cfg: Settings,
    drift_gain: float,
    ratios: dict[str, float] | None,
    do_export: bool,
) -> None:
    from framelake.synth import generate

    # ---- 1. synth baseline batch -----------------------------------------
    with StageTimer("synth_baseline") as stage:
        baseline = generate(n=n, out_dir=root / "baseline", seed=seed)
        stage.payload = {
            "images": baseline.n,
            "clusters_injected": len(baseline.clusters),
            "defects_injected": dict(sorted(baseline.defect_counts.items())),
        }
    report.add(stage)

    prev_max = max_frame_id(session)

    # ---- 2. ingest --------------------------------------------------------
    with StageTimer("ingest") as stage:
        manifest_path = Path(baseline.out_dir) / "synth_manifest.json"
        ingest = ingest_directory(session, baseline.out_dir)
        labels_written = attach_labels(session, labels_from_synth_manifest(manifest_path))
        stage.payload = ingest.as_dict()
        stage.payload["labels"] = labels_written
        stage.payload["manifest"] = str(manifest_path)
    report.add(stage)

    # ---- 3. quality gate --------------------------------------------------
    with StageTimer("quality") as stage:
        gate = run_quality_gate(session)
        stage.payload = gate.as_dict()
    report.add(stage)

    # ---- 4. dedup (fused) + hash-only control in the same pass ------------
    batch_ids = frame_ids_since(session, prev_max)
    hash_only_variant: dict[str, Any] | None = None
    with StageTimer("dedup") as stage:
        clusters = run_dedup(session)
        hash_only_variant = _hash_only_variant(session, batch_ids, clusters.threshold)
        stage.payload = {
            "frames": clusters.n_items,
            "groups": clusters.n_groups,
            "duplicates": clusters.duplicate_count,
            "threshold": clusters.threshold,
            "cosine_threshold": get_settings().descriptor_cosine_threshold,
            "hash_only_groups": hash_only_variant["groups"] if hash_only_variant else None,
            "hash_only_duplicates": hash_only_variant["duplicates"] if hash_only_variant else None,
            "largest_groups": clusters.sizes()[:10],
        }
    report.add(stage)

    # ---- 4b. label audit (structural conflicts inside dedup groups) --------
    with StageTimer("label_audit") as stage:
        ids = frame_ids_since(session, prev_max)
        group_of = {
            int(fid): str(gid)
            for fid, gid in session.execute(
                select(Frame.id, Frame.group_id).where(Frame.id.in_(ids or [0]))
            ).all()
            if gid
        }
        label_of = {
            int(fid): str(label)
            for fid, label in session.execute(
                select(Label.frame_id, Label.label).where(Label.frame_id.in_(ids or [0]))
            ).all()
        }
        conflicts = find_conflicting_groups(group_of, label_of)
        stage.payload = {
            "frames_with_labels": len(label_of),
            "distribution": label_distribution(label_of.values()),
            "group_conflicts": len(conflicts),
            "conflict_examples": conflicts[:5],
        }
    report.add(stage)

    # ---- 5. split (naive control + grouped) -------------------------------
    with StageTimer("split") as stage:
        items = split_items_for_frames(session, batch_ids)
        hashes = phash_map(session, batch_ids)
        naive = naive_random_split(items, ratios=ratios or cfg.split_ratios, seed=cfg.split_seed)
        grouped = group_split(items, ratios=ratios or cfg.split_ratios, seed=cfg.split_seed)
        naive_report = leakage_report(naive, hashes, cfg.phash_hamming_threshold)
        group_report = leakage_report(grouped, hashes, cfg.phash_hamming_threshold)
        assert_no_leakage(grouped, hashes, threshold=cfg.phash_hamming_threshold)
        stage.payload = {
            "items": len(items),
            "naive": {
                "sizes": naive.sizes,
                "shared_groups": naive_report["n_shared_groups"],
                "neighbor_leaks": naive_report["n_neighbor_leaks"],
                "held_out_items": naive_report["held_out_items"],
                "leaked_held_out_items": naive_report["leaked_held_out_items"],
                "leak_rate": round(naive_report["leak_rate"], 4),
            },
            "grouped": {
                "sizes": grouped.sizes,
                "shared_groups": group_report["n_shared_groups"],
                "neighbor_leaks": group_report["n_neighbor_leaks"],
                "held_out_items": group_report["held_out_items"],
                "leaked_held_out_items": group_report["leaked_held_out_items"],
                "leak_rate": round(group_report["leak_rate"], 4),
                "groups": len(grouped.groups.get("train", []))
                + len(grouped.groups.get("val", []))
                + len(grouped.groups.get("test", [])),
            },
        }
    report.add(stage)

    # ---- 6. group-recall against synth ground truth -----------------------
    fused_recall = _cluster_recall(session, baseline, batch_ids)
    hash_only_recall = (
        _cluster_recall(session, baseline, batch_ids, group_of=hash_only_variant["group_of"])
        if hash_only_variant
        else None
    )
    report.extra["dedup_recall"] = {
        "fused": fused_recall,
        "hash_only": hash_only_recall,
    }
    report.extra["defect_detection"] = _defect_detection(session, baseline, batch_ids)

    # ---- 7. freeze baseline version --------------------------------------
    dataset = ensure_dataset(session, "demo-camera-scenes", task_type="scene")
    with StageTimer("freeze_baseline") as stage:
        frozen = materialize_version(
            session,
            dataset.id,
            frame_ids=batch_ids,
            ratios=ratios,
            seed=cfg.split_seed,
            strategy="group",
            semver="0.1.0",
            created_by="demo",
        )
        stage.payload = {
            "version_id": frozen["freeze"]["version_id"],
            "manifest_hash": frozen["freeze"]["manifest_hash"],
            "item_count": frozen["freeze"]["item_count"],
            "per_split": frozen["freeze"]["per_split"],
            "leak_rate": frozen["leakage"]["leak_rate"],
        }
    report.add(stage)
    base_version = frozen["freeze"]["version_id"]

    # ---- 8. second batch: same distribution → expect no alert ------------
    prev_max2 = max_frame_id(session)
    with StageTimer("synth_nodrift") as stage:
        curated = generate(n=max(40, n // 3), out_dir=root / "nodrift", seed=seed + 101)
        ingest_directory(session, curated.out_dir)
        attach_labels(
            session, labels_from_synth_manifest(Path(curated.out_dir) / "synth_manifest.json")
        )
        run_quality_gate(session)
        run_dedup(session)
        ids_nodrift = frame_ids_since(session, prev_max2)
        v2 = materialize_version(
            session,
            dataset.id,
            frame_ids=ids_nodrift,
            ratios=ratios,
            seed=cfg.split_seed,
            strategy="group",
            semver="0.1.1",
            created_by="demo",
        )
        stage.payload = {"images": curated.n, "version_id": v2["freeze"]["version_id"]}
    report.add(stage)

    # ---- 9. third batch: injected drift → expect alert -------------------
    prev_max3 = max_frame_id(session)
    with StageTimer("synth_drift") as stage:
        drifted = generate(
            n=max(40, n // 3),
            out_dir=root / "drift",
            seed=seed + 202,
            exposure_gain=drift_gain,
            # class-mix shift as well: pano-heavy batch, night nearly absent
            label_weights=[0.55, 0.10, 0.10, 0.02, 0.10, 0.08, 0.05],
        )
        ingest_directory(session, drifted.out_dir)
        attach_labels(
            session, labels_from_synth_manifest(Path(drifted.out_dir) / "synth_manifest.json")
        )
        run_quality_gate(session)
        run_dedup(session)
        ids_drift = frame_ids_since(session, prev_max3)
        v3 = materialize_version(
            session,
            dataset.id,
            frame_ids=ids_drift,
            ratios=ratios,
            seed=cfg.split_seed,
            strategy="group",
            semver="0.1.2",
            created_by="demo",
        )
        stage.payload = {"images": drifted.n, "version_id": v3["freeze"]["version_id"]}
    report.add(stage)

    # ---- 10. drift verdicts ---------------------------------------------
    with StageTimer("drift") as stage:
        verdict_clean = drift_between_versions(session, base_version, v2["freeze"]["version_id"])
        verdict_drift = drift_between_versions(session, base_version, v3["freeze"]["version_id"])
        stage.payload = {
            "no_drift": verdict_clean.as_dict(),
            "injected_drift": verdict_drift.as_dict(),
        }
    report.add(stage)

    # ---- 11. export + verify --------------------------------------------
    if do_export:
        with StageTimer("export") as stage:
            out = root / "export"
            if out.exists():
                import shutil

                shutil.rmtree(out)
            result = export_version(session, base_version, out, copy_media=False)
            stage.payload = result.as_dict()
        report.add(stage)

    # ---- 12. throughput --------------------------------------------------
    total_items = int(
        session.execute(select(func.count(VersionItem.id))).scalar() or 0
    )
    ingest_stage = next((s for s in report.stages if s.name == "ingest"), None)
    total_ingested = int(ingest_stage.payload.get("inserted", 0)) if ingest_stage else 0
    proc_seconds = sum(
        s.seconds for s in report.stages if s.name in {"ingest", "quality", "dedup", "split"}
    )
    report.extra["throughput"] = {
        "assets_ingested_first_batch": total_ingested,
        "stage_seconds": round(proc_seconds, 4),
        "assets_per_second": round(total_ingested / proc_seconds, 2) if proc_seconds else 0.0,
        "version_items_total": total_items,
    }
    report.extra["dataset"] = dataset_summary(session, dataset.id)
    report.extra["quality_summary"] = quality_summary(session)
    report.extra["db"] = {
        "assets": int(session.execute(select(func.count(Asset.id))).scalar() or 0),
        "frames": int(session.execute(select(func.count(Frame.id))).scalar() or 0),
        "versions": int(session.execute(select(func.count(DatasetVersion.id))).scalar() or 0),
    }


def _frame_of_path(session: Session, frame_ids: Sequence[int]) -> dict[str, int]:
    rows = session.execute(
        select(Asset.uri, Frame.id)
        .join(Frame, Frame.asset_id == Asset.id)
        .where(Frame.id.in_(list(frame_ids) or [0]))
    ).all()
    return {str(uri): int(fid) for uri, fid in rows}


def _defect_detection(
    session: Session, synth_report: Any, frame_ids: Sequence[int]
) -> dict[str, Any]:
    """Cross-tabulate injected defects against the gate verdict.

    Ground truth comes from the generator manifest, so this is a real
    detection-rate measurement, not a self-assessment: for each injected defect
    kind it reports how many frames were rejected and which reasons fired.
    """
    path_to_frame = _frame_of_path(session, frame_ids)
    truth: dict[int, str | None] = {}
    for record in synth_report.records:
        frame_id = path_to_frame.get(str(Path(record.path).resolve()))
        if frame_id is not None:
            truth[frame_id] = record.defect

    gate: dict[int, tuple[str, list[str]]] = {}
    for frame_id, verdict, reasons in session.execute(
        select(QualityReport.frame_id, QualityReport.gate, QualityReport.reasons).where(
            QualityReport.frame_id.in_(list(truth.keys()) or [0])
        )
    ).all():
        gate[int(frame_id)] = (str(verdict), list(reasons or []))

    table: dict[str, dict[str, Any]] = {}
    for frame_id, defect in truth.items():
        key = defect or "clean"
        row = table.setdefault(key, {"frames": 0, "rejected": 0, "reasons": Counter()})
        row["frames"] += 1
        verdict = gate.get(frame_id)
        if verdict and verdict[0] == "reject":
            row["rejected"] += 1
            for reason in verdict[1]:
                row["reasons"][str(reason).split(":", 1)[0]] += 1

    out: dict[str, Any] = {}
    for key, row in sorted(table.items()):
        rejected = int(row["rejected"])
        frames = int(row["frames"])
        out[key] = {
            "frames": frames,
            "rejected": rejected,
            "caught_rate": round(rejected / frames, 4) if frames else 0.0,
            "reasons": dict(row["reasons"].most_common(5)),
        }
    return out


def _cluster_recall(
    session: Session,
    synth_report: Any,
    frame_ids: Sequence[int],
    group_of: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Measure how well dedup recovered the injected near-duplicate clusters.

    Ground truth: the synth manifest's ``cluster_id`` per generated path.
    Predicted: ``frame.group_id`` per ingested asset (or a supplied in-memory
    assignment). A truth cluster counts as recovered when all of its members share
    one predicted group.
    """
    truth: dict[str, set[int]] = {}
    path_to_frame = _frame_of_path(session, frame_ids)
    for record in synth_report.records:
        if not record.cluster_id:
            continue
        frame_id = path_to_frame.get(str(Path(record.path).resolve()))
        if frame_id is None:
            continue
        truth.setdefault(record.cluster_id, set()).add(frame_id)

    if group_of is None:
        group_of = {
            int(fid): str(gid)
            for fid, gid in session.execute(
                select(Frame.id, Frame.group_id).where(Frame.id.in_(list(frame_ids) or [0]))
            ).all()
        }
    recovered = 0
    predicted_groups: set[str] = set()
    for members in truth.values():
        groups = {group_of.get(fid) for fid in members}
        if len(groups) == 1 and None not in groups:
            recovered += 1
            predicted_groups.update(groups)

    n_pairs = sum(len(m) * (len(m) - 1) // 2 for m in truth.values())
    pair_hits = 0
    for members in truth.values():
        ordered = sorted(members)
        for i, left in enumerate(ordered):
            for right in ordered[i + 1 :]:
                if group_of.get(left) is not None and group_of.get(left) == group_of.get(right):
                    pair_hits += 1

    members_per_group = Counter(gid for gid in group_of.values() if gid is not None)
    predicted_multi = {gid for gid, count in members_per_group.items() if count > 1}
    return {
        "truth_clusters": len(truth),
        "recovered_clusters": recovered,
        "cluster_recall": round(recovered / len(truth), 4) if truth else 0.0,
        "truth_pairs": n_pairs,
        "pairs_same_group": pair_hits,
        "pair_recall": round(pair_hits / n_pairs, 4) if n_pairs else 0.0,
        "extra_multi_member_groups": len(predicted_multi - predicted_groups),
    }


def _hash_only_variant(
    session: Session, frame_ids: Sequence[int], threshold: int
) -> dict[str, Any] | None:
    """Cluster the same frames with the pHash alone — the A/B control for §10.

    Runs entirely in memory and does not touch the catalog, so the fused groups
    written by ``run_dedup`` stay authoritative.
    """
    ids = list(frame_ids)
    if not ids:
        return None
    rows = session.execute(
        select(Frame.id, Frame.phash).where(Frame.id.in_(ids)).order_by(Frame.id)
    ).all()
    hashes = [str(phash) for _fid, phash in rows if phash]
    if len(hashes) < 2:
        return None
    ids_with_hash = [int(fid) for fid, phash in rows if phash]
    from framelake.dedup.cluster import cluster_items

    result = cluster_items(hashes, threshold=threshold, descriptors=None)
    group_of = {
        ids_with_hash[index]: gid for index, gid in result.group_of.items()
    }
    return {
        "groups": result.n_groups,
        "duplicates": result.duplicate_count,
        "group_of": group_of,
    }
