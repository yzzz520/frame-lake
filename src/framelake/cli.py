"""Command line interface.

Two commands matter for a reviewer:

``demo``
    one shot: synth → ingest → quality → dedup → split → freeze → drift → export,
    printing a structured report that can be pasted into ``docs/benchmark.md``.

``report``
    read a frozen version back out of the database and print its manifest digest,
    per-split counts, leakage check and drift verdicts.

The rest (``scan``, ``ingest``, ``freeze``, ``export``, ``serve``) are the pieces a
platform engineer would call from cron.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from framelake import __version__
from framelake.config import get_settings
from framelake.db.models import DatasetVersion
from framelake.db.session import create_all, get_engine, session_scope


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def _fmt_table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    out = [line, "  ".join("-" * widths[i] for i in range(len(headers)))]
    for row in rows:
        out.append("  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(out)


def _prepare_db(url: str | None) -> None:
    if url:
        import os

        os.environ["FRAMELAKE_DATABASE_URL"] = url
        from framelake.config import reset_settings_cache

        reset_settings_cache()
    engine = get_engine()
    create_all(engine)


def cmd_demo(args: argparse.Namespace) -> int:
    from framelake.pipeline import run_demo

    _prepare_db(args.database_url)
    settings = get_settings()
    out_dir = Path(args.out) if args.out else settings.workspace_dir / "demo"
    report = run_demo(
        n=args.n,
        seed=args.seed,
        out_dir=out_dir,
        settings=settings,
        drift_gain=args.drift_gain,
        export=not args.no_export,
    )

    if args.report_out:
        target = Path(args.report_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        print(f"report written to {target}")

    if args.json:
        _print_json(report)
        return 0

    print(f"frame-lake demo - {args.n} synthetic assets, seed {args.seed}")
    print(f"workspace: {out_dir}")
    print()
    rows = [
        (s["name"], f"{s['seconds']:.3f}s", json.dumps(s["stats"], ensure_ascii=False)[:120])
        for s in report["stages"]
    ]
    print(_fmt_table(rows, ["stage", "seconds", "stats"]))
    print()
    print("throughput:", json.dumps(report["throughput"]))
    recall = report["dedup_recall"]
    print("dedup recall (fused):   ", json.dumps(recall["fused"]))
    if recall.get("hash_only"):
        print("dedup recall (hash-only):", json.dumps(recall["hash_only"]))
    print("defect detection:", json.dumps(report["defect_detection"]))
    print("quality:", json.dumps(report["quality_summary"]))
    split_stage = next(s for s in report["stages"] if s["name"] == "split")
    print("split:", json.dumps(split_stage["stats"]))
    drift_stage = next(s for s in report["stages"] if s["name"] == "drift")
    print(
        "drift verdicts:",
        json.dumps(
            {
                "no_drift": drift_stage["stats"]["no_drift"]["overall"],
                "injected_drift": drift_stage["stats"]["injected_drift"]["overall"],
            }
        ),
    )
    for name in ("no_drift", "injected_drift"):
        for feature in drift_stage["stats"][name]["features"]:
            print(
                f"  {name:14s} {feature['feature']:12s} {feature['verdict']:16s} "
                f"{feature['statistic']}={feature['value']:.4f} (thr {feature['threshold']})"
            )
    print()
    print("dataset:", json.dumps(report["dataset"], ensure_ascii=False))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from sqlalchemy import select

    from framelake.drift.monitor import persist_verdict
    from framelake.pipeline import quality_summary
    from framelake.split.group_split import SplitOutcome, leakage_report
    from framelake.version.freeze import version_items
    from framelake.version.manifest import verify_export

    _prepare_db(args.database_url)
    with session_scope() as session:
        version = session.get(DatasetVersion, args.version)
        if version is None:
            print(f"version {args.version} not found", file=sys.stderr)
            return 2
        items = version_items(session, version.id)
        per_split: dict[str, list[int]] = {}
        groups: dict[str, list[str]] = {}
        split_of: dict[int, str] = {}
        for item in items:
            per_split.setdefault(item["split"], []).append(item["frame_id"])
            split_of[item["frame_id"]] = item["split"]
        for split, ids in per_split.items():
            groups[split] = sorted({it["group_id"] for it in items if it["split"] == split})
        outcome = SplitOutcome(strategy="group", seed=0, splits=per_split, groups=groups)
        hashes = {it["frame_id"]: it["phash"] for it in items if it["phash"]}
        leak = leakage_report(outcome, hashes)
        manifest_dir = Path(version.manifest_uri or "")
        verification = (
            verify_export(manifest_dir, version.manifest_hash)
            if manifest_dir.exists()
            else None
        )

        payload = {
            "version_id": version.id,
            "dataset_id": version.dataset_id,
            "semver": version.semver,
            "frozen_at": version.frozen_at.isoformat() if version.frozen_at else None,
            "manifest_hash": version.manifest_hash,
            "manifest_path": version.manifest_uri,
            "item_count": version.item_count,
            "total_bytes": version.total_bytes,
            "per_split": {k: len(v) for k, v in sorted(per_split.items())},
            "leakage": {
                "shared_groups": leak["n_shared_groups"],
                "neighbor_leaks": leak["n_neighbor_leaks"],
                "leak_rate": round(leak["leak_rate"], 4),
            },
            "manifest_verified": bool(verification and verification.ok),
            "manifest_problems": verification.problems if verification else ["manifest missing"],
            "quality_summary": quality_summary(session),
        }

        baseline = session.execute(
            select(DatasetVersion.id)
            .where(
                DatasetVersion.dataset_id == version.dataset_id,
                DatasetVersion.id < version.id,
                DatasetVersion.frozen_at.is_not(None),
            )
            .order_by(DatasetVersion.id.desc())
        ).scalars().first()
        if baseline is not None:
            from framelake.drift.monitor import compare_versions

            verdict = compare_versions(session, int(baseline), version.id)
            persist_verdict(session, version.id, verdict)
            payload["drift"] = {
                "baseline_version_id": int(baseline),
                **verdict.as_dict(),
            }

    if args.json:
        _print_json(payload)
    else:
        for key in (
            "version_id",
            "semver",
            "frozen_at",
            "manifest_hash",
            "item_count",
            "total_bytes",
            "per_split",
            "leakage",
            "manifest_verified",
        ):
            print(f"{key:18s}: {payload[key]}")
        print(f"{'quality':18s}: {json.dumps(payload['quality_summary'])}")
        if "drift" in payload:
            print(
                f"{'drift overall':18s}: {payload['drift']['overall']} "
                f"(baseline v{payload['drift']['baseline_version_id']})"
            )
            for feature in payload["drift"]["features"]:
                print(
                    f"  - {feature['feature']:12s} {feature['verdict']:16s} "
                    f"{feature['statistic']}={feature['value']:.4f}"
                )
        else:
            print(f"{'drift overall':18s}: n/a (no baseline version)")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    from framelake.ingest.scanner import db_watermark, ingest_directory, scan_directory

    _prepare_db(args.database_url)
    with session_scope() as session:
        if args.dry_run:
            watermark = db_watermark(session)
            result = scan_directory(args.path, since_mtime_ns=watermark)
            payload = {
                "dry_run": True,
                "files": result.new_count,
                "skipped_by_watermark": result.skipped_by_watermark,
                "unsupported": result.unsupported,
                "duplicates_in_scan": result.duplicates_in_scan,
                "watermark_before": result.watermark_before,
                "watermark_after": result.watermark_after,
                "errors": result.errors[:10],
            }
        else:
            report = ingest_directory(session, args.path)
            payload = report.as_dict()
    if args.json:
        _print_json(payload)
    else:
        for key, value in payload.items():
            print(f"{key:22s}: {value}")
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    from framelake.pipeline import materialize_version
    from framelake.version.freeze import ensure_dataset

    _prepare_db(args.database_url)
    with session_scope() as session:
        dataset = ensure_dataset(session, args.dataset)
        result = materialize_version(
            session,
            dataset.id,
            semver=args.semver,
            strategy=args.strategy,
            seed=args.seed,
            created_by="cli",
        )
    payload = {
        "freeze": result["freeze"],
        "split": result["split"],
        "leakage": result["leakage"],
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"version {payload['freeze']['version_id']} frozen")
        print(f"manifest_hash: {payload['freeze']['manifest_hash']}")
        print(f"items: {payload['freeze']['item_count']} splits: {payload['freeze']['per_split']}")
        print(f"leakage: {payload['leakage']}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from framelake.export.exporter import export_version

    _prepare_db(args.database_url)
    with session_scope() as session:
        result = export_version(session, args.version, args.out, copy_media=args.copy_media)
    if args.json:
        _print_json(result.as_dict())
    else:
        for key, value in result.as_dict().items():
            print(f"{key:16s}: {value}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from framelake.api.app import create_app

    _prepare_db(args.database_url)
    app = create_app(get_engine())
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def cmd_spark(args: argparse.Namespace) -> int:
    """Prepare a frozen version, then run both Spark jobs in one session."""
    from framelake.spark_support import (
        ensure_version_and_index,
        jobs_dir,
        load_job,
        start_spark,
    )

    _prepare_db(args.database_url)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    with session_scope() as session:
        version_id, frame_count, index_path = ensure_version_and_index(
            session,
            n=args.n,
            seed=args.seed,
            workdir=out_root / "staging",
            force=args.fresh,
        )
    print(f"version: {version_id}  frames: {frame_count}  index: {index_path}")
    print(f"jobs: {jobs_dir()}")
    sys.stdout.flush()

    spark = start_spark(
        master=args.master,
        app_name="framelake-spark-job",
        shuffle_partitions=args.shuffle_partitions,
    )
    try:
        extract = load_job("extract_features")
        features_dir = out_root / "features"
        extract_summary = extract.run(
            spark, index_path, features_dir, partitions=args.partitions
        )
        print(
            f"extract_features: rows={extract_summary['output_rows']} "
            f"splits={extract_summary['per_split']} "
            f"seconds={extract_summary['seconds']} "
            f"throughput={extract_summary['rows_per_second']} rows/s"
        )
        print(f"  -> {features_dir}")

        warehouse = load_job("warehouse_stats")
        stats_dir = out_root / "warehouse_stats"
        stats_summary = warehouse.run(spark, features_dir, stats_dir)
        print(
            f"warehouse_stats: feature_rows={stats_summary['feature_rows']} "
            f"groups={stats_summary['group_rows']} seconds={stats_summary['seconds']}"
        )
        print(warehouse.format_table(stats_summary["rows"], limit=args.limit))
        print(f"  -> {stats_dir}")
    finally:
        spark.stop()

    if args.json:
        _print_json(
            {
                "version_id": version_id,
                "frame_index": str(index_path),
                "extract_features": extract_summary,
                "warehouse_stats": stats_summary,
            }
        )
    return 0


def cmd_frame_index(args: argparse.Namespace) -> int:
    """Write the frame index JSONL that the Spark jobs consume."""
    from framelake.spark_support import write_frame_index

    _prepare_db(args.database_url)
    with session_scope() as session:
        target = Path(args.out)
        count = write_frame_index(session, args.version, target)
    print(f"wrote {count} rows to {target}")
    return 0


def _training_experiment():
    """Import ``training/experiment.py`` from the checkout (not an installed package)."""
    import importlib

    import framelake

    repo_root = Path(framelake.__file__).resolve().parents[2]
    if (repo_root / "training" / "experiment.py").exists():
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        return importlib.import_module("training.experiment")
    raise FileNotFoundError(
        "training/experiment.py not found; run from the repository root "
        "(the training harness is not part of the installed wheel)"
    )


def cmd_train(args: argparse.Namespace) -> int:
    """Train the dirty/clean arms and print the comparison table."""
    experiment = _training_experiment()
    settings = get_settings()
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    if args.seed is not None:
        seeds = [args.seed]
    scenarios = ["dirty", "clean"] if args.scenario == "all" else [args.scenario]

    n = 120 if args.quick else args.n
    root = Path(args.out) if args.out else settings.workspace_dir / "training"
    print(f"building corpus under {root} (n={n}) ...")
    corpus = experiment.build_corpus(root, n=n, quick=args.quick)
    print(
        f"corpus: labelled={corpus.counts['labelled_frames']} "
        f"gated={corpus.counts['gated_frames']} test={len(corpus.test)} "
        f"polluted_test={len(corpus.polluted_test_ids)}"
    )

    if args.check_determinism:
        ok = experiment.check_determinism(
            corpus, arm=scenarios[0], seed=seeds[0], quick=args.quick
        )
        return 0 if ok else 1

    if args.epochs is not None:
        experiment.EPOCHS = args.epochs

    results = []
    for scenario in scenarios:
        for seed in seeds:
            print(f"training {scenario} seed={seed} ...", flush=True)
            result = experiment.run_arm(corpus, scenario, seed, quick=args.quick, log=args.log)
            results.append(result)
            if result.test:
                print(
                    f"  test_acc={result.test.accuracy:.4f} "
                    f"macroF1={result.test.macro_f1:.4f} "
                    f"val_acc={result.val.accuracy:.4f} ({result.seconds:.1f}s)",
                    flush=True,
                )

    summary = experiment.summarize(
        results, corpus.polluted_test_ids, corpus.unpolluted_test_ids
    )
    payload = {
        "corpus": corpus.counts,
        "split": corpus.split_report,
        "polluted_test_items": len(corpus.polluted_test_ids),
        "unpolluted_test_items": len(corpus.unpolluted_test_ids),
        "summary": summary,
        "results": [result.as_dict() for result in results],
    }
    target = root / "results.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    if args.json:
        _print_json(summary)
    else:
        print()
        print(experiment.format_report(summary, corpus, seeds))
    print(f"\nresults written to {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="framelake", description="Multimodal training-data governance platform"
    )
    parser.add_argument("--version", action="version", version=f"frame-lake {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the full pipeline on synthetic data")
    demo.add_argument("--n", type=int, default=500, help="number of synthetic assets")
    demo.add_argument("--seed", type=int, default=7)
    demo.add_argument("--out", type=str, default=None, help="workspace directory")
    demo.add_argument("--database-url", type=str, default=None)
    demo.add_argument("--drift-gain", type=float, default=1.35)
    demo.add_argument("--no-export", action="store_true")
    demo.add_argument("--json", action="store_true")
    demo.add_argument(
        "--report-out",
        type=str,
        default=None,
        help="write the JSON report to this path (UTF-8), for docs/benchmark.md",
    )
    demo.set_defaults(func=cmd_demo)

    report = sub.add_parser("report", help="report on a frozen version")
    report.add_argument("--version", type=int, required=True)
    report.add_argument("--database-url", type=str, default=None)
    report.add_argument("--json", action="store_true")
    report.set_defaults(func=cmd_report)

    scan = sub.add_parser("scan", help="scan/ingest a directory incrementally")
    scan.add_argument("path", type=str)
    scan.add_argument("--dry-run", action="store_true")
    scan.add_argument("--database-url", type=str, default=None)
    scan.add_argument("--json", action="store_true")
    scan.set_defaults(func=cmd_scan)

    freeze = sub.add_parser("freeze", help="split + freeze the current catalog")
    freeze.add_argument("--dataset", type=str, default="camera-scenes")
    freeze.add_argument("--semver", type=str, default=None)
    freeze.add_argument("--strategy", choices=["group", "naive"], default="group")
    freeze.add_argument("--seed", type=int, default=None)
    freeze.add_argument("--database-url", type=str, default=None)
    freeze.add_argument("--json", action="store_true")
    freeze.set_defaults(func=cmd_freeze)

    export = sub.add_parser("export", help="export a frozen version")
    export.add_argument("--version", type=int, required=True)
    export.add_argument("--out", type=str, required=True)
    export.add_argument("--copy-media", action="store_true")
    export.add_argument("--database-url", type=str, default=None)
    export.add_argument("--json", action="store_true")
    export.set_defaults(func=cmd_export)

    serve = sub.add_parser("serve", help="run the FastAPI service")
    serve.add_argument("--host", type=str, default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--log-level", type=str, default="info")
    serve.add_argument("--database-url", type=str, default=None)
    serve.set_defaults(func=cmd_serve)

    spark = sub.add_parser(
        "spark", help="extract features + warehouse stats with PySpark (local mode by default)"
    )
    spark.add_argument("--n", type=int, default=200, help="assets to generate if no version exists")
    spark.add_argument("--seed", type=int, default=7)
    spark.add_argument("--master", type=str, default="local[2]", help="Spark master URL")
    spark.add_argument("--partitions", type=int, default=4, help="input slices for feature extraction")
    spark.add_argument("--shuffle-partitions", type=int, default=4)
    spark.add_argument("--output-root", type=str, default="data/parquet")
    spark.add_argument("--limit", type=int, default=40, help="rows of the stats table to print")
    spark.add_argument("--fresh", action="store_true", help="rebuild the dataset even if a version exists")
    spark.add_argument("--database-url", type=str, default=None)
    spark.add_argument("--json", action="store_true")
    spark.set_defaults(func=cmd_spark)

    frame_index = sub.add_parser(
        "frame-index", help="export the frame index JSONL consumed by jobs/*.py"
    )
    frame_index.add_argument("--version", type=int, required=True)
    frame_index.add_argument("--out", type=str, required=True)
    frame_index.add_argument("--database-url", type=str, default=None)
    frame_index.set_defaults(func=cmd_frame_index)

    train = sub.add_parser(
        "train", help="dirty-vs-clean training experiment (needs the [train] extra)"
    )
    train.add_argument("--scenario", choices=["dirty", "clean", "all"], default="all")
    train.add_argument("--seed", type=int, default=None, help="single seed")
    train.add_argument("--seeds", type=str, default="0,1,2", help="comma separated seeds")
    train.add_argument("--n", type=int, default=2000, help="generated images")
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--out", type=str, default=None)
    train.add_argument("--quick", action="store_true", help="smoke-sized run")
    train.add_argument("--log", action="store_true", help="per-epoch progress")
    train.add_argument("--check-determinism", action="store_true")
    train.add_argument("--json", action="store_true")
    train.set_defaults(func=cmd_train)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
