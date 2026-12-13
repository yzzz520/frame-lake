"""End-to-end CLI: ``demo`` produces the whole benchmark in one command."""

from __future__ import annotations

import json
from pathlib import Path

from framelake.cli import build_parser, main


def _run_json(capsys, argv: list[str]) -> dict:
    code = main(argv)
    captured = capsys.readouterr()
    assert code == 0
    return json.loads(captured.out)


def test_parser_exposes_expected_commands() -> None:
    parser = build_parser()
    for command in ("demo", "report", "scan", "freeze", "export", "serve"):
        assert command in parser._subparsers._group_actions[0].choices  # type: ignore[attr-defined]


def test_demo_end_to_end(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "demo"
    report = _run_json(
        capsys,
        [
            "demo",
            "--n",
            "24",
            "--seed",
            "7",
            "--out",
            str(out_dir),
            "--database-url",
            f"sqlite:///{tmp_path / 'demo.db'}",
            "--json",
        ],
    )

    stage_names = [stage["name"] for stage in report["stages"]]
    for expected in (
        "synth_baseline",
        "ingest",
        "quality",
        "dedup",
        "label_audit",
        "split",
        "freeze_baseline",
        "drift",
        "export",
    ):
        assert expected in stage_names

    # the split stage must show the leak contrast the project claims
    split = next(stage for stage in report["stages"] if stage["name"] == "split")
    naive = split["stats"]["naive"]
    grouped = split["stats"]["grouped"]
    assert naive["leak_rate"] >= grouped["leak_rate"]
    assert grouped["leak_rate"] == 0.0
    assert grouped["shared_groups"] == 0

    # drift: the injected batch must not look healthier than the control batch
    drift = next(stage for stage in report["stages"] if stage["name"] == "drift")
    order = {"ok": 0, "warn": 1, "alert": 2}
    assert order[drift["stats"]["injected_drift"]["overall"]] >= order[
        drift["stats"]["no_drift"]["overall"]
    ]

    assert report["throughput"]["assets_per_second"] > 0
    recall = report["dedup_recall"]
    assert recall["fused"]["truth_clusters"] > 0
    assert recall["fused"]["cluster_recall"] >= recall["hash_only"]["cluster_recall"]
    assert report["db"]["assets"] > 0
    assert (out_dir / "baseline" / "synth_manifest.json").exists()

    base_version = report["dataset"]["versions"][0]["version_id"]
    detail = _run_json(
        capsys,
        ["report", "--version", str(base_version), "--database-url", f"sqlite:///{tmp_path / 'demo.db'}", "--json"],
    )
    assert detail["manifest_verified"] is True
    assert detail["leakage"]["leak_rate"] == 0.0
    assert detail["item_count"] > 0
    assert detail["quality_summary"]["frames_scored"] > 0


def test_report_missing_version(tmp_path: Path, capsys) -> None:
    code = main(
        ["report", "--version", "999", "--database-url", f"sqlite:///{tmp_path / 'empty.db'}"]
    )
    assert code == 2


def test_scan_dry_run(tmp_path: Path, capsys, make_image) -> None:
    root = tmp_path / "batch"
    make_image(root, "one.png", color=(30, 60, 90), noise=25.0)
    payload = _run_json(
        capsys,
        [
            "scan",
            str(root),
            "--dry-run",
            "--database-url",
            f"sqlite:///{tmp_path / 'scan.db'}",
            "--json",
        ],
    )
    assert payload["files"] == 1
    assert payload["dry_run"] is True
