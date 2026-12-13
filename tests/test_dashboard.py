"""Dashboard queries run against a real catalog (streamlit optional)."""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit")


@pytest.fixture()
def dashboard(session, make_image, tmp_path: Path):
    """Build a small catalog, then import the dashboard module by path."""
    import importlib.util
    import sys

    from framelake.dedup.cluster import run_dedup
    from framelake.ingest.scanner import ingest_file
    from framelake.pipeline import materialize_version
    from framelake.quality.gate import run_quality_gate
    from framelake.version.freeze import ensure_dataset

    for index in range(6):
        ingest_file(
            session,
            make_image(
                tmp_path / "media",
                f"d{index}.png",
                seed=index,
                color=(20 + 30 * index, 120, 150),
                noise=50.0 if index else 0.0,
            ),
        )
    # a flat black frame guarantees at least one defect reason for the quality page
    ingest_file(session, make_image(tmp_path / "media", "black.png", color=(0, 0, 0), noise=0.0))
    run_quality_gate(session)
    run_dedup(session)
    dataset = ensure_dataset(session, "dashboard-test")
    v1 = materialize_version(session, dataset.id, seed=3, semver="0.1.0")
    # second version with a subset, so the diff page has something to show
    from framelake.pipeline import split_items_for_frames

    items = split_items_for_frames(session)[:4]
    from framelake.split.group_split import group_split

    outcome = group_split(items, seed=3)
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
    from framelake.version.freeze import freeze_version

    freeze_version(session, dataset.id, rows, semver="0.1.1", seed=3)
    session.commit()

    module_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    spec = importlib.util.spec_from_file_location("framelake_dashboard_test", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["framelake_dashboard_test"] = module
    spec.loader.exec_module(module)


    # the fixture's session is bound to a session factory over this engine
    module.configure(session.get_bind())
    return module, v1["freeze"]["version_id"]


def test_versions_page_data(dashboard) -> None:
    module, _version_id = dashboard
    frame = module._query(module._versions_frame)
    assert len(frame) == 2
    assert {"version_id", "semver", "items", "manifest", "frozen_at"} <= set(frame.columns)
    assert all(len(str(value)) == 8 for value in frame["manifest"])


def test_version_diff_counts(dashboard) -> None:
    module, version_id = dashboard
    left = module._query(lambda session: module._version_items(session, version_id))
    right = module._query(lambda session: module._version_items(session, version_id + 1))
    # version 2 is built from the first four gated items, so it is a strict subset
    assert len(right) == 4
    assert len(left) > len(right)
    assert set(right) <= set(left)
    removed = set(left) - set(right)
    assert len(removed) == len(left) - len(right)
    assert all(len(payload) == 3 for payload in left.values())


def test_quality_frames(dashboard) -> None:
    module, _version_id = dashboard
    scores, reasons = module._query(module._quality)
    assert len(scores) == 7
    assert set(scores.columns) == {"gate", "bucket", "score"}
    assert not reasons.empty
    assert set(reasons.columns) == {"reason", "frames"}


def test_all_pages_execute_in_bare_mode(dashboard) -> None:
    module, _version_id = dashboard
    # bare mode: streamlit commands are no-ops, so this exercises the SQL paths
    for page in module.PAGES.values():
        page()
