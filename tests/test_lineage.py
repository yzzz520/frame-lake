"""Bidirectional lineage BFS."""

from __future__ import annotations

from framelake.lineage.graph import (
    add_edge,
    add_edges,
    both_directions,
    downstream,
    edge_count,
    find_edges,
    upstream,
)


def _build_chain(session) -> None:
    # frame:1 → dataset_version:1 → model_run:1 → eval_report:1
    add_edge(session, "frame", 1, "dataset_version", 1, transform="split:train", run_id="r1")
    add_edge(session, "dataset_version", 1, "model_run", 1, transform="train", run_id="r1")
    add_edge(session, "model_run", 1, "eval_report", 1, transform="evaluate", run_id="r2")


def test_duplicate_edge_is_ignored(session) -> None:
    assert add_edge(session, "a", 1, "b", 2, transform="t", run_id="r") is True
    assert add_edge(session, "a", 1, "b", 2, transform="t", run_id="r") is False
    # a different run is a different provenance edge
    assert add_edge(session, "a", 1, "b", 2, transform="t", run_id="r2") is True
    assert edge_count(session) == 2


def test_upstream_walks_ancestors(session) -> None:
    _build_chain(session)
    result = upstream(session, "eval_report", 1)
    kinds = {(node["type"], node["id"]) for node in result.nodes}
    assert kinds == {
        ("eval_report", "1"),
        ("model_run", "1"),
        ("dataset_version", "1"),
        ("frame", "1"),
    }
    assert result.max_depth == 3


def test_downstream_walks_descendants(session) -> None:
    _build_chain(session)
    result = downstream(session, "frame", 1)
    kinds = {(node["type"], node["id"]) for node in result.nodes}
    assert kinds == {
        ("frame", "1"),
        ("dataset_version", "1"),
        ("model_run", "1"),
        ("eval_report", "1"),
    }
    assert len(result.edges) == 3


def test_depth_limit_stops_traversal(session) -> None:
    _build_chain(session)
    shallow = downstream(session, "frame", 1, depth=1)
    assert {(n["type"], n["id"]) for n in shallow.nodes} == {
        ("frame", "1"),
        ("dataset_version", "1"),
    }
    assert shallow.max_depth == 1


def test_cycle_is_safe(session) -> None:
    add_edge(session, "a", 1, "b", 1, transform="t")
    add_edge(session, "b", 1, "a", 1, transform="t")
    result = downstream(session, "a", 1)
    assert len(result.nodes) == 2
    assert len(result.edges) == 2


def test_both_directions_payload(session) -> None:
    _build_chain(session)
    payload = both_directions(session, "dataset_version", 1)
    assert payload["root"] == {"type": "dataset_version", "id": "1"}
    assert payload["upstream"]["direction"] == "up"
    assert payload["downstream"]["direction"] == "down"
    assert len(payload["upstream"]["nodes"]) == 2
    assert len(payload["downstream"]["nodes"]) == 3


def test_add_edges_bulk_and_find_edges(session) -> None:
    added = add_edges(
        session,
        [
            ("frame", 1, "dataset_version", 5),
            ("frame", 2, "dataset_version", 5, "split:val"),
        ],
        run_id="bulk",
    )
    assert added == 2
    touching = find_edges(session, "dataset_version", "5")
    assert len(touching) == 2
    assert all(edge.run_id == "bulk" for edge in touching)
