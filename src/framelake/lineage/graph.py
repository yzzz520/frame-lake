"""Bidirectional lineage over typed nodes.

Every transform — ingest, quality gate, dedup, split, freeze, export, train — is
recorded as an edge ``(src) --transform--> (dst)``.  Two questions then become
cheap BFS traversals:

* ``upstream('dataset_version', '7')`` → which assets/frames fed version 7?
* ``downstream('frame', '3')`` → which versions and training runs consumed it?

Node ids are strings so frames, versions and runs share one namespace keyed by
``node_type``.  BFS is depth-limited and cycle-safe (visited set), and returns the
nodes ordered by distance so a UI can render a layered graph directly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from framelake.db.models import LineageEdge

Direction = Literal["up", "down"]


@dataclass(frozen=True, slots=True)
class Node:
    node_type: str
    node_id: str

    def as_dict(self) -> dict[str, str]:
        return {"type": self.node_type, "id": self.node_id}

    def as_tuple(self) -> tuple[str, str]:
        return (self.node_type, self.node_id)


@dataclass(slots=True)
class LineageResult:
    root: Node
    direction: Direction
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, str]] = field(default_factory=list)
    max_depth: int = 0
    truncated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "root": self.root.as_dict(),
            "direction": self.direction,
            "max_depth": self.max_depth,
            "truncated": self.truncated,
            "nodes": self.nodes,
            "edges": self.edges,
        }

    def node_set(self) -> set[tuple[str, str]]:
        return {(n["type"], n["id"]) for n in self.nodes}


def add_edge(
    session: Session,
    src_type: str,
    src_id: str | int,
    dst_type: str,
    dst_id: str | int,
    transform: str = "derive",
    run_id: str | None = None,
) -> bool:
    """Insert one edge; returns ``True`` when it was new.

    Idempotent: re-running a stage with the same ``run_id`` does not duplicate
    edges (the unique constraint is the source of truth).
    """
    src, dst = str(src_id), str(dst_id)
    existing = session.execute(
        select(LineageEdge.id).where(
            LineageEdge.src_type == src_type,
            LineageEdge.src_id == src,
            LineageEdge.dst_type == dst_type,
            LineageEdge.dst_id == dst,
            LineageEdge.transform == transform,
            LineageEdge.run_id.is_(None) if run_id is None else LineageEdge.run_id == run_id,
        )
    ).first()
    if existing:
        return False
    session.add(
        LineageEdge(
            src_type=src_type,
            src_id=src,
            dst_type=dst_type,
            dst_id=dst,
            transform=transform,
            run_id=run_id,
        )
    )
    session.flush()
    return True


def add_edges(session: Session, edges: Iterable[tuple[Any, ...]], run_id: str | None = None) -> int:
    """Bulk helper.  Each edge is ``(src_type, src_id, dst_type, dst_id, transform)``
    or ``(src_type, src_id, dst_type, dst_id)``; ``run_id`` applies to all."""
    added = 0
    for edge in edges:
        src_type, src_id, dst_type, dst_id = edge[0], edge[1], edge[2], edge[3]
        transform = edge[4] if len(edge) > 4 else "derive"
        added += int(add_edge(session, src_type, src_id, dst_type, dst_id, transform, run_id))
    return added


def _adjacent(session: Session, node: Node, direction: Direction) -> list[LineageEdge]:
    if direction == "up":
        stmt = select(LineageEdge).where(
            LineageEdge.dst_type == node.node_type, LineageEdge.dst_id == node.node_id
        )
    else:
        stmt = select(LineageEdge).where(
            LineageEdge.src_type == node.node_type, LineageEdge.src_id == node.node_id
        )
    return list(session.execute(stmt.order_by(LineageEdge.id)).scalars())


def traverse(
    session: Session,
    node_type: str,
    node_id: str | int,
    direction: Direction = "up",
    depth: int | None = None,
    max_nodes: int = 5000,
) -> LineageResult:
    """Breadth-first traversal from one node.

    ``depth=None`` means "until the frontier is exhausted"; ``max_nodes`` is a hard
    safety valve so a pathological graph cannot hang the API.
    """
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    root = Node(str(node_type), str(node_id))
    result = LineageResult(root=root, direction=direction)
    result.nodes.append({"type": root.node_type, "id": root.node_id, "depth": 0})

    seen: set[tuple[str, str]] = {root.as_tuple()}
    seen_edges: set[tuple[str, str, str, str, str]] = set()
    queue: deque[tuple[Node, int]] = deque([(root, 0)])

    while queue:
        current, current_depth = queue.popleft()
        if depth is not None and current_depth >= depth:
            continue
        for edge in _adjacent(session, current, direction):
            neighbour = (
                Node(edge.src_type, edge.src_id)
                if direction == "up"
                else Node(edge.dst_type, edge.dst_id)
            )
            key = (edge.src_type, edge.src_id, edge.dst_type, edge.dst_id, edge.transform)
            if key not in seen_edges:
                seen_edges.add(key)
                result.edges.append(
                    {
                        "src_type": edge.src_type,
                        "src_id": edge.src_id,
                        "dst_type": edge.dst_type,
                        "dst_id": edge.dst_id,
                        "transform": edge.transform,
                        "run_id": edge.run_id or "",
                    }
                )
            if neighbour.as_tuple() in seen:
                continue
            seen.add(neighbour.as_tuple())
            next_depth = current_depth + 1
            result.nodes.append(
                {"type": neighbour.node_type, "id": neighbour.node_id, "depth": next_depth}
            )
            result.max_depth = max(result.max_depth, next_depth)
            if len(seen) >= max_nodes:
                result.truncated = True
                return result
            queue.append((neighbour, next_depth))
    return result


def upstream(
    session: Session, node_type: str, node_id: str | int, depth: int | None = None
) -> LineageResult:
    return traverse(session, node_type, node_id, direction="up", depth=depth)


def downstream(
    session: Session, node_type: str, node_id: str | int, depth: int | None = None
) -> LineageResult:
    return traverse(session, node_type, node_id, direction="down", depth=depth)


def both_directions(
    session: Session, node_type: str, node_id: str | int, depth: int | None = None
) -> dict[str, Any]:
    """Convenience payload for the lineage API endpoint."""
    up = upstream(session, node_type, node_id, depth=depth)
    down = downstream(session, node_type, node_id, depth=depth)
    return {
        "root": {"type": str(node_type), "id": str(node_id)},
        "upstream": up.as_dict(),
        "downstream": down.as_dict(),
    }


def edge_count(session: Session) -> int:
    return int(session.execute(select(func.count(LineageEdge.id))).scalar_one())


def find_edges(
    session: Session, node_type: str | None = None, node_id: str | None = None
) -> list[LineageEdge]:
    """Edges touching a node on either side (or all edges when unfiltered)."""
    stmt = select(LineageEdge)
    if node_type and node_id is not None:
        stmt = stmt.where(
            or_(
                (LineageEdge.src_type == node_type) & (LineageEdge.src_id == str(node_id)),
                (LineageEdge.dst_type == node_type) & (LineageEdge.dst_id == str(node_id)),
            )
        )
    return list(session.execute(stmt.order_by(LineageEdge.id)).scalars())
