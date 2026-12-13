"""Union-find clustering over Hamming distance.

The clustering question is "are these two samples the same scene?", which is an
*equivalence* question, so union-find over an edge set is the natural structure:
transitivity is what makes a three-shot burst collapse into one group even when
shot 1 and shot 3 differ by more than the threshold.

Complexity: the pairwise matrix is ``O(n^2)`` memory.  For the scale this
platform ingests per batch (tens of thousands) that is fine; the extension for
larger corpora is blocking by hash prefix, documented in ``docs/design-decisions.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from framelake.config import get_settings
from framelake.db.models import Frame
from framelake.dedup.descriptor import (
    DEFAULT_COSINE_THRESHOLD,
    DESCRIPTOR_DIM,
    cosine_matrix,
    descriptor_from_list,
    descriptor_from_path,
    descriptor_to_list,
)
from framelake.dedup.phash import hamming_matrix, phash_from_path


class UnionFind:
    """Disjoint-set forest with path halving and union by size."""

    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.parent = list(range(n))
        self.size = [1] * n
        self.components = n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.components -= 1
        return True

    def groups(self) -> dict[int, list[int]]:
        """Component root → sorted member list."""
        out: dict[int, list[int]] = {}
        for index in range(len(self.parent)):
            out.setdefault(self.find(index), []).append(index)
        return {root: sorted(members) for root, members in sorted(out.items())}


@dataclass(slots=True)
class ClusterResult:
    """Outcome of one clustering pass.

    ``group_of`` maps an input index to a ``g00001``-style group id, and
    ``representatives`` maps each group id to the index chosen as its
    representative (the lowest input index, i.e. the oldest sample).
    """

    group_of: dict[int, str] = field(default_factory=dict)
    groups: dict[str, list[int]] = field(default_factory=dict)
    representatives: dict[str, int] = field(default_factory=dict)
    duplicate_count: int = 0
    threshold: int = 6

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    @property
    def n_items(self) -> int:
        return len(self.group_of)

    def sizes(self) -> list[int]:
        return sorted((len(v) for v in self.groups.values()), reverse=True)

    def as_dict(self) -> dict[str, object]:
        return {
            "items": self.n_items,
            "groups": self.n_groups,
            "duplicates": self.duplicate_count,
            "threshold": self.threshold,
            "largest_groups": self.sizes()[:10],
        }


def cluster_hashes(
    hashes: Sequence[str], threshold: int = 6, uf: UnionFind | None = None
) -> ClusterResult:
    """Cluster 64-bit hashes by Hamming distance.

    Clustering is done per connected component: two items join if the distance is
    ``<= threshold``, and the relation is closed transitively.
    """
    return cluster_items(hashes, threshold=threshold, uf=uf)


def cluster_items(
    hashes: Sequence[str],
    threshold: int = 8,
    descriptors: Sequence[Sequence[float] | None] | None = None,
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
    uf: UnionFind | None = None,
) -> ClusterResult:
    """Cluster by hash distance, optionally fused with descriptor cosine similarity.

    Two frames share a group when **either** signal says they are the same scene:

    * ``hamming(phash_a, phash_b) <= threshold`` — catches re-encodes, mild exposure
      shifts and small rotations, but the hash is a median-thresholded decision, so
      a handful of flipped bits (or none) can sit on the wrong side of the cut;
    * ``cosine(descriptor_a, descriptor_b) >= cosine_threshold`` — the same 64
      coefficients kept as magnitudes, which recovers pairs whose bits disagreed.

    Union-find then closes the relation transitively, so a pair that neither signal
    links directly can still end up in one group through a third frame.
    """
    n = len(hashes)
    if n == 0:
        return ClusterResult(threshold=threshold)
    if threshold < 0 or threshold > 64:
        raise ValueError("threshold must be within [0, 64]")
    if descriptors is not None and len(descriptors) != n:
        raise ValueError("descriptors must align with hashes")

    distances = hamming_matrix(list(hashes))
    cosines = None
    if descriptors is not None:
        vectors = [
            descriptor_from_list(vec) if vec is not None else np.zeros(DESCRIPTOR_DIM)
            for vec in descriptors
        ]
        cosines = cosine_matrix(vectors)

    union = uf or UnionFind(n)
    for i in range(n):
        row = distances[i]
        cosine_row = cosines[i] if cosines is not None else None
        for j in range(i + 1, n):
            if row[j] <= threshold:
                union.union(i, j)
            elif cosine_row is not None and cosine_row[j] >= cosine_threshold:
                union.union(i, j)

    components = union.groups()
    result = ClusterResult(threshold=threshold)
    for order, (_root, members) in enumerate(components.items(), start=1):
        gid = f"g{order:05d}"
        result.groups[gid] = members
        result.representatives[gid] = members[0]
        for index in members:
            result.group_of[index] = gid
        result.duplicate_count += max(0, len(members) - 1)
    return result


def run_dedup(
    session: Session,
    threshold: int | None = None,
    only_missing: bool = True,
    cosine_threshold: float | None = None,
    use_descriptor: bool = True,
) -> ClusterResult:
    """Compute missing pHashes/descriptors, cluster, persist ``group_id``.

    ``only_missing`` restricts scoring to frames whose ``phash`` is NULL, which
    makes re-running the stage cheap after new assets arrive.
    """
    cfg = get_settings()
    threshold = cfg.phash_hamming_threshold if threshold is None else int(threshold)
    cos_threshold = (
        cfg.descriptor_cosine_threshold if cosine_threshold is None else float(cosine_threshold)
    )

    stmt = select(Frame).order_by(Frame.id)
    if only_missing:
        stmt = stmt.where(Frame.phash.is_(None))
    frames: list[Frame] = list(session.execute(stmt).scalars())
    if not frames:
        return ClusterResult(threshold=threshold)

    hashes: list[str] = []
    descriptors: list[list[float] | None] = []
    for frame in frames:
        digest = frame.phash
        descriptor_values = frame.descriptor
        path = frame.path or (frame.asset.uri if frame.asset else None)
        if not digest or (use_descriptor and not descriptor_values):
            if not path:
                digest = digest or "0" * 16
            else:
                try:
                    digest = digest or phash_from_path(path)
                    if use_descriptor and not descriptor_values:
                        descriptor_values = descriptor_to_list(descriptor_from_path(path))
                except Exception:
                    digest = digest or "0" * 16
            frame.phash = digest
            if use_descriptor:
                frame.descriptor = descriptor_values
        hashes.append(digest)
        descriptors.append(descriptor_values if use_descriptor else None)

    result = cluster_items(
        hashes,
        threshold=threshold,
        descriptors=descriptors if use_descriptor else None,
        cosine_threshold=cos_threshold,
    )
    for index, frame in enumerate(frames):
        gid = result.group_of[index]
        frame.group_id = gid
        frame.is_group_rep = result.representatives[gid] == index
    session.flush()
    return result


def group_map(session: Session, version_scope: Iterable[int] | None = None) -> dict[int, str]:
    """``frame_id -> group_id`` for every clustered frame."""
    stmt = select(Frame.id, Frame.group_id).where(Frame.group_id.is_not(None))
    rows = session.execute(stmt).all()
    out = {int(fid): str(gid) for fid, gid in rows}
    if version_scope is not None:
        keep = set(version_scope)
        out = {fid: gid for fid, gid in out.items() if fid in keep}
    return out
