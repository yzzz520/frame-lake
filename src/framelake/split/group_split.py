"""Leak-free grouped split — the core invariant of the platform.

A random split of frames is wrong even when the frames come from different files:
a three-shot burst, or the same panorama exported twice, puts near-identical
pixels on both sides of the train/val boundary.  Validation then measures
memorisation instead of generalisation, offline numbers look great, and the model
tanks in production.

So the unit of splitting is the **group** (a dedup cluster, or a single asset when
it has no near-duplicate).  Groups are allocated whole, stratified on
``(label, quality_bucket)``, with a fixed seed.  ``assert_no_leakage`` proves the
property afterwards — and the test-suite proves that the naive splitter does *not*
have it.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from framelake.dedup.phash import hamming

DEFAULT_RATIOS: dict[str, float] = {"train": 0.8, "val": 0.1, "test": 0.1}


class LeakageError(AssertionError):
    """Raised when a split violates the group / near-duplicate invariant."""


@dataclass(slots=True)
class SplitItem:
    frame_id: int
    group_id: str
    label: str = "unknown"
    bucket: str = "B"
    phash: str | None = None

    @property
    def stratum(self) -> str:
        return f"{self.label or 'unknown'}|{self.bucket or 'NA'}"


@dataclass(slots=True)
class SplitOutcome:
    strategy: str
    seed: int
    splits: dict[str, list[int]] = field(default_factory=dict)
    groups: dict[str, list[str]] = field(default_factory=dict)
    ratios: dict[str, float] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def sizes(self) -> dict[str, int]:
        return {name: len(ids) for name, ids in self.splits.items()}

    def split_of(self) -> dict[int, str]:
        return {fid: name for name, ids in self.splits.items() for fid in ids}

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "seed": self.seed,
            "sizes": self.sizes,
            "groups": {name: len(gids) for name, gids in self.groups.items()},
            "ratios": self.ratios,
            "stats": self.stats,
        }


def _normalize_ratios(ratios: Mapping[str, float]) -> dict[str, float]:
    if not ratios:
        raise ValueError("ratios must not be empty")
    total = float(sum(ratios.values()))
    if total <= 0:
        raise ValueError("ratios must sum to a positive number")
    out = {name: float(value) / total for name, value in ratios.items()}
    if out.get("train", 0.0) <= 0:
        raise ValueError("train ratio must be positive")
    return out


def split_salt(seed: int, stratum: str) -> int:
    """Stable per-stratum RNG seed.

    Hashing the seed with the stratum means adding a new class does not reshuffle
    the allocation of every other class — splits stay diff-friendly across
    dataset versions.
    """
    digest = hashlib.sha256(f"{seed}:{stratum}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def group_split(
    items: Sequence[SplitItem],
    ratios: Mapping[str, float] | None = None,
    seed: int = 20240517,
    strategy: str = "group",
) -> SplitOutcome:
    """Allocate whole groups to splits, stratified by ``(label, bucket)``.

    Deterministic for a given ``(items, ratios, seed)``: groups inside a stratum
    are ordered by ``(-size, group_id)`` and the per-stratum RNG only decides ties
    in the deficit calculation, so the same inputs always reproduce byte-identical
    split assignments.
    """
    ratio_map = _normalize_ratios(ratios or DEFAULT_RATIOS)
    order = list(ratio_map.keys())

    by_group: dict[str, list[SplitItem]] = defaultdict(list)
    for item in items:
        by_group[item.group_id].append(item)
    if not by_group:
        return SplitOutcome(strategy=strategy, seed=seed, ratios=ratio_map)

    # group -> (stratum, size); stratum is the majority cell, ties → smallest key
    group_stratum: dict[str, str] = {}
    for gid, members in by_group.items():
        counts: dict[str, int] = defaultdict(int)
        for member in members:
            counts[member.stratum] += 1
        group_stratum[gid] = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    strata: dict[str, list[str]] = defaultdict(list)
    for gid, stratum in group_stratum.items():
        strata[stratum].append(gid)

    assigned: dict[str, str] = {}
    for stratum in sorted(strata):
        group_ids = strata[stratum]
        rng = random.Random(split_salt(seed, stratum))
        # Big groups first (they distort the ratios most if placed late), and the
        # seed shuffles *within* a size class — that is what makes the seed matter
        # without letting a huge cluster land in a small split.
        ordered: list[str] = []
        for size in sorted({len(by_group[gid]) for gid in group_ids}, reverse=True):
            same_size = sorted(gid for gid in group_ids if len(by_group[gid]) == size)
            rng.shuffle(same_size)
            ordered.extend(same_size)

        stratum_total = sum(len(by_group[gid]) for gid in ordered)
        target = {name: ratio_map[name] * stratum_total for name in order}
        current = {name: 0 for name in order}

        for gid in ordered:
            size = len(by_group[gid])
            # deficit relative to target; empty targets are excluded so val/test
            # do not hoover up tiny strata they can never fill evenly
            candidates = [name for name in order if target[name] > 0]
            if not candidates:  # pragma: no cover - guarded by ratio validation
                candidates = order
            best = max(
                candidates,
                key=lambda name: (
                    (target[name] - current[name]) / max(target[name], 1e-9),
                    -order.index(name),
                ),
            )
            assigned[gid] = best
            current[best] += size

    # Repair: a split that ended up empty while another holds >=2 groups gets one
    # group moved in, so val/test are never silently absent.
    empty = [name for name in order if name not in assigned.values()]
    if empty and len(by_group) >= len(order):
        for name in empty:
            donors = sorted(
                (s for s in order if list(assigned.values()).count(s) >= 2),
                key=lambda s: -sum(len(by_group[g]) for g, v in assigned.items() if v == s),
            )
            if not donors:
                break
            donor = donors[0]
            movable = sorted(
                (g for g, v in assigned.items() if v == donor),
                key=lambda g: (len(by_group[g]), g),
            )
            if movable:
                assigned[movable[0]] = name

    outcome = SplitOutcome(strategy=strategy, seed=seed, ratios=ratio_map)
    for name in order:
        outcome.splits[name] = []
        outcome.groups[name] = []
    for gid in sorted(assigned):
        name = assigned[gid]
        outcome.groups[name].append(gid)
        outcome.splits[name].extend(sorted(m.frame_id for m in by_group[gid]))
    for name in order:
        outcome.splits[name].sort()
        outcome.groups[name].sort()

    outcome.stats = {
        "items": len(items),
        "groups": len(by_group),
        "strata": len(strata),
        "sizes": outcome.sizes,
        "group_counts": {name: len(gids) for name, gids in outcome.groups.items()},
        "max_group_size": max(len(v) for v in by_group.values()),
    }
    return outcome


def naive_random_split(
    items: Sequence[SplitItem],
    ratios: Mapping[str, float] | None = None,
    seed: int = 20240517,
) -> SplitOutcome:
    """Item-level random split — the baseline that leaks.

    Kept in the codebase on purpose: it is the control group for the leakage
    benchmark, and the test-suite asserts that it *does* leak on clustered data.
    """
    ratio_map = _normalize_ratios(ratios or DEFAULT_RATIOS)
    order = list(ratio_map.keys())
    ids = sorted(items, key=lambda item: item.frame_id)
    rng = random.Random(seed)
    shuffled = [item.frame_id for item in ids]
    rng.shuffle(shuffled)

    n = len(shuffled)
    train_ratio = ratio_map["train"]
    n_train = int(round(n * train_ratio))
    remaining = order[1:]
    rest = n - n_train
    cuts: dict[str, list[int]] = {"train": shuffled[:n_train]}
    cursor = n_train
    if remaining:
        rest_ratio_total = sum(ratio_map[name] for name in remaining) or 1.0
        taken = 0
        for idx, name in enumerate(remaining):
            if idx == len(remaining) - 1:
                take = rest - taken
            else:
                take = int(round(rest * ratio_map[name] / rest_ratio_total))
            cuts[name] = shuffled[cursor : cursor + take]
            cursor += take
            taken += take

    outcome = SplitOutcome(strategy="naive", seed=seed, ratios=ratio_map)
    group_of = {item.frame_id: item.group_id for item in items}
    for name in order:
        ids = sorted(cuts.get(name, []))
        outcome.splits[name] = ids
        # Intentionally *not* de-duplicated across splits: seeing the same group
        # in two splits is exactly the defect this baseline is meant to expose.
        outcome.groups[name] = sorted({group_of[fid] for fid in ids})
    outcome.stats = {
        "items": n,
        "groups": len({i.group_id for i in items}),
        "sizes": outcome.sizes,
        "group_counts": {name: len(g) for name, g in outcome.groups.items()},
    }
    return outcome


def leakage_report(
    outcome: SplitOutcome,
    phash_of: Mapping[int, str],
    threshold: int = 6,
) -> dict[str, Any]:
    """Measure group overlap and cross-split near-duplicate pairs.

    ``leak_rate`` is the fraction of held-out (non-train) samples that have at
    least one near neighbour inside train — the number that matters, because the
    held-out side is what the metric is reported on.
    """
    split_of = outcome.split_of()
    counted = {fid for ids in outcome.splits.values() for fid in ids}

    group_splits: dict[str, set[str]] = defaultdict(set)
    for name, gids in outcome.groups.items():
        for gid in gids:
            group_splits[gid].add(name)
    shared_groups = {gid: sorted(s) for gid, s in group_splits.items() if len(s) > 1}

    by_split: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for frame_id, name in split_of.items():
        digest = phash_of.get(frame_id)
        if digest:
            by_split[name].append((frame_id, digest))

    neighbor_leaks: list[dict[str, Any]] = []
    names = sorted(by_split)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            for fid_a, hash_a in by_split[left]:
                for fid_b, hash_b in by_split[right]:
                    distance = hamming(hash_a, hash_b)
                    if distance <= threshold:
                        neighbor_leaks.append(
                            {
                                "a": fid_a,
                                "a_split": left,
                                "b": fid_b,
                                "b_split": right,
                                "distance": distance,
                            }
                        )

    held_out_ids = [
        fid for name, ids in outcome.splits.items() if name != "train" for fid in ids
    ]
    held_out_set = set(held_out_ids)
    train_ids = set(outcome.splits.get("train", []))
    leaked_ids = {
        fid
        for leak in neighbor_leaks
        for fid in (leak["a"], leak["b"])
        if fid in held_out_set and (leak["a"] in train_ids or leak["b"] in train_ids)
    }
    denominator = len(held_out_ids)

    return {
        "items": len(counted),
        "shared_groups": shared_groups,
        "n_shared_groups": len(shared_groups),
        "neighbor_leaks": neighbor_leaks[:50],
        "n_neighbor_leaks": len(neighbor_leaks),
        "held_out_items": denominator,
        "leaked_held_out_items": len(leaked_ids),
        "leak_rate": (len(leaked_ids) / denominator) if denominator else 0.0,
        "threshold": threshold,
    }


def assert_no_leakage(
    outcome: SplitOutcome,
    phash_of: Mapping[int, str],
    threshold: int = 6,
    allow_shared_groups: bool = False,
) -> dict[str, Any]:
    """Fail fast if the split is not train/val/test clean.

    Two independent checks, because they catch different bugs:

    * **group check** — a ``group_id`` may appear in exactly one split (catches a
      bug in the allocator itself);
    * **near-duplicate check** — no cross-split pair may be within ``threshold``
      bits (catches stale pHashes or a dedup pass that never ran).

    Returns the report on success so callers can log the numbers.
    """
    report = leakage_report(outcome, phash_of, threshold=threshold)
    problems: list[str] = []
    if report["n_shared_groups"] and not allow_shared_groups:
        problems.append(
            f"{report['n_shared_groups']} group(s) straddle split boundaries: "
            f"{list(report['shared_groups'])[:5]}"
        )
    if report["n_neighbor_leaks"]:
        problems.append(
            f"{report['n_neighbor_leaks']} near-duplicate pair(s) cross splits "
            f"(threshold={threshold})"
        )
    if problems:
        raise LeakageError("; ".join(problems) + f" | report={report['n_shared_groups']}")
    return report


def items_from_rows(
    rows: Iterable[Mapping[str, Any]],
    phash_of: Mapping[int, str] | None = None,
) -> list[SplitItem]:
    """Build ``SplitItem``s from DB-shaped mappings."""
    phash_of = phash_of or {}
    out: list[SplitItem] = []
    for row in rows:
        fid = int(row["frame_id"])
        out.append(
            SplitItem(
                frame_id=fid,
                group_id=str(row.get("group_id") or f"single:{fid}"),
                label=str(row.get("label") or "unknown"),
                bucket=str(row.get("bucket") or "B"),
                phash=row.get("phash") or phash_of.get(fid),
            )
        )
    return out
