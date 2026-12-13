"""Grouped split — the invariant this project exists to guarantee.

The centrepiece is ``test_naive_split_leaks_and_grouped_does_not``: the same
dataset, split two ways. The naive splitter leaks on both checks (a group id in two
splits, and near-duplicate pairs across splits); the grouped splitter has neither
and passes ``assert_no_leakage``.
"""

from __future__ import annotations

import pytest

from framelake.split.group_split import (
    LeakageError,
    SplitItem,
    SplitOutcome,
    assert_no_leakage,
    group_split,
    items_from_rows,
    leakage_report,
    naive_random_split,
    split_salt,
)

RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def _spread_code(index: int, bits: int = 6, repeats: int = 10) -> str:
    """A 64-bit code whose distance to any other code is >= 10.

    The 6-bit index is repeated 10 times, so two different groups differ in at
    least ``10 * popcount(a ^ b) >= 10`` bits — comfortably above the Hamming
    threshold, which means "close" can only ever mean "same cluster" here.
    """
    value = 0
    for _ in range(repeats):
        value = (value << bits) | (index & ((1 << bits) - 1))
    return f"{value:016x}"


def make_clustered_items(
    n_groups: int = 40, cluster_size: int = 3, labels: tuple[str, ...] = ("pano", "sport", "night")
) -> tuple[list[SplitItem], dict[int, str]]:
    """Every group is a burst of byte-identical frames (distance 0)."""
    items: list[SplitItem] = []
    phash_of: dict[int, str] = {}
    frame_id = 1
    for group_index in range(n_groups):
        digest = _spread_code(group_index)
        label = labels[group_index % len(labels)]
        bucket = "AB"[group_index % 2]
        for _ in range(cluster_size):
            items.append(
                SplitItem(
                    frame_id=frame_id,
                    group_id=f"g{group_index:05d}",
                    label=label,
                    bucket=bucket,
                    phash=digest,
                )
            )
            phash_of[frame_id] = digest
            frame_id += 1
    return items, phash_of


def test_naive_split_leaks_and_grouped_does_not() -> None:
    items, phash_of = make_clustered_items()

    naive = naive_random_split(items, ratios=RATIOS, seed=20240517)
    grouped = group_split(items, ratios=RATIOS, seed=20240517)

    naive_report = leakage_report(naive, phash_of, threshold=8)
    group_report = leakage_report(grouped, phash_of, threshold=8)

    # the naive splitter tears clusters apart on both axes
    assert naive_report["n_shared_groups"] > 0
    assert naive_report["n_neighbor_leaks"] > 0
    assert naive_report["leak_rate"] > 0.5
    with pytest.raises(LeakageError):
        assert_no_leakage(naive, phash_of, threshold=8)

    # the grouped splitter keeps every cluster intact
    assert group_report["n_shared_groups"] == 0
    assert group_report["n_neighbor_leaks"] == 0
    assert group_report["leak_rate"] == 0.0
    report = assert_no_leakage(grouped, phash_of, threshold=8)
    assert report["n_neighbor_leaks"] == 0


def test_grouped_split_assigns_every_frame_exactly_once() -> None:
    items, _ = make_clustered_items()
    outcome = group_split(items, ratios=RATIOS, seed=1)
    assigned = [fid for ids in outcome.splits.values() for fid in ids]
    assert len(assigned) == len(set(assigned)) == len(items)
    assert set(assigned) == {item.frame_id for item in items}
    assert all(outcome.splits[name] for name in RATIOS)


def test_group_ids_never_straddle_splits() -> None:
    items, _ = make_clustered_items(n_groups=25)
    outcome = group_split(items, ratios=RATIOS, seed=7)
    seen: dict[str, str] = {}
    for name, ids in outcome.splits.items():
        for frame_id in ids:
            group = next(item.group_id for item in items if item.frame_id == frame_id)
            assert seen.setdefault(group, name) == name


def test_split_is_reproducible_for_the_same_seed() -> None:
    items, _ = make_clustered_items(n_groups=20)
    first = group_split(items, ratios=RATIOS, seed=42)
    second = group_split(list(reversed(items)), ratios=RATIOS, seed=42)
    assert first.splits == second.splits
    assert first.groups == second.groups


def test_different_seed_can_change_assignment() -> None:
    items, _ = make_clustered_items(n_groups=30)
    a = group_split(items, ratios=RATIOS, seed=1).split_of()
    b = group_split(items, ratios=RATIOS, seed=2).split_of()
    assert a != b


def test_stratification_reaches_every_split_per_label() -> None:
    items, _ = make_clustered_items(n_groups=60, cluster_size=2)
    outcome = group_split(items, ratios=RATIOS, seed=3)
    by_label: dict[str, dict[str, int]] = {}
    for item in items:
        split = outcome.split_of()[item.frame_id]
        by_label.setdefault(item.label, {}).setdefault(split, 0)
        by_label[item.label][split] += 1
    for label, counts in by_label.items():
        assert set(counts) == {"train", "val", "test"}, label
        assert counts["train"] > counts["val"]


def test_ratio_deviation_is_small() -> None:
    items, _ = make_clustered_items(n_groups=100, cluster_size=2)
    outcome = group_split(items, ratios={"train": 0.7, "val": 0.2, "test": 0.1}, seed=11)
    total = sum(outcome.sizes.values())
    for name, target in {"train": 0.7, "val": 0.2, "test": 0.1}.items():
        assert abs(outcome.sizes[name] / total - target) < 0.06, (name, outcome.sizes)


def test_assert_detects_shared_group_even_without_near_duplicates() -> None:
    items = [
        SplitItem(frame_id=1, group_id="dup", phash=_spread_code(1)),
        SplitItem(frame_id=2, group_id="dup", phash=_spread_code(2)),
    ]
    outcome = SplitOutcome(
        strategy="handmade",
        seed=0,
        splits={"train": [1], "val": [2], "test": []},
        groups={"train": ["dup"], "val": ["dup"], "test": []},
    )
    with pytest.raises(LeakageError):
        assert_no_leakage(outcome, {1: items[0].phash, 2: items[1].phash}, threshold=2)
    # explicit opt-out is possible, and the near-duplicate check still applies
    assert_no_leakage(
        outcome, {1: items[0].phash, 2: items[1].phash}, threshold=2, allow_shared_groups=True
    )


def test_assert_detects_near_duplicate_across_split_without_shared_group() -> None:
    close_a = "0000000000000000"
    close_b = f"{0b1111:016x}"  # distance 4 → same scene, different group id
    outcome = SplitOutcome(
        strategy="stale-dedup",
        seed=0,
        splits={"train": [1], "val": [2], "test": []},
        groups={"train": ["g1"], "val": ["g2"], "test": []},
    )
    with pytest.raises(LeakageError):
        assert_no_leakage(outcome, {1: close_a, 2: close_b}, threshold=6)


def test_split_salt_is_stable_and_stratum_specific() -> None:
    assert split_salt(7, "pano|A") == split_salt(7, "pano|A")
    assert split_salt(7, "pano|A") != split_salt(8, "pano|A")
    assert split_salt(7, "pano|A") != split_salt(7, "sport|A")


def test_items_from_rows_defaults() -> None:
    items = items_from_rows([{"frame_id": 5, "phash": "0" * 16}])
    assert items[0].group_id == "single:5"
    assert items[0].bucket == "B"
    assert items[0].label == "unknown"
