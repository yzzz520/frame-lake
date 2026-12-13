"""Split strategies: leak-free grouped split and the naive baseline."""

from framelake.split.group_split import (
    DEFAULT_RATIOS,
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

__all__ = [
    "DEFAULT_RATIOS",
    "LeakageError",
    "SplitItem",
    "SplitOutcome",
    "group_split",
    "naive_random_split",
    "leakage_report",
    "assert_no_leakage",
    "items_from_rows",
    "split_salt",
]
