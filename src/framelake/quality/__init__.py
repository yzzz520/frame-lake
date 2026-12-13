"""Quality gate: pure-numpy scorers, threshold gate, label audit."""

from framelake.quality.gate import GateDecision, run_quality_gate
from framelake.quality.labels import (
    SCENE_TAXONOMY,
    audit_labels,
    find_conflicting_groups,
    label_distribution,
    normalize_label,
    stratify_key,
)
from framelake.quality.scorers import (
    LAPLACIAN_3X3,
    QualityScore,
    convolve3x3,
    dead_frame_ratio,
    exposure_stats,
    laplacian_variance,
    score_frame,
    score_path,
)

__all__ = [
    "LAPLACIAN_3X3",
    "QualityScore",
    "convolve3x3",
    "laplacian_variance",
    "exposure_stats",
    "dead_frame_ratio",
    "score_frame",
    "score_path",
    "GateDecision",
    "run_quality_gate",
    "SCENE_TAXONOMY",
    "normalize_label",
    "label_distribution",
    "stratify_key",
    "find_conflicting_groups",
    "audit_labels",
]
