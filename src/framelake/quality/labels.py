"""Label hygiene: canonical taxonomy, stratification keys, group conflicts.

Label noise is the cheapest way to poison a dataset, and most of it is
*structural* rather than random: the same near-duplicate cluster labelled two
different ways, a label outside the taxonomy, a low-confidence machine label
that nobody reviewed.  All three are detectable without ground truth, which is
what this module does.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

SCENE_TAXONOMY: tuple[str, ...] = (
    "pano",
    "portrait",
    "sport",
    "night",
    "landscape",
    "action",
    "macro",
)

# Raw annotation strings seen in the wild → canonical taxonomy value.
_ALIASES: dict[str, str] = {
    "panorama": "pano",
    "360": "pano",
    "全景": "pano",
    "人像": "portrait",
    "people": "portrait",
    "运动": "sport",
    "sports": "sport",
    "夜间": "night",
    "lowlight": "night",
    "low_light": "night",
    "风景": "landscape",
    "scenery": "landscape",
    "动作": "action",
    "macro_shot": "macro",
    "微距": "macro",
}


def normalize_label(raw: str | None) -> str | None:
    """Map a raw label to the canonical taxonomy, or ``None`` when unknown."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    if text in SCENE_TAXONOMY:
        return text
    if text in _ALIASES:
        return _ALIASES[text]
    slug = text.replace("-", "_").replace(" ", "_")
    if slug in _ALIASES:
        return _ALIASES[slug]
    if slug in SCENE_TAXONOMY:
        return slug
    return None


def label_distribution(labels: Iterable[str], normalize: bool = True) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for raw in labels:
        key = normalize_label(raw) if normalize else raw
        if key is None:
            key = "unknown"
        counter[key] += 1
    return dict(sorted(counter.items()))


def stratify_key(label: str | None, bucket: str | None = None) -> str:
    """Stratification cell used by the grouped splitter."""
    return f"{label or 'unknown'}|{bucket or 'NA'}"


def find_conflicting_groups(
    group_of: Mapping[int, str], label_of: Mapping[int, str]
) -> list[dict[str, Any]]:
    """Groups whose members disagree on the label.

    A dedup group is by construction "the same scene", so a label disagreement
    inside a group means at least one annotation is wrong.  Returns one entry per
    conflicting group with the majority label and the offending frame ids.
    """
    members: dict[str, list[int]] = defaultdict(list)
    for frame_id, group in group_of.items():
        if frame_id in label_of:
            members[group].append(frame_id)

    conflicts: list[dict[str, Any]] = []
    for group, frame_ids in sorted(members.items()):
        values = {frame_id: label_of[frame_id] for frame_id in frame_ids}
        distinct = set(values.values())
        if len(distinct) <= 1:
            continue
        counts = Counter(values.values())
        majority, _ = counts.most_common(1)[0]
        conflicts.append(
            {
                "group_id": group,
                "size": len(frame_ids),
                "labels": dict(sorted(counts.items())),
                "majority": majority,
                "suspect_frame_ids": [
                    fid for fid, lab in sorted(values.items()) if lab != majority
                ],
            }
        )
    return conflicts


def audit_labels(
    rows: Iterable[Mapping[str, Any]],
    taxonomy: Iterable[str] = SCENE_TAXONOMY,
    confidence_floor: float = 0.6,
) -> dict[str, Any]:
    """Audit a label table.

    ``rows`` items are mappings with keys ``frame_id``, ``label``, ``source`` and
    optional ``confidence``.  Returns counts plus the concrete offending ids.
    """
    allowed = set(taxonomy)
    out = {
        "total": 0,
        "out_of_taxonomy": [],
        "low_confidence": [],
        "machine_unreviewed": 0,
        "distribution": {},
    }
    distribution: Counter[str] = Counter()
    for row in rows:
        out["total"] += 1
        raw = row.get("label")
        canon = normalize_label(raw)
        distribution[canon or "unknown"] += 1
        if canon is None or canon not in allowed:
            out["out_of_taxonomy"].append({"frame_id": row.get("frame_id"), "label": raw})
        confidence = row.get("confidence")
        if confidence is not None and float(confidence) < confidence_floor:
            out["low_confidence"].append(
                {"frame_id": row.get("frame_id"), "confidence": float(confidence)}
            )
        if str(row.get("source") or "").startswith("machine"):
            out["machine_unreviewed"] += 1
    out["distribution"] = dict(sorted(distribution.items()))
    return out
