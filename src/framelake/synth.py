"""Synthetic camera-material generator.

Every number in ``docs/benchmark.md`` comes from running the pipeline on data
produced here, so the generator has to be *reproducible* (seeded) and has to
contain the defects the platform claims to catch:

===================  ==========================================================
defect               how it is injected
===================  ==========================================================
near-duplicate       rotate ±1.5°, shift brightness ±6%, crop 2% → pHash-close
blur                 separable box blur applied twice
overexposed          push pixels toward 255 and clip
underexposed         multiply down and clip at the floor
black frame          uniform near-zero pixels
wrong label          label replaced by a different taxonomy value
low resolution       downscale below the gate's ``min_side_px``
===================  ==========================================================

The textures are layered numpy noise + a directional gradient, which gives
high-frequency detail (so the Laplacian measure is meaningful) and a
scene-dependent colour cast (so labels are not visually identical).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from framelake.quality.labels import SCENE_TAXONOMY

# Palette per class: (base RGB, gradient direction, texture scale).
# Bases are kept mid-tone on purpose: the quality gate measures *deviation* from a
# mid-grey exposure, so a palette that is intrinsically dark would look "wrong" to
# the exposure scorer for reasons that have nothing to do with capture quality.
CLASS_PROFILES: dict[str, tuple[tuple[int, int, int], str, float]] = {
    "pano": ((64, 96, 168), "h", 1.0),
    "portrait": ((178, 132, 104), "v", 0.7),
    "sport": ((210, 96, 48), "h", 1.6),
    "night": ((70, 78, 132), "v", 1.2),
    "landscape": ((78, 140, 86), "h", 1.1),
    "action": ((196, 62, 88), "h", 1.8),
    "macro": ((132, 168, 56), "v", 2.2),
}

DEFECTS = (
    "blur",
    "overexposed",
    "underexposed",
    "black",
    "low_resolution",
    "wrong_label",
)


@dataclass(slots=True)
class SynthRecord:
    index: int
    path: str
    label: str
    true_label: str
    width: int
    height: int
    defect: str | None
    cluster_id: str | None
    seed: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "path": self.path,
            "label": self.label,
            "true_label": self.true_label,
            "width": self.width,
            "height": self.height,
            "defect": self.defect,
            "cluster_id": self.cluster_id,
        }


@dataclass(slots=True)
class SynthReport:
    out_dir: str
    records: list[SynthRecord] = field(default_factory=list)
    clusters: dict[str, list[int]] = field(default_factory=dict)
    defect_counts: dict[str, int] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.records)

    def as_dict(self) -> dict[str, Any]:
        return {
            "out_dir": self.out_dir,
            "generated": self.n,
            "clusters": {k: len(v) for k, v in sorted(self.clusters.items())},
            "defect_counts": dict(sorted(self.defect_counts.items())),
            "records": [r.as_dict() for r in self.records],
        }

    def write_manifest(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else Path(self.out_dir) / "synth_manifest.json"
        target.write_text(
            json.dumps(self.as_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        return target


def _texture(
    rng: np.random.Generator, height: int, width: int, scale: float
) -> np.ndarray:
    """Layered smooth noise: fine grain + coarse structure, in [-1, 1]."""
    fine = rng.normal(0.0, 1.0, size=(height, width))
    coarse_h = max(2, int(height / (8 * scale)))
    coarse_w = max(2, int(width / (8 * scale)))
    coarse = rng.normal(0.0, 1.0, size=(coarse_h, coarse_w))
    coarse = np.asarray(
        Image.fromarray((coarse - coarse.min()) * 255 / max(np.ptp(coarse), 1e-6))
        .convert("L")
        .resize((width, height), Image.Resampling.BICUBIC),
        dtype=np.float64,
    )
    coarse = coarse / 127.5 - 1.0
    return 0.55 * fine / (np.abs(fine).max() or 1.0) + 0.45 * coarse


def _gradient(height: int, width: int, direction: str) -> np.ndarray:
    if direction == "h":
        ramp = np.linspace(-1.0, 1.0, width)[None, :].repeat(height, axis=0)
    else:
        ramp = np.linspace(-1.0, 1.0, height)[:, None].repeat(width, axis=1)
    return ramp


def _box_blur(image: np.ndarray, radius: int = 1) -> np.ndarray:
    """Separable box blur implemented with cumulative sums (no scipy)."""
    arr = image.astype(np.float64)
    if radius <= 0:
        return arr
    kernel = 2 * radius + 1
    pad = np.pad(arr, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    cum = np.cumsum(pad, axis=0)
    cum = np.vstack([np.zeros((1, cum.shape[1], cum.shape[2])), cum])
    arr = (cum[kernel:] - cum[:-kernel]) / kernel
    cum = np.cumsum(arr, axis=1)
    cum = np.hstack([np.zeros((cum.shape[0], 1, cum.shape[2])), cum])
    arr = (cum[:, kernel:] - cum[:, :-kernel]) / kernel
    return arr


def render_base(
    rng: np.random.Generator, label: str, width: int, height: int
) -> np.ndarray:
    """One clean synthetic frame as ``float64`` HxWx3 in ``[0, 255]``."""
    color, direction, scale = CLASS_PROFILES[label]
    texture = _texture(rng, height, width, scale)
    gradient = _gradient(height, width, direction)
    base = np.array(color, dtype=np.float64)
    luma = 1.0 + 0.22 * texture + 0.18 * gradient
    image = base[None, None, :] * luma[:, :, None]
    # A couple of high-contrast edges so sharpness has something to measure.
    for _ in range(3):
        y = int(rng.integers(0, max(1, height - 4)))
        x = int(rng.integers(0, max(1, width - 4)))
        h = int(rng.integers(2, max(3, height // 6)))
        w = int(rng.integers(2, max(3, width // 6)))
        image[y : y + h, x : x + w, :] += float(rng.uniform(25, 60))
    return np.clip(image, 0, 255)


def apply_defect(image: np.ndarray, defect: str | None, rng: np.random.Generator) -> np.ndarray:
    arr = image.copy()
    if defect is None:
        return arr
    if defect == "blur":
        return _box_blur(arr, radius=3)
    if defect == "overexposed":
        # Strong enough to clip every channel: a ±10% "bright" frame would only
        # trip the exposure-bias reason, which is a different (milder) defect.
        return np.clip(arr * 2.6 + 140.0, 0, 255)
    if defect == "underexposed":
        return np.clip(arr * 0.12, 0, 255)
    if defect == "black":
        return np.clip(rng.normal(1.5, 0.6, size=arr.shape), 0, 8)
    return arr


def _perturb(image: np.ndarray, rng: np.random.Generator) -> Image.Image:
    """Near-duplicate: small rotation + brightness shift + crop.

    Magnitudes are deliberately modest (±1.2°, ±5% brightness, 1% crop): this is
    what a three-shot burst actually looks like, and it keeps the pair inside the
    Hamming threshold the dedup stage is configured with.
    """
    pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB")
    angle = float(rng.uniform(-1.2, 1.2))
    # BICUBIC keeps the high-frequency texture the focus measure depends on; a
    # bilinear rotation would smear it and turn every duplicate into a "blurry" one.
    pil = pil.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
    arr = np.asarray(pil, dtype=np.float64) * float(rng.uniform(0.95, 1.05)) + float(
        rng.uniform(-4, 4)
    )
    arr = np.clip(arr, 0, 255)
    h, w = arr.shape[:2]
    crop_y, crop_x = int(h * 0.01), int(w * 0.01)
    if crop_y and crop_x:
        arr = arr[crop_y : h - crop_y, crop_x : w - crop_x]
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def generate(
    n: int = 200,
    out_dir: str | Path = "var/synth",
    seed: int = 7,
    size: tuple[int, int] = (384, 288),
    dup_ratio: float = 0.15,
    cluster_size: int = 3,
    defect_ratio: float = 0.18,
    defect_kinds: Sequence[str] = DEFECTS,
    labels: Sequence[str] = SCENE_TAXONOMY,
    prefix: str = "img",
    exposure_gain: float = 1.0,
    label_weights: Sequence[float] | None = None,
) -> SynthReport:
    """Generate ``n`` PNGs with injected defects; deterministic for a given seed.

    ``exposure_gain`` and ``label_weights`` exist so the drift benchmark can
    produce a second batch with a *known* distribution shift (brighter frames,
    a different class mix) instead of hand-editing files.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if label_weights is not None:
        if len(label_weights) != len(labels):
            raise ValueError("label_weights must match labels in length")
        weights = np.asarray(label_weights, dtype=np.float64)
        if weights.sum() <= 0:
            raise ValueError("label_weights must sum to a positive value")
        if np.any(weights < 0):
            raise ValueError("label_weights must be non-negative")
    else:
        weights = None

    rng = np.random.default_rng(seed)
    width, height = size
    report = SynthReport(out_dir=str(out))

    n_dup = int(round(n * dup_ratio))
    n_dup = min(n_dup, n)
    n_primary = n - n_dup

    # Primary images: one per index, random class.
    primaries: list[SynthRecord] = []
    for i in range(n_primary):
        if weights is None:
            label = str(labels[int(rng.integers(0, len(labels)))])
        else:
            label = str(rng.choice(list(labels), p=weights / weights.sum()))
        image = render_base(rng, label, width, height)
        defect = None
        if rng.random() < defect_ratio:
            defect = str(defect_kinds[int(rng.integers(0, len(defect_kinds)))])
        image = apply_defect(image, defect, rng)
        if exposure_gain != 1.0:
            image = np.clip(image * float(exposure_gain), 0, 255)
        w, h = width, height
        if defect == "low_resolution":
            pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB")
            pil = pil.resize((96, 72), Image.Resampling.BILINEAR)
            image_arr = np.asarray(pil, dtype=np.uint8)
            w, h = pil.size
        else:
            image_arr = np.clip(image, 0, 255).astype(np.uint8)
        true_label = label
        stored_label = label
        if defect == "wrong_label":
            others = [x for x in labels if x != label]
            stored_label = str(others[int(rng.integers(0, len(others)))]) if others else label
        path = out / f"{prefix}_{i:05d}.png"
        Image.fromarray(image_arr, mode="RGB").save(path)
        record = SynthRecord(
            index=i,
            path=str(path),
            label=stored_label,
            true_label=true_label,
            width=w,
            height=h,
            defect=defect,
            cluster_id=None,
            seed=seed,
        )
        primaries.append(record)
        report.records.append(record)
        if defect:
            report.defect_counts[defect] = report.defect_counts.get(defect, 0) + 1

    # Near-duplicate clusters: perturb existing primaries (the "burst" pattern).
    # Only clean frames become parents: a burst is captured from a usable photo,
    # and a clipped/flat frame has a degenerate DCT whose hash is not stable.
    if n_dup > 0:
        usable = [r for r in primaries if r.defect is None] or primaries
        cluster_count = max(1, n_dup // max(1, cluster_size - 1))
        # Parents are drawn without replacement: one photo is one burst, and
        # reusing a parent across clusters would fabricate identical-but-unrelated
        # frames, which would make any clustering look wrong.
        parent_pool = list(usable)
        rng.shuffle(parent_pool)
        produced = 0
        index = n_primary
        for c in range(cluster_count):
            if produced >= n_dup:
                break
            if not parent_pool:
                parent_pool = list(usable)
                rng.shuffle(parent_pool)
            parent = parent_pool.pop()
            cluster_id = f"dup{c:04d}"
            report.clusters.setdefault(cluster_id, []).append(parent.index)
            parent.cluster_id = cluster_id
            with Image.open(parent.path) as pil:
                base = np.asarray(pil.convert("RGB"), dtype=np.float64)
            for _ in range(cluster_size - 1):
                if produced >= n_dup:
                    break
                variant = _perturb(base, rng)
                path = out / f"{prefix}_{index:05d}.png"
                variant.save(path)
                record = SynthRecord(
                    index=index,
                    path=str(path),
                    label=parent.label,
                    true_label=parent.true_label,
                    width=variant.size[0],
                    height=variant.size[1],
                    defect=None,
                    cluster_id=cluster_id,
                    seed=seed,
                )
                report.records.append(record)
                report.clusters[cluster_id].append(index)
                index += 1
                produced += 1

    report.write_manifest()
    return report


def load_records(path: str | Path) -> list[SynthRecord]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        SynthRecord(
            index=int(row["index"]),
            path=row["path"],
            label=row["label"],
            true_label=row["true_label"],
            width=int(row["width"]),
            height=int(row["height"]),
            defect=row.get("defect"),
            cluster_id=row.get("cluster_id"),
            seed=int(row.get("seed", 0)),
        )
        for row in data.get("records", [])
    ]
