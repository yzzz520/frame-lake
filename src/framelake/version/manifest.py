"""Immutable manifests.

A dataset version is not "a table of ids" — it is a set of JSONL shards whose
digests are pinned by a single ``manifest_hash``.  Anyone who reads the exported
files can recompute that hash and compare it with the value the trainer was told
to expect; a mismatch means the bytes on disk are not the bytes that were frozen.

Layout::

    versions/<dataset>/<semver>/
        manifest.json            # metadata + shard digests + manifest_hash
        train.jsonl
        val.jsonl
        test.jsonl

``manifest_hash = sha256("\\n".join(sorted("name:sha256")))`` — sorted so shard
ordering never affects the digest, one line per shard so a rename changes the
hash (paths are part of the contract).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

MANIFEST_NAME = "manifest.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_hash_from_shards(shards: Mapping[str, str]) -> str:
    """Digest of the sorted ``filename:sha256`` lines of every shard.

    The key must be the shard's **file name** (``train.jsonl``), matching what
    ``manifest.json`` records, so an independent verifier can recompute it from
    the directory alone.
    """
    lines = sorted(f"{name}:{digest}" for name, digest in shards.items())
    payload = "\n".join(lines)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class ShardInfo:
    name: str
    file: str
    sha256: str
    count: int
    bytes: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "file": self.file,
            "sha256": self.sha256,
            "count": self.count,
            "bytes": self.bytes,
        }


@dataclass(slots=True)
class ManifestInfo:
    manifest_hash: str
    path: Path
    shards: dict[str, ShardInfo] = field(default_factory=dict)
    item_count: int = 0
    shard_bytes: int = 0

    def shard_hashes(self) -> dict[str, str]:
        return {name: info.sha256 for name, info in self.shards.items()}

    def as_dict(self) -> dict[str, Any]:
        return {
            "manifest_hash": self.manifest_hash,
            "path": str(self.path),
            "item_count": self.item_count,
            "shard_bytes": self.shard_bytes,
            "shards": {name: info.as_dict() for name, info in sorted(self.shards.items())},
        }


def _jsonl_lines(rows: Sequence[Mapping[str, Any]]) -> bytes:
    ordered = sorted(rows, key=lambda row: (int(row["frame_id"]), str(row.get("split", ""))))
    return b"".join(
        (json.dumps(dict(row), sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        for row in ordered
    )


def write_manifest(
    out_dir: str | Path,
    items_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    metadata: Mapping[str, Any] | None = None,
    extra_files: Sequence[str] = (),
) -> ManifestInfo:
    """Write JSONL shards + ``manifest.json`` and return the pinned digest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    shards: dict[str, ShardInfo] = {}
    shard_bytes = 0
    item_count = 0
    for split in sorted(items_by_split):
        rows = list(items_by_split[split])
        filename = f"{split}.jsonl"
        payload = _jsonl_lines(rows)
        target = out / filename
        target.write_bytes(payload)
        size = target.stat().st_size
        info = ShardInfo(
            name=split,
            file=filename,
            sha256=sha256_bytes(payload),
            count=len(rows),
            bytes=size,
        )
        shards[split] = info
        shard_bytes += size
        item_count += len(rows)

    # Files that are part of the export but not split shards (e.g. a stats dump).
    for name in extra_files:
        path = out / name
        if path.exists():
            shards[name] = ShardInfo(
                name=name,
                file=name,
                sha256=sha256_file(path),
                count=0,
                bytes=path.stat().st_size,
            )

    digest = manifest_hash_from_shards({info.file: info.sha256 for info in shards.values()})
    manifest = ManifestInfo(
        manifest_hash=digest,
        path=out,
        shards=shards,
        item_count=item_count,
        shard_bytes=shard_bytes,
    )
    doc = {
        "format": "framelake-manifest/1",
        "manifest_hash": digest,
        "item_count": item_count,
        "shard_bytes": shard_bytes,
        "algorithm": "sha256(sorted('name:sha256'))",
        "shards": [info.as_dict() for info in manifest.shards.values()],
        "metadata": dict(metadata or {}),
    }
    (out / MANIFEST_NAME).write_text(
        json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


@dataclass(slots=True)
class VerifyResult:
    ok: bool
    expected: str
    computed: str | None
    item_count: int = 0
    problems: list[str] = field(default_factory=list)
    shards: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "expected_manifest_hash": self.expected,
            "computed_manifest_hash": self.computed,
            "item_count": self.item_count,
            "shards": self.shards,
            "problems": self.problems,
        }


def verify_export(
    manifest_dir: str | Path,
    expected_hash: str | None = None,
    ignore: Sequence[str] = (),
) -> VerifyResult:
    """Recompute the manifest hash from the files on disk.

    Tampering with a shard (or deleting/adding one) changes the recomputed hash,
    which is the only check a consumer needs before trusting the bytes.
    ``ignore`` names sidecar files (an export's ``export.json``) that legitimately
    live next to the shards without being part of the digest.
    """
    root = Path(manifest_dir)
    problems: list[str] = []
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists():
        return VerifyResult(
            ok=False, expected=expected_hash or "", computed=None, problems=["manifest.json missing"]
        )
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return VerifyResult(
            ok=False, expected=expected_hash or "", computed=None, problems=[f"bad manifest: {exc}"]
        )

    recorded = doc.get("manifest_hash") or ""
    expected = expected_hash or recorded
    if expected_hash and recorded and expected_hash != recorded:
        problems.append(f"recorded manifest_hash {recorded} != expected {expected_hash}")

    declared: dict[str, str] = {}
    for entry in doc.get("shards", []):
        declared[str(entry["file"])] = str(entry["sha256"])

    actual: dict[str, str] = {}
    for filename in sorted(declared):
        path = root / filename
        if not path.exists():
            problems.append(f"missing shard: {filename}")
            continue
        actual[filename] = sha256_file(path)

    ignored = set(ignore)
    extra = sorted(
        p.name
        for p in root.iterdir()
        if p.is_file() and p.name not in declared and p.name != MANIFEST_NAME and p.name not in ignored
    )
    for name in extra:
        problems.append(f"undeclared file in export: {name}")

    for filename, digest in declared.items():
        if filename in actual and actual[filename] != digest:
            problems.append(
                f"shard digest mismatch: {filename} (declared {digest[:12]}, actual {actual[filename][:12]})"
            )

    computed = manifest_hash_from_shards(actual) if actual else None
    item_count = 0
    shard_counts: dict[str, int] = {}
    for filename in declared:
        path = root / filename
        if not path.exists():
            continue
        count = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        shard_counts[filename] = count
        if filename.endswith(".jsonl"):
            item_count += count

    if computed is not None and declared and computed != recorded:
        problems.append("recomputed manifest_hash does not match manifest.json")

    return VerifyResult(
        ok=not problems,
        expected=expected,
        computed=computed,
        item_count=item_count,
        problems=problems,
        shards=shard_counts,
    )


def read_shard(manifest_dir: str | Path, split: str) -> list[dict[str, Any]]:
    path = Path(manifest_dir) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def iter_items(manifest_dir: str | Path) -> Iterable[dict[str, Any]]:
    for path in sorted(Path(manifest_dir).glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
