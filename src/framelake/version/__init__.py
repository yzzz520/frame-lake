"""Immutable dataset versions: manifest shards, digest pinning, freezing."""

from framelake.version.freeze import (
    FreezeResult,
    ensure_dataset,
    freeze_version,
    next_semver,
    version_items,
)
from framelake.version.manifest import (
    MANIFEST_NAME,
    ManifestInfo,
    ShardInfo,
    VerifyResult,
    iter_items,
    manifest_hash_from_shards,
    read_shard,
    sha256_bytes,
    sha256_file,
    verify_export,
    write_manifest,
)

__all__ = [
    "MANIFEST_NAME",
    "ManifestInfo",
    "ShardInfo",
    "VerifyResult",
    "write_manifest",
    "verify_export",
    "read_shard",
    "iter_items",
    "manifest_hash_from_shards",
    "sha256_bytes",
    "sha256_file",
    "FreezeResult",
    "freeze_version",
    "next_semver",
    "ensure_dataset",
    "version_items",
]
