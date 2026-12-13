"""Streaming content hashing.

The digest of the bytes *is* the identity of an asset, so this module is the
foundation of ingest idempotency: the same file dropped twice yields the same
SHA-256 and therefore one row in ``asset``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import BinaryIO

DEFAULT_CHUNK = 1 << 20  # 1 MiB


def hash_stream(stream: BinaryIO, chunk_size: int = DEFAULT_CHUNK) -> tuple[str, int]:
    """Hash an open binary stream.  Returns ``(hex_digest, byte_count)``."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
        total += len(chunk)
    return digest.hexdigest(), total


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: str | os.PathLike[str], chunk_size: int = DEFAULT_CHUNK) -> str:
    """Streaming SHA-256 of a file.  Never loads the whole file into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def hash_file_with_size(
    path: str | os.PathLike[str], chunk_size: int = DEFAULT_CHUNK
) -> tuple[str, int]:
    with open(path, "rb") as fh:
        return hash_stream(fh, chunk_size)


def hamming_distance(a_hex: str, b_hex: str) -> int:
    """Bit distance between two 16-hex-character (64-bit) hashes."""
    length = max(len(a_hex), len(b_hex))
    if length > 16:
        raise ValueError("hashes longer than 64 bits are not supported")
    return (int(a_hex, 16) ^ int(b_hex, 16)).bit_count()


def file_size(path: str | os.PathLike[str]) -> int:
    return Path(path).stat().st_size
