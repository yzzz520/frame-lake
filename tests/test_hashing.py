"""Content-addressed ingest: streaming hash and idempotency."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from framelake.ingest.hashing import hash_bytes, hash_file, hash_file_with_size, hamming_distance
from framelake.ingest.scanner import ingest_file


def test_hash_file_matches_hashlib_on_multichunk_file(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 8192  # 2 MiB → several chunks
    path = tmp_path / "blob.bin"
    path.write_bytes(payload)

    assert hash_file(path, chunk_size=1024) == hashlib.sha256(payload).hexdigest()
    digest, size = hash_file_with_size(path, chunk_size=4096)
    assert digest == hashlib.sha256(payload).hexdigest()
    assert size == len(payload)


def test_hash_bytes_and_hamming_distance() -> None:
    assert hash_bytes(b"frame-lake") == hashlib.sha256(b"frame-lake").hexdigest()
    assert hamming_distance("0000000000000000", "0000000000000000") == 0
    assert hamming_distance("0000000000000000", "ffffffffffffffff") == 64
    assert hamming_distance("000000000000000f", "0000000000000000") == 4
    with pytest.raises(ValueError):
        hamming_distance("0" * 20, "0" * 20)


def test_ingest_is_idempotent_on_content(session, make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "a.png", color=(90, 120, 200), noise=30.0)

    first = ingest_file(session, path)
    second = ingest_file(session, path)
    copied = tmp_path / "copy-of-a.png"
    copied.write_bytes(path.read_bytes())
    third = ingest_file(session, copied)

    assert first.status == "inserted"
    assert first.frames == 1
    assert second.status == "duplicate" and second.asset_id == first.asset_id
    assert third.status == "duplicate" and third.asset_id == first.asset_id

    from sqlalchemy import func, select

    from framelake.db.models import Asset, Frame

    assert session.execute(select(func.count(Asset.id))).scalar() == 1
    assert session.execute(select(func.count(Frame.id))).scalar() == 1


def test_ingest_records_probe_metadata(session, make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "meta.png", size=(300, 200), color=(10, 200, 30), noise=10.0)
    result = ingest_file(session, path)
    assert result.status == "inserted"

    from framelake.db.models import Asset

    asset = session.get(Asset, result.asset_id)
    assert asset is not None
    assert asset.meta is not None
    assert (asset.meta.width, asset.meta.height) == (300, 200)
    assert asset.meta.probe_status == "ok"
    assert asset.bytes == path.stat().st_size
    frame = asset.frames[0]
    assert frame.path == str(path.resolve())
    assert frame.sha256 == asset.sha256
