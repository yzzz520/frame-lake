"""Incremental scanning: the watermark must skip already-seen files."""

from __future__ import annotations

import os
import time
from pathlib import Path

from framelake.ingest.scanner import db_watermark, ingest_directory, scan_directory


def test_scan_counts_supported_and_ignores_others(tmp_path: Path, make_image) -> None:
    root = tmp_path / "src"
    make_image(root, "one.png", color=(10, 20, 30), noise=15.0)
    make_image(root, "two.jpg", color=(200, 20, 30), noise=15.0)
    (root / "notes.txt").write_text("not media")

    # mtimes in a temp dir can be "now", which is > 0 → everything is new
    result = scan_directory(root, since_mtime_ns=0)
    assert result.new_count == 2
    assert result.unsupported == 1
    assert result.watermark_after > 0
    assert {f.media_type for f in result.files} == {"image"}


def test_scan_watermark_skips_old_files(tmp_path: Path, make_image) -> None:
    root = tmp_path / "src"
    make_image(root, "old.png", color=(10, 20, 30), noise=15.0)
    first = scan_directory(root, since_mtime_ns=0)
    assert first.new_count == 1

    second = scan_directory(root, since_mtime_ns=first.watermark_after)
    assert second.new_count == 0
    assert second.skipped_by_watermark == 1


def test_scan_detects_byte_identical_duplicates_in_one_pass(tmp_path: Path, make_image) -> None:
    root = tmp_path / "src"
    path = make_image(root, "dup-a.png", color=(40, 60, 80), noise=25.0)
    (root / "dup-b.png").write_bytes(path.read_bytes())

    result = scan_directory(root, since_mtime_ns=0)
    assert result.new_count == 2  # both are reported…
    assert result.duplicates_in_scan == 1  # …but the second is flagged as a content duplicate


def test_ingest_directory_is_incremental(session, tmp_path: Path, make_image) -> None:
    root = tmp_path / "src"
    make_image(root, "a.png", color=(10, 20, 30), noise=15.0)
    make_image(root, "b.png", color=(180, 120, 30), noise=15.0)

    first = ingest_directory(session, root)
    assert first.inserted == 2 and first.duplicates == 0
    watermark = db_watermark(session)
    assert watermark > 0

    # touch a new file with a strictly newer mtime; the old two must be skipped
    time.sleep(0.01)
    new_path = make_image(root, "c.png", color=(30, 200, 200), noise=15.0)
    stat = new_path.stat()
    os.utime(new_path, ns=(stat.st_atime_ns, max(watermark + 1, stat.st_mtime_ns)))

    second = ingest_directory(session, root)
    assert second.scanned == 1
    assert second.inserted == 1
    assert second.watermark_before == watermark
    assert second.watermark_after >= watermark
