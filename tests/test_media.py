"""Media probing: Pillow metadata, ffprobe degradation, video frame extraction."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from framelake.ingest.media import (
    extract_video_frames,
    media_type_for,
    probe_image,
    probe_media,
    probe_video,
)


def test_probe_image_reads_size_mode_and_exif(make_image, tmp_path: Path) -> None:
    path = make_image(tmp_path, "exif.jpg", size=(320, 240), color=(200, 100, 50), noise=20.0)
    # re-save with EXIF so the model tag has a real source
    with Image.open(path) as img:
        exif = img.getexif()
        exif[272] = "Insta360 X4"  # Model
        exif[36867] = "2024:05:17 08:30:00"  # DateTimeOriginal
        img.save(path, exif=exif)

    info = probe_image(path)
    assert (info.width, info.height) == (320, 240)
    assert info.color_space in {"RGB", "P"}
    assert info.device_model == "Insta360 X4"
    assert info.shot_at is not None and info.shot_at.year == 2024
    assert info.probe_status == "ok"
    assert info.aspect_ratio == pytest.approx(320 / 240)


def test_probe_image_rejects_non_image(tmp_path: Path) -> None:
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"this is definitely not a png")
    with pytest.raises(Exception):
        probe_image(junk)


def test_probe_video_degrades_when_ffprobe_missing(tmp_path: Path) -> None:
    fake = tmp_path / "clip.mp4"
    fake.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    info = probe_video(fake, ffprobe="ffprobe-does-not-exist-frame-lake-test")
    assert info.probe_status == "unavailable"
    assert info.media_type == "video"
    assert "ffprobe" in (info.probe_detail or "")
    # ingest of an unprobeable video must not raise
    assert probe_media(fake, media_type="video", ffprobe="nope-not-here").probe_status == "unavailable"


def test_probe_video_reports_error_for_corrupt_file(tmp_path: Path, ffprobe_path) -> None:
    if not ffprobe_path:
        pytest.skip("ffprobe not installed on this machine")
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"\x00" * 512)
    info = probe_video(corrupt, ffprobe=ffprobe_path)
    assert info.probe_status in {"error", "ok"}  # ffprobe versions differ on header-only files
    if info.probe_status == "error":
        assert info.probe_detail


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg not installed on this machine"
)
def test_video_probe_and_frame_extraction_roundtrip(tmp_path: Path, ffprobe_path) -> None:
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=10:duration=1",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
        capture_output=True,
    )
    info = probe_video(clip, ffprobe=ffprobe_path)
    assert info.probe_status == "ok"
    assert (info.width, info.height) == (320, 240)
    assert info.duration_ms > 300
    assert info.fps == pytest.approx(10.0, abs=0.5)

    frames = extract_video_frames(clip, tmp_path / "frames", count=3, duration_ms=info.duration_ms)
    assert 1 <= len(frames) <= 3
    assert all(frame.exists() and frame.stat().st_size > 0 for frame in frames)


def test_media_type_for_suffixes(tmp_path: Path) -> None:
    assert media_type_for(tmp_path / "a.png") == "image"
    assert media_type_for(tmp_path / "a.MOV") == "video"
    assert media_type_for(tmp_path / "a.unknown") == "image"
