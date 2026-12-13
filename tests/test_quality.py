"""Quality scorers and the gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from framelake.config import get_settings
from framelake.quality.gate import bucket_for, decide, run_quality_gate
from framelake.quality.scorers import (
    convolve3x3,
    dead_frame_ratio,
    exposure_stats,
    laplacian_variance,
    score_frame,
    score_path,
)


def _textured(size: tuple[int, int] = (256, 192), seed: int = 3) -> np.ndarray:
    """High-frequency grayscale texture: sharp by construction."""
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(128, 45, size=(size[1], size[0])), 0, 255)


def test_convolve3x3_matches_manual_laplacian() -> None:
    image = np.zeros((5, 5), dtype=np.float64)
    image[2, 2] = 10.0
    response = convolve3x3(image, np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]))
    # centre pixel sees -4 * 10, its 4 neighbours see +10 each
    assert response[1, 1] == pytest.approx(-40.0)
    assert response[2, 1] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        convolve3x3(np.zeros((2, 2)), np.ones((3, 3)))


def test_blur_lowers_laplacian_variance() -> None:
    from framelake.synth import _box_blur

    sharp = _textured()
    blurred = _box_blur(np.stack([sharp] * 3, axis=2), radius=4)[:, :, 0]
    assert laplacian_variance(sharp) > laplacian_variance(blurred) * 5


def test_exposure_stats_detects_clipping() -> None:
    over = np.full((64, 64), 255.0)
    stats = exposure_stats(over)
    assert stats["clip_hi_ratio"] == pytest.approx(1.0)
    assert stats["mean_dev"] == pytest.approx(1.0)

    mid = np.full((64, 64), 127.5)
    stats_mid = exposure_stats(mid)
    assert stats_mid["clip_hi_ratio"] == 0.0
    assert stats_mid["mean_dev"] < 0.01


def test_dead_frame_ratio_flags_black_and_white() -> None:
    black = dead_frame_ratio(np.zeros((32, 32)))
    assert black["black_ratio"] == 1.0
    white = dead_frame_ratio(np.full((32, 32), 255.0))
    assert white["white_ratio"] == 1.0


def test_sharp_textured_frame_passes(tmp_path: Path, make_image) -> None:
    path = make_image(tmp_path, "sharp.png", size=(384, 288), color=(130, 140, 150), noise=60.0)
    scored = score_path(path)
    assert scored.score > 0.6
    assert scored.hard_fail is False
    assert scored.reasons == []


def test_blurry_frame_is_flagged() -> None:
    flat = np.full((192, 256), 128.0) + np.linspace(0, 1, 256)[None, :]
    scored = score_frame(flat)
    assert any(reason.startswith("blurry") for reason in scored.reasons)
    assert scored.score < 0.75


def test_black_frame_hard_fails_and_is_rejected() -> None:
    scored = score_frame(np.zeros((192, 256)))
    assert scored.hard_fail is True
    decision = decide(scored)
    assert decision.verdict == "reject"
    assert any(reason.startswith("all_black") for reason in decision.reasons)


def test_overexposed_frame_records_reason() -> None:
    rng = np.random.default_rng(0)
    over = np.clip(rng.normal(254, 1.0, size=(192, 256)), 0, 255)
    scored = score_frame(over)
    assert any(reason.startswith("overexposed") or reason.startswith("all_white") for reason in scored.reasons)


def test_low_resolution_is_a_hard_failure() -> None:
    tiny = _textured(size=(96, 72))
    scored = score_frame(tiny)
    assert scored.hard_fail
    assert any(reason.startswith("low_resolution") for reason in scored.reasons)


def test_aspect_ratio_guard() -> None:
    wide = _textured(size=(1200, 200))  # 6:1 pano strip
    scored = score_frame(wide)
    assert any(reason.startswith("aspect_abnormal") for reason in scored.reasons)
    assert scored.hard_fail


def test_bucket_boundaries() -> None:
    assert bucket_for(0.95) == "A"
    assert bucket_for(0.70) == "B"
    assert bucket_for(0.55) == "C"
    assert bucket_for(0.10) == "D"


def test_gate_persists_reports_and_buckets(session, tmp_path: Path, make_image) -> None:
    from framelake.ingest.scanner import ingest_file

    make_image(tmp_path, "good.png", color=(120, 130, 140), noise=60.0)
    make_image(tmp_path, "bad.png", color=(0, 0, 0), noise=0.0)
    for name in ("good.png", "bad.png"):
        ingest_file(session, tmp_path / name)

    summary = run_quality_gate(session)
    assert summary.evaluated == 2
    assert summary.passed == 1 and summary.rejected == 1
    assert summary.reason_counts.get("all_black") == 1

    from sqlalchemy import select

    from framelake.db.models import QualityReport

    reports = list(session.execute(select(QualityReport)).scalars())
    assert len(reports) == 2
    assert {r.gate for r in reports} == {"pass", "reject"}
    assert all(0.0 <= r.score <= 1.0 for r in reports)
    assert get_settings().quality_pass_score == pytest.approx(0.55)
