"""Shared fixtures.

Every test runs against its own temporary workspace and an in-memory SQLite
database: no Docker, no Postgres, no network, no shared state between tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sqlalchemy.orm import Session, sessionmaker

from framelake.config import reset_settings_cache
from framelake.db.session import create_all, get_engine, make_session_factory

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point every settings-derived path at a per-test temporary directory."""
    workspace = tmp_path / "var"
    data = workspace / "data"
    workspace.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("FRAMELAKE_WORKSPACE_DIR", str(workspace))
    monkeypatch.setenv("FRAMELAKE_DATA_DIR", str(data))
    monkeypatch.setenv("FRAMELAKE_DATABASE_URL", "sqlite://")
    monkeypatch.setenv("FRAMELAKE_FFPROBE_PATH", "ffprobe")
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture()
def engine():
    engine = get_engine("sqlite://")
    create_all(engine)
    return engine


@pytest.fixture()
def session_factory(engine) -> sessionmaker[Session]:
    return make_session_factory(engine)


@pytest.fixture()
def session(session_factory: sessionmaker[Session]) -> Session:
    session = session_factory()
    try:
        yield session
        session.commit()
    finally:
        session.close()


@pytest.fixture()
def client(engine):
    from fastapi.testclient import TestClient

    from framelake.api.app import create_app

    app = create_app(engine=engine)
    with TestClient(app) as test_client:
        yield test_client


def _write_image(
    path: Path,
    seed: int = 0,
    size: tuple[int, int] = (384, 288),
    color: tuple[int, int, int] = (120, 140, 160),
    noise: float = 0.0,
    blur: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    width, height = size
    base = np.zeros((height, width, 3), dtype=np.float64)
    base[:, :, 0] = color[0]
    base[:, :, 1] = color[1]
    base[:, :, 2] = color[2]
    if noise:
        base += rng.normal(0, noise, size=base.shape)
    arr = np.clip(base, 0, 255)
    image = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if blur:
        from framelake.synth import _box_blur

        image = Image.fromarray(
            np.clip(_box_blur(np.asarray(image, dtype=np.float64), blur), 0, 255).astype(np.uint8)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


@pytest.fixture()
def make_image():
    """Factory fixture: ``make_image(name, seed=..., color=..., noise=...)``."""

    def _factory(
        tmp_path: Path,
        name: str,
        seed: int = 0,
        size: tuple[int, int] = (384, 288),
        color: tuple[int, int, int] = (120, 140, 160),
        noise: float = 0.0,
        blur: int = 0,
    ) -> Path:
        return _write_image(tmp_path / name, seed=seed, size=size, color=color, noise=noise, blur=blur)

    return _factory


@pytest.fixture()
def ffprobe_path() -> str | None:
    import shutil

    return shutil.which("ffprobe")


def pytest_report_header(config) -> str:  # pragma: no cover - cosmetic
    return f"frame-lake tests: python {sys.version.split()[0]}"
