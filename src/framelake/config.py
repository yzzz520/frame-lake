"""Runtime configuration.

All settings come from environment variables (prefix ``FRAMELAKE_``) or a ``.env``
file at the repository root.  Nothing here touches the network or the filesystem
at import time, so importing this module is safe from tests.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Platform settings.

    The database URL defaults to SQLite so that the whole test-suite and the
    ``demo`` command run without Docker/Postgres.  Postgres/MinIO are only used by
    ``docker compose --profile full`` deployments; the SQLAlchemy models are
    dialect-portable (no PG-only column types, no ``ARRAY``/``JSONB``), so the
    same metadata runs on both backends.
    """

    model_config = SettingsConfigDict(
        env_prefix="FRAMELAKE_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- storage -----------------------------------------------------------
    database_url: str = "sqlite:///./framelake.db"
    workspace_dir: Path = Field(default=REPO_ROOT / "var")
    data_dir: Path = Field(default=REPO_ROOT / "var" / "data")

    # ---- ingest ------------------------------------------------------------
    # ffprobe is optional; when missing, video probing degrades to
    # probe_status="unavailable" instead of raising.
    ffprobe_path: str = "ffprobe"
    ffmpeg_path: str = "ffmpeg"
    probe_timeout_s: float = 20.0
    hash_chunk_bytes: int = 1 << 20

    # ---- quality gate ------------------------------------------------------
    min_side_px: int = 256
    min_aspect: float = 0.4
    max_aspect: float = 2.5
    blur_var_floor: float = 18.0
    clip_hi_ratio_max: float = 0.22
    clip_lo_ratio_max: float = 0.45
    mean_dev_max: float = 0.34
    dead_frame_ratio: float = 0.985
    quality_pass_score: float = 0.55

    # ---- dedup -------------------------------------------------------------
    # Calibrated on this repo's synthetic corpus: true near-duplicates land at
    # Hamming <= 8, unrelated frames at >= 20 (see docs/benchmark.md).
    phash_hamming_threshold: int = 8
    # Second signal: cosine over the 64-dim low-frequency DCT descriptor. Frames
    # join a group when hamming <= threshold OR cosine >= this value.
    descriptor_cosine_threshold: float = 0.995
    descriptor_enabled: bool = True

    # ---- split -------------------------------------------------------------
    split_seed: int = 20240517
    split_ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1}
    )

    # ---- drift -------------------------------------------------------------
    drift_min_samples: int = 30
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    ks_warn: float = 0.05
    ks_alert: float = 0.10
    js_warn: float = 0.05
    js_alert: float = 0.10

    # ---- api ---------------------------------------------------------------
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    @field_validator("workspace_dir", "data_dir", mode="before")
    @classmethod
    def _expand_path(cls, value: object) -> object:
        if isinstance(value, str):
            return Path(os.path.expandvars(os.path.expanduser(value))).resolve()
        return value

    # -- helpers ------------------------------------------------------------
    def ensure_dirs(self) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @property
    def versions_dir(self) -> Path:
        return self.workspace_dir / "versions"

    @property
    def manifests_dir(self) -> Path:
        return self.workspace_dir / "manifests"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Used by tests that patch environment variables between cases."""
    get_settings.cache_clear()
