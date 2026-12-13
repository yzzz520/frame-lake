"""Engine/session helpers.

SQLite (tests, ``demo``) and PostgreSQL (compose) are both first-class:

* ``sqlite://`` URLs get ``check_same_thread=False`` and, for ``:memory:``, a
  ``StaticPool`` so every session in the process sees the same in-memory schema;
* foreign keys are switched on for file-backed SQLite (SQLite defaults to OFF);
* ``postgresql+psycopg://`` URLs pass through untouched.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from framelake.db.models import Base

_DEFAULT_URL = "sqlite://"


def _is_sqlite(url: str) -> bool:
    return url.startswith("sqlite")


def _is_memory_sqlite(url: str) -> bool:
    return _is_sqlite(url) and (":memory:" in url or url.rstrip("/") == "sqlite:")


def _normalize(url: str) -> str:
    """``postgresql://`` → ``postgresql+psycopg://`` so psycopg 3 is used."""
    if url.startswith("postgresql+"):
        return url
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    return url


def get_engine(url: str | None = None, **kwargs: Any) -> Engine:
    from framelake.config import get_settings

    raw = url or get_settings().database_url
    url_norm = _normalize(raw)

    if _is_sqlite(url_norm):
        if not _is_memory_sqlite(url_norm):
            # sqlite:///rel/path.db or sqlite:////abs/path.db — create the parent
            # directory so a fresh clone can run the demo without `mkdir var`.
            raw_path = url_norm.split("sqlite:///", 1)[-1]
            db_path = Path(raw_path)
            if db_path.parent and str(db_path.parent) not in ("", "."):
                db_path.parent.mkdir(parents=True, exist_ok=True)
        kwargs.setdefault("connect_args", {"check_same_thread": False})
        if _is_memory_sqlite(url_norm):
            kwargs.setdefault("poolclass", StaticPool)
        engine = create_engine(url_norm, future=True, **kwargs)

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - driver hook
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return engine

    kwargs.setdefault("pool_pre_ping", True)
    return create_engine(url_norm, future=True, **kwargs)


def make_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    engine = engine or get_engine()
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


def create_all(engine: Engine | None = None) -> Engine:
    engine = engine or get_engine()
    Base.metadata.create_all(engine)
    return engine


def get_session(factory: sessionmaker[Session] | None = None) -> Session:
    """Return a new session bound to ``factory`` (default: settings DB)."""
    return (factory or make_session_factory())()


@contextlib.contextmanager
def session_scope(factory: sessionmaker[Session] | None = None) -> Iterator[Session]:
    """Transactional scope: commit on success, rollback on exception."""
    session = get_session(factory)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def ping(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
