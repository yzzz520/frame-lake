"""FastAPI application factory.

``create_app`` is parameterised by engine/session-factory so tests can hand it a
SQLite-in-memory database and never touch the developer's real catalog.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, Request
from sqlalchemy.orm import Session, sessionmaker

from framelake import __version__
from framelake.config import Settings, get_settings
from framelake.db.session import create_all, get_engine, make_session_factory


def get_db(request: Request) -> Iterator[Session]:
    """Request-scoped session: commit on success, rollback on error."""
    factory: sessionmaker[Session] = request.app.state.session_factory
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_app(
    engine: Any | None = None,
    session_factory: sessionmaker[Session] | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    eng = engine or get_engine()
    create_all(eng)
    factory = session_factory or make_session_factory(eng)

    app = FastAPI(
        title="frame-lake",
        version=__version__,
        description=(
            "Multimodal training-data governance: content-addressed ingest, quality "
            "gate, near-duplicate grouping, leak-free splits, immutable versions, "
            "lineage and drift monitoring."
        ),
    )
    app.state.engine = eng
    app.state.session_factory = factory
    app.state.settings = cfg

    from framelake.api.routes import router

    app.include_router(router)

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    return app


def get_app() -> FastAPI:
    """Entry point used by ``uvicorn framelake.api.app:get_app --factory``."""
    return create_app(get_engine())
