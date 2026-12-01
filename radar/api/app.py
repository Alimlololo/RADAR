"""FastAPI application.

Run:   uvicorn radar.api.app:app --reload
Docs:  http://127.0.0.1:8000/docs

Phase 1 endpoints: GET /health, GET /messages.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException

from radar import __version__
from radar.api.schemas import HealthOut, MessageOut, MessagesPage
from radar.config import get_db_path
from radar.db import Message, make_engine, make_session_factory

Label = Literal["SUSPICIOUS_RECRUITMENT", "LEGITIMATE_JOB", "OTHER"]
Language = Literal["ru", "kk", "mixed"]
SourceType = Literal["news", "job_site", "telegram_public", "synthetic", "citizen_report"]


def create_app(db_path: Path | None = None) -> FastAPI:
    """Build the app. Tests pass their own temporary database path."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = make_engine(db_path or get_db_path())
        app.state.session_factory = make_session_factory(engine)
        yield
        engine.dispose()

    app = FastAPI(
        title="Radar API",
        version=__version__,
        description=(
            "Research prototype: detecting money-mule recruitment posts. "
            "All texts are anonymized at ingest. Endpoints under /sim/* (later phases) are "
            "SIMULATED mock integrations and are not connected to any real system."
        ),
        lifespan=lifespan,
    )

    def get_session(request: Request):
        session = request.app.state.session_factory()
        try:
            yield session
        finally:
            session.close()

    # ---------- structured errors: always {"error": {"code", "message", ...}}

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        details = [
            {"field": ".".join(str(p) for p in e["loc"]), "problem": e["msg"]}
            for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "validation_error", "message": "Invalid request",
                               "details": details}},
        )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": f"http_{exc.status_code}", "message": str(exc.detail)}},
        )

    # ---------- endpoints

    @app.get("/health", response_model=HealthOut)
    def health(session: Session = Depends(get_session)):
        session.execute(text("SELECT 1"))  # fails loudly if the database is unreachable
        count = session.scalar(select(func.count()).select_from(Message))
        return HealthOut(status="ok", version=__version__, database="ok", messages=count)

    @app.get("/messages", response_model=MessagesPage)
    def list_messages(
        page: int = Query(1, ge=1),
        page_size: int = Query(20, ge=1, le=100),
        label: Label | None = None,
        final_label: Label | None = None,
        language: Language | None = None,
        source_type: SourceType | None = None,
        is_synthetic: bool | None = None,
        dataset_version: str | None = Query(None, max_length=32),
        session: Session = Depends(get_session),
    ):
        query = select(Message)
        filters = {
            Message.label: label,
            Message.final_label: final_label,
            Message.language: language,
            Message.source_type: source_type,
            Message.is_synthetic: is_synthetic,
            Message.dataset_version: dataset_version,
        }
        for column, value in filters.items():
            if value is not None:
                query = query.where(column == value)

        total = session.scalar(select(func.count()).select_from(query.subquery()))
        rows = session.scalars(
            query.order_by(Message.id).offset((page - 1) * page_size).limit(page_size)
        ).all()
        return MessagesPage(
            items=[MessageOut.model_validate(r) for r in rows],
            total=total,
            page=page,
            page_size=page_size,
        )

    return app


app = create_app()
