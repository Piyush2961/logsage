"""FastAPI app: ``POST /triage``, ``POST /feedback``, ``GET /incidents`` and history reads.

Run with ``logsage serve`` (or ``uvicorn logsage.api:create_app --factory``).
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import anthropic
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pymongo.errors import PyMongoError

from logsage import __version__
from logsage.config import Settings, get_settings
from logsage.llm.triage import TriageError
from logsage.models import (
    Category,
    Feedback,
    FeedbackResponse,
    Incident,
    TriageRecord,
    TriageRequest,
)
from logsage.service import KnowledgeBaseUnavailableError, LogSageService, RunNotFoundError

log = logging.getLogger("logsage.api")

MEMORY_URL = "memory"


def get_service(request: Request) -> LogSageService:
    svc: LogSageService = request.app.state.service
    return svc


Svc = Annotated[LogSageService, Depends(get_service)]
Bearer = Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]


async def build_service(settings: Settings) -> LogSageService:
    """Wire the real dependencies. A missing embedder disables retrieval but not triage."""
    from logsage.embeddings.onnx_embedder import EmbedderNotFoundError, load_embedder
    from logsage.llm.client import ClaudeClient
    from logsage.llm.triage import TriageService
    from logsage.retrieval.hybrid import HybridRetriever
    from logsage.retrieval.vector_store import IncidentStore
    from logsage.storage.mongo import MongoRepository
    from logsage.storage.repository import InMemoryRepository, Repository

    retriever: HybridRetriever | None
    try:
        store = IncidentStore.from_settings(settings, load_embedder(settings))
        retriever = HybridRetriever(store, rrf_k=settings.rrf_k)
    except EmbedderNotFoundError as exc:
        log.warning("retrieval disabled: %s", exc)
        retriever = None

    repo: Repository
    if settings.mongo_url == MEMORY_URL:
        repo = InMemoryRepository()
    else:
        mongo = MongoRepository.from_settings(settings)
        try:
            await mongo.ensure_indexes()
        except PyMongoError as exc:
            log.warning("MongoDB unavailable at startup (%s); history calls will fail", exc)
        repo = mongo

    triage = TriageService(settings, llm=ClaudeClient(settings), retriever=retriever)
    return LogSageService(triage=triage, repo=repo, retriever=retriever)


def create_app(service: LogSageService | None = None, settings: Settings | None = None) -> FastAPI:
    """App factory. Tests pass a ready ``service``; otherwise it is built at startup."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned = service is None
        app.state.service = service if service is not None else await build_service(settings)
        try:
            yield
        finally:
            if owned:
                await app.state.service.repo.close()

    app = FastAPI(title="LogSage", version=__version__, lifespan=lifespan)

    def authorize(creds: Bearer) -> None:
        token = settings.api_token
        if token is None:
            return
        if creds is None or not secrets.compare_digest(
            creds.credentials.encode(), token.get_secret_value().encode()
        ):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "missing or invalid bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    auth = [Depends(authorize)]

    # -- error mapping ------------------------------------------------------------------------

    def _error(code: int, message: str) -> JSONResponse:
        return JSONResponse(status_code=code, content={"detail": message})

    @app.exception_handler(TriageError)
    async def _triage_error(_: Request, exc: TriageError) -> JSONResponse:
        return _error(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc))

    @app.exception_handler(RunNotFoundError)
    async def _run_not_found(_: Request, exc: RunNotFoundError) -> JSONResponse:
        return _error(status.HTTP_404_NOT_FOUND, f"run {exc.args[0]!r} has not been triaged")

    @app.exception_handler(KnowledgeBaseUnavailableError)
    async def _kb_unavailable(_: Request, exc: KnowledgeBaseUnavailableError) -> JSONResponse:
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc))

    @app.exception_handler(PyMongoError)
    async def _mongo_error(_: Request, exc: PyMongoError) -> JSONResponse:
        log.error("MongoDB error: %s", exc)
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "triage history store is unavailable")

    @app.exception_handler(anthropic.AnthropicError)
    async def _llm_error(_: Request, exc: anthropic.AnthropicError) -> JSONResponse:
        log.error("Anthropic error: %s", exc)
        if isinstance(exc, anthropic.APIStatusError | anthropic.APIConnectionError):
            return _error(status.HTTP_502_BAD_GATEWAY, "the Claude API request failed")
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, "the Claude API is not configured")

    # -- routes -------------------------------------------------------------------------------

    @app.get("/health")
    async def health(svc: Svc) -> dict[str, Any]:
        try:
            await svc.repo.ping()
            storage = "ok"
        except PyMongoError as exc:
            storage = f"error: {type(exc).__name__}"
        incidents = svc.retriever.store.count() if svc.retriever else None
        return {"status": "ok", "version": __version__, "storage": storage, "incidents": incidents}

    @app.post("/triage", dependencies=auth)
    async def triage(body: TriageRequest, svc: Svc) -> TriageRecord:
        return await svc.triage(body)

    @app.get("/triage", dependencies=auth)
    async def recent(
        svc: Svc,
        since_hours: Annotated[float, Query(gt=0, le=24 * 365)] = 24,
        limit: Annotated[int, Query(gt=0, le=500)] = 50,
    ) -> list[TriageRecord]:
        return await svc.recent(since_hours=since_hours, limit=limit)

    @app.get("/triage/{run_id}", dependencies=auth)
    async def latest(run_id: str, svc: Svc) -> TriageRecord:
        record = await svc.latest(run_id)
        if record is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"run {run_id!r} has not been triaged")
        return record

    @app.post("/feedback", status_code=status.HTTP_201_CREATED, dependencies=auth)
    async def feedback(body: Feedback, svc: Svc) -> FeedbackResponse:
        return await svc.record_feedback(body)

    @app.get("/incidents", dependencies=auth)
    async def incidents(
        svc: Svc,
        category: Category | None = None,
        limit: Annotated[int, Query(gt=0, le=1000)] = 100,
    ) -> list[Incident]:
        found = svc.incidents()
        if category is not None:
            found = [i for i in found if i.category == category]
        return found[:limit]

    return app
