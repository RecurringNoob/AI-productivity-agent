"""
src/api/main.py — FastAPI application with lifespan injection.

Design Document Reference: Section 10 (API Contract), Phase 5 (Observability)

Routes:
  GET  /health                       → liveness probe
  GET  /metrics                      → pending/expired/event counts (Phase 5)
  POST /agent/run                    → supervisor dispatch + AgentLog write
  POST /agent/confirm/{action_id}    → HITL confirm / cancel
  GET  /agent/pending                → list REQUIRES_REVIEW actions

Lifespan (Design Doc §10 / Phase 5):
  Startup:
    1. configure_logging()           — activate structured JSON logging
    2. create tables (dev/test)      — production uses `alembic upgrade head`
    3. build adapters + agents       — inject into app.state
    4. expire_stale() on startup     — clean up leftover pending actions
    5. asyncio.create_task(...)      — start background HITL expiry loop

  Shutdown:
    1. cancel expiry_task            — graceful asyncio.CancelledError
    2. dispose async engine          — close DB connection pool

Middleware:
  request_logger_middleware — measures latency per request, emits a structured
  log line, and sets X-Process-Time-Ms response header.

AgentLog (Phase 5):
  Written by /agent/run after every successful dispatch. Non-fatal: a DB write
  failure is logged as a warning but does not fail the response.
"""
from __future__ import annotations

import asyncio
import os
import re
import secrets
import time
import uuid as _uuid
from contextlib import asynccontextmanager
from datetime import timezone

import structlog
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select

import src.db as db_module
from src.agents.contest import ContestAgent
from src.agents.email import EmailAgent
from src.api.schemas import (
    ConfirmRequest,
    ConfirmResponse,
    ErrorResponse,
    MetricsResponse,
    PendingActionItem,
    PendingListResponse,
    RunRequest,
    RunResponse,
)
from src.db import AgentLog, Event, PendingAction, get_async_session
from src.hitl import (
    ActionConflict,
    ActionExpired,
    ActionNotFound,
    ActionNotPending,
    HITLManager,
)
from src.llm_client import LLMNotConfigured, get_llm
from src.logger import configure_logging
from src.supervisor import dispatch
from src.tasks import expire_stale_loop
from src.tools.calendar import SQLiteCalendarAdapter
from src.tools.contests import AggregatingContestProvider, CodeforcesProvider, LeetCodeProvider
from src.tools.email import StubEmailAdapter

log = structlog.get_logger(__name__)

HITL_EXPIRY_CHECK_SECONDS: int = int(os.getenv("HITL_EXPIRY_CHECK_SECONDS", "300"))


# ==============================================================================
# Lifespan
# ==============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup / shutdown.

    All adapters, agents, and the LLM are built once and stored on app.state.
    Route handlers read from app.state — no singletons, no global mutable state.
    """
    # ── Startup ────────────────────────────────────────────────────────────────

    # 1. Activate structured JSON logging (Phase 5)
    configure_logging(log_level=os.getenv("LOG_LEVEL", "INFO"))
    log.info("startup_begin")

    # 2. Ensure tables exist (production: run `alembic upgrade head` before deploying)
    async with db_module.async_engine.begin() as conn:
        from sqlmodel import SQLModel
        await conn.run_sync(SQLModel.metadata.create_all)

    # 3. Build adapters
    calendar_adapter = SQLiteCalendarAdapter()
    email_adapter    = StubEmailAdapter()        # swap with GmailEmailAdapter in prod

    contest_provider = AggregatingContestProvider([
        CodeforcesProvider(),
        LeetCodeProvider(),
    ])

    hitl_manager = HITLManager(
        calendar_adapter=calendar_adapter,
        email_adapter=email_adapter,
    )

    # 4. Expire stale HITL actions from previous server runs (Design Doc §9.5)
    expired = await hitl_manager.expire_stale()
    if expired:
        log.info("startup_hitl_expired_stale", count=expired)

    # 5. Build LLM — non-fatal if GOOGLE_API_KEY is missing in dev environments
    try:
        llm = get_llm()
    except RuntimeError as exc:
        log.warning("startup_llm_unavailable", error=str(exc))
        llm = None

    # 6. Build agents
    contest_agent = ContestAgent(
        contest_provider=contest_provider,
        calendar_adapter=calendar_adapter,
        hitl_manager=hitl_manager,
        llm=llm,
    )
    email_agent = EmailAgent(
        email_adapter=email_adapter,
        calendar_adapter=calendar_adapter,
        hitl_manager=hitl_manager,
        llm=llm,
    )

    # 7. Inject into app.state
    app.state.calendar_adapter = calendar_adapter
    app.state.email_adapter    = email_adapter
    app.state.hitl_manager     = hitl_manager
    app.state.contest_agent    = contest_agent
    app.state.email_agent      = email_agent
    app.state.llm              = llm

    # 8. Start background HITL expiry task (Phase 5, Design Doc §9.5)
    app.state.expiry_task = asyncio.create_task(
        expire_stale_loop(hitl_manager, interval_seconds=HITL_EXPIRY_CHECK_SECONDS)
    )

    log.info("startup_complete")
    yield  # ← server is running here

    # ── Shutdown ───────────────────────────────────────────────────────────────
    log.info("shutdown_begin")

    # Cancel the background task cleanly
    if task := getattr(app.state, "expiry_task", None):
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    await db_module.async_engine.dispose()
    log.info("shutdown_complete")


# ==============================================================================
# Application
# ==============================================================================


app = FastAPI(
    title="AI Productivity Agent",
    description=(
        "Agentic backend for contest scheduling and email triage. The model proposes, "
        "deterministic code validates, and a human approves anything risky."
    ),
    version="3.1.0",
    lifespan=lifespan,
    openapi_tags=[
        {
            "name": "Agent",
            "description": "Send a natural-language request; the supervisor routes it to the "
                           "contest or email agent.",
        },
        {
            "name": "HITL",
            "description": "Human-in-the-loop. Risky actions wait here until you approve or "
                           "cancel them; approval re-checks the calendar.",
        },
        {"name": "Ops", "description": "Liveness and operational metrics."},
    ],
)


def cors_settings() -> dict:
    """
    CORS policy. Local dev origins by default; set CORS_ORIGINS (comma-separated) to change.

    Credentials are never allowed: the API uses a header key, not cookies, and combining a
    wildcard origin with credentials lets any website make authenticated browser calls.
    """
    raw = os.getenv("CORS_ORIGINS", "")
    origins = [o.strip() for o in raw.split(",") if o.strip()] or [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    return {
        "allow_origins": origins,
        "allow_credentials": False,
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "X-API-Key", "X-Request-ID"],
        "expose_headers": ["X-Request-ID", "X-Process-Time-Ms"],
    }


app.add_middleware(CORSMiddleware, **cors_settings())


# ==============================================================================
# Authentication (optional)
# ==============================================================================


async def require_api_key(
    x_api_key: str | None = Header(
        default=None, description="Required only when the server sets `API_KEY`."
    ),
) -> None:
    """
    If API_KEY is set, every protected route must send a matching ``X-API-Key`` header.
    Unset = open (local development). Read per request so rotating the key needs no code change.
    """
    expected = os.getenv("API_KEY")
    if not expected:
        return
    # Compare as bytes, in constant time (compare_digest rejects non-ASCII str).
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )


protected = [Depends(require_api_key)]

# ==============================================================================
# Middleware — per-request latency logging (Phase 5)
# ==============================================================================


_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@app.middleware("http")
async def request_logger_middleware(request: Request, call_next):
    """
    Per-request correlation id + latency.

    * Honors an inbound ``X-Request-ID`` only if it is a short, safe token (log-injection
      guard); otherwise generates one. It is bound into every log line for the request,
      echoed in the response header, and quoted in 500 responses so a user's report can be
      matched to server logs.
    * Emits one structured line: method, path, status, duration_ms.
    """
    inbound = request.headers.get("x-request-id", "")
    request_id = inbound if _REQUEST_ID_RE.match(inbound) else _uuid.uuid4().hex
    request.state.request_id = request_id
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)

    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = int((time.perf_counter() - start) * 1000)

    log.info(
        "request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=duration_ms,
    )
    response.headers["X-Process-Time-Ms"] = str(duration_ms)
    response.headers["X-Request-ID"] = request_id
    return response


# ==============================================================================
# Routes
# ==============================================================================



_E401 = {"model": ErrorResponse, "description": "Missing or invalid `X-API-Key` (only enforced when the server sets `API_KEY`)."}

RUN_RESPONSES = {
    401: _E401,
    500: {"model": ErrorResponse, "description": "Internal agent error. The message quotes a request id to look up in the server logs."},
    503: {"model": ErrorResponse, "description": "The language model is not configured on this server (`GOOGLE_API_KEY` missing)."},
}
CONFIRM_RESPONSES = {
    401: _E401,
    404: {"model": ErrorResponse, "description": "No pending action with this id."},
    409: {"model": ErrorResponse, "description": "Already resolved, or confirmed but no longer applicable (for example the slot was taken while the action waited)."},
    410: {"model": ErrorResponse, "description": "The action expired before a decision was made."},
}
OPS_RESPONSES = {401: _E401}

@app.get("/health", tags=["Ops"])
async def health():
    """Liveness probe — always returns 200 if the server is running."""
    return {"status": "ok", "version": "3.1.0"}


@app.get(
    "/metrics",
    dependencies=protected,
    responses=OPS_RESPONSES,
    response_model=MetricsResponse,
    tags=["Ops"],
    summary="Lightweight operational metrics snapshot",
)
async def metrics_endpoint(_: Request) -> MetricsResponse:
    """
    Returns counts of:
      - pending_requires_review : HITL actions awaiting user confirmation
      - pending_expired         : HITL actions that timed out without a response
      - pending_confirmed / pending_cancelled / pending_failed : resolved actions, by outcome
      - events_total            : total calendar events scheduled
    """
    async with get_async_session() as session:
        by_status = dict(
            (await session.execute(
                select(PendingAction.status, func.count(PendingAction.id)).group_by(PendingAction.status)
            )).all()
        )
        events_total: int = (await session.execute(select(func.count(Event.id)))).scalar_one()

    return MetricsResponse(
        pending_requires_review=by_status.get("REQUIRES_REVIEW", 0),
        pending_expired=by_status.get("EXPIRED", 0),
        pending_confirmed=by_status.get("CONFIRMED", 0),
        pending_cancelled=by_status.get("CANCELLED", 0),
        pending_failed=by_status.get("FAILED", 0),
        events_total=events_total,
    )


@app.post(
    "/agent/run",
    dependencies=protected,
    responses=RUN_RESPONSES,
    response_model=RunResponse,
    tags=["Agent"],
    summary="Dispatch a user request to the appropriate agent",
)
async def run_agent(body: RunRequest, request: Request) -> RunResponse:
    """
    Classify and dispatch the user's request via the Supervisor.

    On success writes one AgentLog row (Phase 5 observability). The DB write
    is non-fatal — a failure is logged as a warning but the response still
    returns normally.

    Routing:
      CONTEST_AGENT → contest scheduling
      EMAIL_AGENT   → inbox triage
      GENERAL       → answered by LLM directly
      CLARIFY       → returned when confidence < 0.6
    """
    session_id = str(_uuid.uuid4())
    t0 = time.perf_counter()

    try:
        result = await dispatch(
            user_input=body.user_input,
            contest_agent=getattr(request.app.state, "contest_agent", None),
            email_agent=getattr(request.app.state, "email_agent", None),
            llm=getattr(request.app.state, "llm", None),
            user_timezone=body.user_timezone,
        )
    except LLMNotConfigured:
        raise HTTPException(
            status_code=503,
            detail="The language model is not configured on this server (GOOGLE_API_KEY is missing).",
        ) from None
    except Exception:
        # Full traceback goes to the logs (with request_id); the client gets no internals.
        log.exception("run_agent_error", input_chars=len(body.user_input))
        request_id = getattr(request.state, "request_id", "unknown")
        raise HTTPException(
            status_code=500,
            detail=f"Internal agent error. Quote request id {request_id} when reporting it.",
        ) from None

    duration_ms = int((time.perf_counter() - t0) * 1000)

    # Write AgentLog (Phase 5) — non-fatal if DB write fails
    try:
        async with get_async_session() as db:
            db.add(AgentLog(
                session_id=session_id,
                user_input=body.user_input[:500],
                agent=result["agent_used"],
                outcome=result["response"][:500],
                duration_ms=duration_ms,
            ))
            await db.commit()
    except Exception as exc:
        log.warning("agent_log_write_failed", error=str(exc))

    return RunResponse(
        response=result["response"],
        agent_used=result["agent_used"],
        pending_action_id=result.get("pending_action_id"),
    )


@app.post(
    "/agent/confirm/{action_id}",
    dependencies=protected,
    responses=CONFIRM_RESPONSES,
    response_model=ConfirmResponse,
    tags=["HITL"],
    summary="Confirm or cancel a pending HITL action",
)
async def confirm_action(
    action_id: str,
    body: ConfirmRequest,
    request: Request,
) -> ConfirmResponse:
    """
    Resolve a staged pending action.

    - `decision = "confirm"` → executes the action and marks it CONFIRMED.
    - `decision = "undo"`    → marks CANCELLED without executing.

    Error responses:
      404 — action_id not found
      409 — already resolved, or confirmed but no longer applicable (slot taken meanwhile)
      410 — action expired (past expires_at)
    """
    hitl: HITLManager = request.app.state.hitl_manager
    try:
        message = await hitl.confirm(action_id, body.decision)
    except ActionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ActionNotPending as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ActionExpired as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from None
    except ActionConflict as exc:
        # Valid request, but the world changed since it was staged (e.g. slot now taken).
        raise HTTPException(status_code=409, detail=str(exc)) from None

    status = "CONFIRMED" if body.decision == "confirm" else "CANCELLED"
    return ConfirmResponse(action_id=action_id, status=status, message=message)


@app.get(
    "/agent/pending",
    dependencies=protected,
    responses=OPS_RESPONSES,
    response_model=PendingListResponse,
    tags=["HITL"],
    summary="List all pending HITL actions awaiting user confirmation",
)
async def list_pending(_: Request) -> PendingListResponse:
    """
    Return all PendingAction rows with status = REQUIRES_REVIEW.

    Items are returned in creation order (oldest first).
    """
    async with get_async_session() as session:
        result = await session.execute(
            select(PendingAction)
            .where(PendingAction.status == "REQUIRES_REVIEW")
            .order_by(PendingAction.created_at)
        )
        actions = result.scalars().all()

    def _aware(dt):
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt

    items = [
        PendingActionItem(
            id=a.id,
            action_type=a.action_type,
            description=a.description or "",
            status=a.status,
            expires_at=_aware(a.expires_at),
            created_at=_aware(a.created_at),
        )
        for a in actions
    ]
    return PendingListResponse(pending=items, count=len(items))
