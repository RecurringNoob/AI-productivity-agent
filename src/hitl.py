"""
src/hitl.py — Human-in-the-Loop (HITL) manager.

Agents never perform irreversible or high-stakes operations directly. They *stage*
a PendingAction; nothing happens until a human confirms it through the API.

State machine
-------------
                      ┌──────────► CANCELLED        (user chose "undo")
                      │
    REQUIRES_REVIEW ──┼──────────► EXPIRED          (TTL elapsed, never confirmed)
                      │
                      └─► EXECUTING ─┬─► CONFIRMED  (action ran successfully)
                                     └─► FAILED     (slot taken meanwhile / adapter error)

Concurrency guarantees
----------------------
Every transition is a single conditional UPDATE (``... WHERE status = :expected``),
i.e. an atomic compare-and-swap performed by the database. Two concurrent
``confirm`` calls therefore race on the claim ``REQUIRES_REVIEW → EXECUTING`` and
exactly one wins; the loser gets ``ActionNotPending``. The action body runs *after*
the claim and *outside* the claim's transaction, so a slow adapter never holds a
database write lock.

Confirmation re-checks the calendar. A slot that was free when the action was staged
may be taken 20 minutes later, so ``schedule_event`` executes through
``CalendarAdapter.safe_schedule`` (same lock + buffered overlap check as every other
write path) and fails with ``ActionConflict`` instead of silently double-booking.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

import structlog
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from src.db import PendingAction, get_async_session
from src.parsers import ConflictInfo

if TYPE_CHECKING:
    from src.tools.calendar import CalendarAdapter
    from src.tools.email import EmailAdapter

log = structlog.get_logger(__name__)

HITL_EXPIRY_MINUTES: int = int(os.getenv("HITL_EXPIRY_MINUTES", "30"))
DEFAULT_BUFFER_MINUTES: int = int(os.getenv("CALENDAR_TRAVEL_BUFFER_MINUTES", "15"))

# Status values -------------------------------------------------------------------
REQUIRES_REVIEW = "REQUIRES_REVIEW"
EXECUTING = "EXECUTING"
CONFIRMED = "CONFIRMED"
CANCELLED = "CANCELLED"
EXPIRED = "EXPIRED"
FAILED = "FAILED"


# Errors --------------------------------------------------------------------------
# All subclass ValueError so existing `except ValueError` callers keep working, but the
# API layer can now map them by *type* instead of matching on message text.


class HITLError(ValueError):
    """Base class for every HITL lifecycle error."""


class ActionNotFound(HITLError):
    """No PendingAction with this id."""


class ActionNotPending(HITLError):
    """The action has already been resolved (or is being resolved right now)."""


class ActionExpired(HITLError):
    """The action's TTL elapsed before a decision was made."""


class ActionConflict(HITLError):
    """The action was valid when staged but can no longer be applied (e.g. slot taken)."""


def _aware(dt: datetime) -> datetime:
    """SQLite returns naive datetimes; everything we store is UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


class HITLManager:
    """
    Manages the lifecycle of pending (human-confirmation-required) actions.

    Adapters are optional at construction time; they are injected at startup so that
    ``confirm`` can execute the staged action.
    """

    def __init__(
        self,
        calendar_adapter: CalendarAdapter | None = None,
        email_adapter: EmailAdapter | None = None,
    ) -> None:
        self.calendar_adapter = calendar_adapter
        self.email_adapter = email_adapter

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def stage(self, action_type: str, payload: dict, description: str) -> str:
        """Persist a PendingAction in REQUIRES_REVIEW and return its UUID."""
        action = PendingAction(
            id=str(uuid4()),
            action_type=action_type,
            payload=json.dumps(payload),
            description=description,
            status=REQUIRES_REVIEW,
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=HITL_EXPIRY_MINUTES),
        )
        async with get_async_session() as session:
            session.add(action)
            await session.commit()

        log.info(
            "hitl_staged",
            action_id=action.id,
            action_type=action_type,
            description=description[:80],
            expires_at=str(action.expires_at),
        )
        return action.id

    async def confirm(self, action_id: str, decision: Literal["confirm", "undo"]) -> str:
        """
        Resolve a pending action.

        Raises:
            ActionNotFound   — unknown id
            ActionNotPending — already CONFIRMED / CANCELLED / EXPIRED / EXECUTING / FAILED
            ActionExpired    — TTL elapsed (the row is marked EXPIRED)
            ActionConflict   — confirmed, but the action could not be applied (row → FAILED)
        """
        action = await self._load(action_id)

        if action.status != REQUIRES_REVIEW:
            raise ActionNotPending(
                f"PendingAction {action_id!r} is already in state '{action.status}'."
            )

        if datetime.now(timezone.utc) > _aware(action.expires_at):
            await self._transition(action_id, REQUIRES_REVIEW, EXPIRED)
            raise ActionExpired(f"PendingAction {action_id!r} has expired.")

        if decision == "undo":
            await self._claim_or_raise(action_id, CANCELLED)
            log.info("hitl_resolved", action_id=action_id, decision=decision, status=CANCELLED)
            return f"Action '{action.action_type}' cancelled by user."

        # --- confirm: win the claim, then execute --------------------------------
        await self._claim_or_raise(action_id, EXECUTING)
        try:
            outcome = await self._execute(action)
        except ActionConflict:
            await self._transition(action_id, EXECUTING, FAILED)
            log.warning("hitl_execute_conflict", action_id=action_id)
            raise
        except Exception:
            await self._transition(action_id, EXECUTING, FAILED)
            log.exception("hitl_execute_failed", action_id=action_id)
            raise

        await self._transition(action_id, EXECUTING, CONFIRMED)
        log.info("hitl_resolved", action_id=action_id, decision=decision, status=CONFIRMED)
        return outcome

    async def expire_stale(self) -> int:
        """Bulk-expire REQUIRES_REVIEW rows past ``expires_at``. Returns how many."""
        async with get_async_session() as session:
            result = await session.execute(
                update(PendingAction)
                .where(
                    PendingAction.status == REQUIRES_REVIEW,
                    PendingAction.expires_at < datetime.now(timezone.utc),
                )
                .values(status=EXPIRED)
            )
            await session.commit()
            count = result.rowcount or 0

        if count:
            log.info("hitl_expire_stale", expired_count=count)
        return count

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    async def _load(self, action_id: str) -> PendingAction:
        async with get_async_session() as session:
            result = await session.execute(
                select(PendingAction).where(PendingAction.id == action_id)
            )
            action = result.scalars().first()
        if action is None:
            raise ActionNotFound(f"PendingAction {action_id!r} not found.")
        return action

    async def _transition(self, action_id: str, expected: str, new: str) -> bool:
        """Atomic compare-and-swap on status. True iff *this* caller performed the swap."""
        async with get_async_session() as session:
            result = await session.execute(
                update(PendingAction)
                .where(PendingAction.id == action_id, PendingAction.status == expected)
                .values(status=new)
            )
            await session.commit()
            return result.rowcount == 1

    async def _claim_or_raise(self, action_id: str, new: str) -> None:
        """Claim REQUIRES_REVIEW → ``new``; if we lost the race, report the winner's state."""
        if await self._transition(action_id, REQUIRES_REVIEW, new):
            return
        current = await self._load(action_id)
        raise ActionNotPending(
            f"PendingAction {action_id!r} is already in state '{current.status}'."
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    async def _execute(self, action: PendingAction) -> str:
        """Run the staged action through the appropriate adapter."""
        payload = json.loads(action.payload)

        if action.action_type == "schedule_event":
            return await self._execute_schedule(action, payload)

        if action.action_type == "delete_email":
            if self.email_adapter is None:
                log.warning("hitl_execute_no_email", action_id=action.id)
                return "Executed (email adapter not configured)."
            await self.email_adapter.delete(payload["email_id"])
            return f"Deleted email: {payload.get('subject', payload['email_id'])}."

        log.warning("hitl_unknown_action_type", action_type=action.action_type)
        return f"Unknown action type '{action.action_type}'."

    async def _execute_schedule(self, action: PendingAction, payload: dict) -> str:
        if self.calendar_adapter is None:
            log.warning("hitl_execute_no_calendar", action_id=action.id)
            return "Executed (calendar adapter not configured)."

        try:
            result = await self.calendar_adapter.safe_schedule(
                title=payload["title"],
                start=datetime.fromisoformat(payload["start"]),
                end=datetime.fromisoformat(payload["end"]),
                source=payload.get("source", "contest"),
                buffer_minutes=payload.get("buffer_minutes", DEFAULT_BUFFER_MINUTES),
                priority=payload.get("priority", 1),
                external_id=payload.get("external_id"),
            )
        except IntegrityError as exc:  # UNIQUE(external_id): already on the calendar
            raise ActionConflict("This event is already on your calendar.") from exc

        if isinstance(result, ConflictInfo):
            raise ActionConflict(
                f"Slot is no longer available: it now conflicts with '{result.conflicting_title}' "
                f"({result.conflicting_start:%Y-%m-%d %H:%M}–{result.conflicting_end:%H:%M} UTC). "
                "Nothing was scheduled."
            )

        # Emails that were held for review get their reply only once the human approves.
        reply_to = payload.get("reply_email_id")
        if reply_to and self.email_adapter is not None:
            try:
                await self.email_adapter.reply(reply_to, "Confirmed — added to your calendar.")
            except Exception as exc:  # event exists; don't fail the action over a reply
                log.warning("hitl_reply_failed", email_id=reply_to, error=str(exc))

        return f"Scheduled: '{result.title}' on {result.start_time:%Y-%m-%d %H:%M} UTC."
