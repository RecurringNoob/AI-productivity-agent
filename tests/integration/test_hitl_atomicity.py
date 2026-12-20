"""
Regression tests for HITL correctness (see src/hitl.py).

Each test here FAILED on the original implementation:
  * two concurrent confirms both executed the action (double-booking);
  * confirm bypassed the calendar lock / conflict check entirely.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select

from src.db import Event, PendingAction, get_async_session
from src.hitl import (
    ActionConflict,
    ActionNotPending,
    HITLManager,
)

START = datetime(2026, 8, 10, 14, 0, tzinfo=timezone.utc)
END = datetime(2026, 8, 10, 18, 0, tzinfo=timezone.utc)


def _payload(**overrides) -> dict:
    base = {
        "title": "Big Contest",
        "start": START.isoformat(),
        "end": END.isoformat(),
        "source": "contest",
        "priority": 1,
        "external_id": "cf-1",
    }
    return {**base, **overrides}


async def _event_count() -> int:
    async with get_async_session() as s:
        return (await s.execute(select(func.count(Event.id)))).scalar_one()


async def _status(action_id: str) -> str:
    async with get_async_session() as s:
        return (
            await s.execute(select(PendingAction.status).where(PendingAction.id == action_id))
        ).scalar_one()


@pytest.fixture
def hitl(calendar_adapter, stub_email) -> HITLManager:
    return HITLManager(calendar_adapter=calendar_adapter, email_adapter=stub_email)


@pytest.mark.usefixtures("file_db")
class TestConcurrentResolution:
    async def test_concurrent_confirms_execute_exactly_once(self, hitl):
        action_id = await hitl.stage("schedule_event", _payload(external_id=None), "contest")

        results = await asyncio.gather(
            *[hitl.confirm(action_id, "confirm") for _ in range(5)],
            return_exceptions=True,
        )

        winners = [r for r in results if isinstance(r, str)]
        losers = [r for r in results if isinstance(r, ActionNotPending)]
        assert len(winners) == 1, results
        assert len(losers) == 4, results
        assert await _event_count() == 1
        assert await _status(action_id) == "CONFIRMED"

    async def test_confirm_and_undo_race_has_a_single_consistent_winner(self, hitl):
        action_id = await hitl.stage("schedule_event", _payload(external_id=None), "contest")

        results = await asyncio.gather(
            hitl.confirm(action_id, "confirm"),
            hitl.confirm(action_id, "undo"),
            return_exceptions=True,
        )

        assert sum(isinstance(r, str) for r in results) == 1
        final = await _status(action_id)
        assert final in {"CONFIRMED", "CANCELLED"}
        # The calendar must agree with the recorded outcome.
        assert await _event_count() == (1 if final == "CONFIRMED" else 0)

    async def test_resolved_action_cannot_be_confirmed_again(self, hitl):
        action_id = await hitl.stage("schedule_event", _payload(external_id=None), "contest")
        await hitl.confirm(action_id, "confirm")
        with pytest.raises(ActionNotPending, match="already in state 'CONFIRMED'"):
            await hitl.confirm(action_id, "confirm")
        assert await _event_count() == 1


class TestConfirmIsConflictSafe:
    async def test_confirm_refuses_to_double_book(self, hitl, calendar_adapter):
        action_id = await hitl.stage("schedule_event", _payload(), "contest")
        # A human books something overlapping *after* the contest was staged.
        await calendar_adapter.create_event(
            "Dentist",
            datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc),
            datetime(2026, 8, 10, 16, 0, tzinfo=timezone.utc),
            "manual",
        )

        with pytest.raises(ActionConflict, match="Dentist"):
            await hitl.confirm(action_id, "confirm")

        assert await _event_count() == 1  # only the dentist
        assert await _status(action_id) == "FAILED"

    async def test_travel_buffer_is_enforced_at_confirm_time(self, hitl, calendar_adapter):
        action_id = await hitl.stage("schedule_event", _payload(), "contest")
        # Ends 5 minutes before the contest starts: inside the 15-minute buffer.
        await calendar_adapter.create_event(
            "Back-to-back",
            datetime(2026, 8, 10, 13, 0, tzinfo=timezone.utc),
            datetime(2026, 8, 10, 13, 55, tzinfo=timezone.utc),
            "manual",
        )
        with pytest.raises(ActionConflict):
            await hitl.confirm(action_id, "confirm")

    async def test_duplicate_external_id_is_a_conflict_not_a_crash(self, hitl, calendar_adapter):
        await calendar_adapter.create_event(
            "Big Contest", START, END, "contest", external_id="cf-1"
        )
        # Same contest id, different slot so only the UNIQUE constraint can object.
        action_id = await hitl.stage(
            "schedule_event",
            _payload(
                start=datetime(2026, 9, 1, 14, tzinfo=timezone.utc).isoformat(),
                end=datetime(2026, 9, 1, 18, tzinfo=timezone.utc).isoformat(),
            ),
            "contest",
        )
        with pytest.raises(ActionConflict, match="already on your calendar"):
            await hitl.confirm(action_id, "confirm")
        assert await _status(action_id) == "FAILED"

    async def test_adapter_error_marks_failed_instead_of_leaving_executing(self, hitl):
        hitl.email_adapter.delete = AsyncMock(side_effect=RuntimeError("smtp down"))
        action_id = await hitl.stage("delete_email", {"email_id": "e1"}, "delete spam")

        with pytest.raises(RuntimeError):
            await hitl.confirm(action_id, "confirm")

        assert await _status(action_id) == "FAILED"


class TestHeldEmailReply:
    async def test_reply_is_sent_only_after_human_approval(self, hitl, stub_email):
        payload = _payload(
            title="Sync", source="meeting", priority=0, external_id=None, reply_email_id="mail-9"
        )
        action_id = await hitl.stage("schedule_event", payload, "held meeting")
        assert stub_email.replies == []  # nothing sent while pending

        await hitl.confirm(action_id, "confirm")

        assert [r["email_id"] for r in stub_email.replies] == ["mail-9"]

    async def test_no_reply_when_conflict_blocks_the_booking(
        self, hitl, stub_email, calendar_adapter
    ):
        payload = _payload(external_id=None, reply_email_id="mail-9")
        action_id = await hitl.stage("schedule_event", payload, "held meeting")
        await calendar_adapter.create_event("Busy", START, END, "manual")

        with pytest.raises(ActionConflict):
            await hitl.confirm(action_id, "confirm")
        assert stub_email.replies == []


class TestExpiry:
    async def test_expire_stale_is_a_single_bulk_update(self, hitl):
        from datetime import timedelta

        old = await hitl.stage("delete_email", {"email_id": "a"}, "old")
        fresh = await hitl.stage("delete_email", {"email_id": "b"}, "fresh")
        async with get_async_session() as s:
            row = (await s.execute(select(PendingAction).where(PendingAction.id == old))).scalar_one()
            row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
            s.add(row)
            await s.commit()

        assert await hitl.expire_stale() == 1
        assert await _status(old) == "EXPIRED"
        assert await _status(fresh) == "REQUIRES_REVIEW"
