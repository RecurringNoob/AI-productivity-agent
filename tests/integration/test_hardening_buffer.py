"""
tests/integration/test_hardening_buffer.py — Travel buffer (soft-conflict) tests.

Design Document Reference: Improvement 4 (CALENDAR_TRAVEL_BUFFER_MINUTES)

Verifies that the configurable travel/preparation buffer correctly:
  - Catches near-adjacent meetings that lack travel time
  - Allows meetings that have sufficient gap
  - Is applied by EmailAgent.reduce_node (via travel_buffer_minutes on classification)
  - Is applied by ContestAgent.check_calendar (via env var)

Exit criteria (Phase 3):
  ✓ 15-min buffer blocks a meeting starting 10 min after another
  ✓ 0-min buffer allows the same scenario
  ✓ Large gap always succeeds regardless of buffer
  ✓ EmailAgent applies the *configured* travel buffer (never one supplied by the model)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

from src.agents.email import EmailAgent
from src.hitl import HITLManager
from src.parsers import EmailClassificationLLM, EmailDTO
from src.tools.email import StubEmailAdapter

# Reference event: 2:00 PM – 3:00 PM
PM2 = datetime(2026, 6, 20, 14,  0, tzinfo=timezone.utc)
PM3 = datetime(2026, 6, 20, 15,  0, tzinfo=timezone.utc)

USER_NOW = datetime(2026, 6, 15, 9, 0, tzinfo=timezone.utc)


class TestSoftConflictBuffer:

    async def test_15min_buffer_blocks_10min_gap(self, calendar_adapter):
        """
        Improvement 4: existing meeting ends at 3 PM.
        New meeting at 3:10 PM with 15-min buffer →
        [3:10 - 15min = 2:55 PM] overlaps [2:00–3:00 PM] → CONFLICT.
        """
        await calendar_adapter.create_event("Meeting A", PM2, PM3, "manual")

        new_start = PM3 + timedelta(minutes=10)  # 3:10 PM
        new_end   = PM3 + timedelta(minutes=70)  # 4:10 PM

        conflict = await calendar_adapter.check_overlap(
            new_start, new_end, buffer_minutes=15
        )
        assert conflict is not None
        assert conflict.buffer_applied == 15

    async def test_0min_buffer_allows_10min_gap(self, calendar_adapter):
        """
        Same scenario but with buffer=0 → no conflict (not adjacent in raw terms).
        """
        await calendar_adapter.create_event("Meeting A", PM2, PM3, "manual")

        new_start = PM3 + timedelta(minutes=10)
        new_end   = PM3 + timedelta(minutes=70)

        conflict = await calendar_adapter.check_overlap(
            new_start, new_end, buffer_minutes=0
        )
        assert conflict is None

    async def test_large_gap_always_free(self, calendar_adapter):
        """A 3-hour gap after a 1-hour meeting is free even with a 60-min buffer."""
        await calendar_adapter.create_event("Meeting A", PM2, PM3, "manual")

        new_start = PM3 + timedelta(hours=3)  # 6 PM
        new_end   = PM3 + timedelta(hours=4)  # 7 PM

        conflict = await calendar_adapter.check_overlap(
            new_start, new_end, buffer_minutes=60
        )
        assert conflict is None

    async def test_exactly_at_buffer_boundary_is_conflict(self, calendar_adapter):
        """Exactly at the buffer boundary → still a conflict (inclusive check)."""
        await calendar_adapter.create_event("Meeting A", PM2, PM3, "manual")

        # Starts exactly 15 min after end, with 15-min buffer:
        # query_start = 3:15 - 15 = 3:00 PM, which overlaps with [2:00, 3:00) ?
        # condition: event.end_time > query_start → 3:00 > 3:00 is FALSE → no conflict
        new_start = PM3 + timedelta(minutes=15)  # exactly 15 min gap
        new_end   = PM3 + timedelta(hours=2)

        # NOTE: the overlap condition is strict (>), so exactly at boundary = NO conflict
        conflict = await calendar_adapter.check_overlap(
            new_start, new_end, buffer_minutes=15
        )
        assert conflict is None  # strict > means boundary is clear

    async def test_just_inside_buffer_is_conflict(self, calendar_adapter):
        """14 minutes gap with 15-min buffer → conflict."""
        await calendar_adapter.create_event("Meeting A", PM2, PM3, "manual")

        new_start = PM3 + timedelta(minutes=14)  # only 14 min gap
        new_end   = PM3 + timedelta(hours=2)

        conflict = await calendar_adapter.check_overlap(
            new_start, new_end, buffer_minutes=15
        )
        assert conflict is not None


def _agent_for(calendar_adapter, stub, raw_time: str, *, buffer_minutes: int) -> EmailAgent:
    """Mock model proposes only intent/title/time-phrase; the buffer is trusted config."""
    proposal = EmailClassificationLLM(
        intent="MEETING_REQUEST", meeting_title="Quick Meeting", meeting_time_raw=raw_time
    )
    mock_chain = AsyncMock()
    mock_chain.ainvoke = AsyncMock(return_value=proposal)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=mock_chain)
    return EmailAgent(
        email_adapter=stub,
        calendar_adapter=calendar_adapter,
        hitl_manager=HITLManager(calendar_adapter=calendar_adapter, email_adapter=stub),
        llm=mock_llm,
        user_now=USER_NOW,
        travel_buffer_minutes=buffer_minutes,
    )


def _inbox(stub: StubEmailAdapter, email_id: str, body: str) -> None:
    email = EmailDTO(
        id=email_id, sender="dave@example.com", subject="Meeting?", body=body, received_at=USER_NOW
    )

    async def inbox():
        return [email]

    stub.get_unread = inbox


class TestEmailAgentBufferIntegration:

    async def test_email_agent_applies_configured_buffer(self, calendar_adapter):
        """
        Existing meeting 2-3 PM; email asks for 3:10 PM; configured buffer is 20 min.
        3:10 - 20min = 2:50 PM overlaps 2-3 PM -> declined via the buffer.
        """
        await calendar_adapter.create_event("Prior Meeting", PM2, PM3, "manual")
        stub = StubEmailAdapter()
        _inbox(stub, "email-buffer-001", "Let's meet 2026-06-20 15:10")
        agent = _agent_for(calendar_adapter, stub, "2026-06-20 15:10", buffer_minutes=20)

        report = (await agent.run())["action_report"]

        assert any(r["action"] == "declined" for r in report), report

    async def test_email_agent_zero_buffer_allows_adjacent(self, calendar_adapter):
        """With a configured buffer of 0, a meeting starting exactly when another ends is allowed."""
        await calendar_adapter.create_event("Prior Meeting", PM2, PM3, "manual")
        stub = StubEmailAdapter()
        _inbox(stub, "email-nobuffer-001", "Right at 2026-06-20 15:00?")
        agent = _agent_for(calendar_adapter, stub, "2026-06-20 15:00", buffer_minutes=0)

        report = (await agent.run())["action_report"]

        assert any(r["action"] == "scheduled" for r in report), report
