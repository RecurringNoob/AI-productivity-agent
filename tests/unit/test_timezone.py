"""
Time-zone behaviour: zone resolution, ambiguity handling, relative-date base, UTC storage.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
from zoneinfo import ZoneInfo

import pytest
from httpx import ASGITransport, AsyncClient

from src.parsers import EmailClassification, EmailDTO
from src.timeutil import InvalidTimezone, resolve_timezone, to_utc
from src.tools.dateparser_util import parse

UTC = timezone.utc
KOLKATA = ZoneInfo("Asia/Kolkata")


def _utc(y, mo, d, h=0, mi=0, tz=UTC):
    return datetime(y, mo, d, h, mi, tzinfo=tz).astimezone(UTC)


class TestResolveTimezone:
    def test_valid_iana_name(self):
        assert resolve_timezone("Asia/Kolkata").key == "Asia/Kolkata"

    @pytest.mark.parametrize("bad", ["IST", "PST", "Mars/Phobos", "../../etc/passwd", "UTC+5"])
    def test_invalid_or_ambiguous_names_are_rejected(self, bad):
        with pytest.raises(InvalidTimezone):
            resolve_timezone(bad)

    @pytest.mark.parametrize("blank", [None, "", "   "])
    def test_blank_means_not_provided(self, blank):
        assert resolve_timezone(blank).key == "UTC"  # hermetic default from conftest

    def test_none_uses_configured_default(self, monkeypatch):
        monkeypatch.setenv("DEFAULT_USER_TIMEZONE", "Europe/Berlin")
        assert resolve_timezone(None).key == "Europe/Berlin"

    def test_misconfigured_default_falls_back_to_utc(self, monkeypatch):
        monkeypatch.setenv("DEFAULT_USER_TIMEZONE", "IST")  # the exact value the old .env.example shipped
        assert resolve_timezone(None).key == "UTC"


class TestToUtc:
    def test_aware_is_converted(self):
        assert to_utc(datetime(2026, 5, 10, 14, tzinfo=KOLKATA)) == datetime(2026, 5, 10, 8, 30, tzinfo=UTC)

    def test_naive_is_assumed_utc(self):
        assert to_utc(datetime(2026, 5, 10, 14)) == datetime(2026, 5, 10, 14, tzinfo=UTC)


class TestParseUsesUserLocalClock:
    def test_relative_day_uses_local_not_utc_date(self):
        # 22:00 UTC on May 1 is already 03:30 on May 2 in Kolkata, so "tomorrow" = May 3 there.
        now = datetime(2026, 5, 1, 22, 0, tzinfo=UTC)
        got = parse("tomorrow at 2pm", now, "Asia/Kolkata")
        assert got == _utc(2026, 5, 3, 14, 0, KOLKATA)

        # Parsed naively against UTC it would have been May 2 -- the bug this prevents.
        assert parse("tomorrow at 2pm", now, "UTC") == _utc(2026, 5, 2, 14, 0)

    def test_absolute_time_is_interpreted_in_user_zone(self):
        got = parse("2026-05-10 14:00", datetime(2026, 5, 1, tzinfo=UTC), "Asia/Kolkata")
        assert got == datetime(2026, 5, 10, 8, 30, tzinfo=UTC)

    def test_explicit_unambiguous_zone_in_text_wins(self):
        got = parse("2026-05-10 2pm UTC", datetime(2026, 5, 1, tzinfo=UTC), "Asia/Kolkata")
        assert got == datetime(2026, 5, 10, 14, 0, tzinfo=UTC)

    def test_result_is_always_utc_aware(self):
        got = parse("2026-05-10 2pm", datetime(2026, 5, 1, tzinfo=UTC), "America/New_York")
        assert got.utcoffset().total_seconds() == 0
        assert got == _utc(2026, 5, 10, 14, 0, ZoneInfo("America/New_York"))

    def test_backwards_compatible_without_user_tz(self):
        got = parse("tomorrow at 10am", datetime(2026, 4, 14, 9, 0, tzinfo=UTC))
        assert got == _utc(2026, 4, 15, 10, 0)


class TestAmbiguousAbbreviations:
    NOW = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)

    def test_ist_accepted_for_a_user_in_india(self):
        got = parse("2026-05-10 2pm IST", self.NOW, "Asia/Kolkata")
        assert got == _utc(2026, 5, 10, 14, 0, KOLKATA)  # India, not Israel (+02:00)

    def test_ist_accepted_for_a_user_in_israel_and_means_israel(self):
        got = parse("2026-05-10 2pm IST", self.NOW, "Asia/Jerusalem")
        assert got == _utc(2026, 5, 10, 14, 0, ZoneInfo("Asia/Jerusalem"))

    def test_ist_is_not_guessed_for_a_user_elsewhere(self):
        assert parse("2026-05-10 2pm IST", self.NOW, "America/New_York") is None

    def test_cst_accepted_for_chicago_even_in_daylight_time(self):
        got = parse("2026-05-10 2pm CST", self.NOW, "America/Chicago")
        assert got == _utc(2026, 5, 10, 14, 0, ZoneInfo("America/Chicago"))

    def test_cst_not_guessed_for_a_user_in_china_when_they_are_in_utc(self):
        assert parse("2026-05-10 2pm CST", self.NOW, "UTC") is None


class TestCalendarComparesInstants:
    async def test_same_instant_in_different_zones_conflicts(self, calendar_adapter):
        await calendar_adapter.create_event(
            "IST meeting",
            datetime(2026, 5, 10, 14, 0, tzinfo=KOLKATA),
            datetime(2026, 5, 10, 15, 0, tzinfo=KOLKATA),
            "meeting",
        )
        same_instant_in_utc = await calendar_adapter.check_overlap(
            datetime(2026, 5, 10, 8, 30, tzinfo=UTC), datetime(2026, 5, 10, 9, 30, tzinfo=UTC)
        )
        assert same_instant_in_utc is not None

    async def test_same_wall_clock_in_a_different_zone_does_not_conflict(self, calendar_adapter):
        await calendar_adapter.create_event(
            "IST meeting",
            datetime(2026, 5, 10, 14, 0, tzinfo=KOLKATA),
            datetime(2026, 5, 10, 15, 0, tzinfo=KOLKATA),
            "meeting",
        )
        # 14:00 UTC is 5.5h after 14:00 IST's instant (08:30 UTC): different time entirely.
        assert (
            await calendar_adapter.check_overlap(
                datetime(2026, 5, 10, 14, 0, tzinfo=UTC), datetime(2026, 5, 10, 15, 0, tzinfo=UTC)
            )
            is None
        )

    async def test_conflict_info_is_returned_in_utc(self, calendar_adapter):
        await calendar_adapter.create_event(
            "IST meeting",
            datetime(2026, 5, 10, 14, 0, tzinfo=KOLKATA),
            datetime(2026, 5, 10, 15, 0, tzinfo=KOLKATA),
            "meeting",
        )
        info = await calendar_adapter.check_overlap(
            datetime(2026, 5, 10, 8, 30, tzinfo=UTC), datetime(2026, 5, 10, 9, 30, tzinfo=UTC)
        )
        assert info.conflicting_start == datetime(2026, 5, 10, 8, 30, tzinfo=UTC)


class TestApiTimezoneContract:
    @pytest.fixture
    async def client(self):
        from src.api.main import app

        email_agent = MagicMock()
        email_agent.run = AsyncMock(return_value={"action_report": []})
        llm = MagicMock()
        chain = AsyncMock()
        from src.parsers import RoutingDecision

        chain.ainvoke = AsyncMock(return_value=RoutingDecision(agent="EMAIL_AGENT", confidence=0.99))
        llm.with_structured_output = MagicMock(return_value=chain)
        app.state.email_agent, app.state.llm = email_agent, llm
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
            yield c, email_agent
        app.state._state.clear()

    async def test_invalid_zone_is_a_422_with_a_helpful_message(self, client):
        c, _ = client
        r = await c.post("/agent/run", json={"user_input": "check mail", "user_timezone": "IST"})
        assert r.status_code == 422
        assert "IANA" in r.text

    async def test_valid_zone_reaches_the_email_agent(self, client):
        c, agent = client
        r = await c.post(
            "/agent/run", json={"user_input": "check mail", "user_timezone": "Asia/Kolkata"}
        )
        assert r.status_code == 200
        assert agent.run.await_args.kwargs["user_timezone"] == "Asia/Kolkata"


class TestEmailAgentEndToEndInUserZone:
    async def test_meeting_is_booked_at_the_users_local_time(self, calendar_adapter, stub_email):
        from src.agents.email import EmailAgent
        from src.hitl import HITLManager

        now = datetime(2026, 5, 1, 22, 0, tzinfo=UTC)  # already May 2 in Kolkata
        email = EmailDTO(
            id="m1", sender="a@example.com", subject="Sync", body="tomorrow at 2pm?", received_at=now
        )
        stub_email.get_unread = AsyncMock(return_value=[email])
        llm = MagicMock()
        chain = AsyncMock()
        chain.ainvoke = AsyncMock(
            return_value=EmailClassification(
                intent="MEETING_REQUEST", meeting_title="Sync", meeting_time_raw="tomorrow at 2pm"
            )
        )
        llm.with_structured_output = MagicMock(return_value=chain)
        agent = EmailAgent(
            email_adapter=stub_email,
            calendar_adapter=calendar_adapter,
            hitl_manager=HITLManager(calendar_adapter, stub_email),
            llm=llm,
            user_now=now,
        )

        await agent.run(user_timezone="Asia/Kolkata")

        from sqlalchemy import select

        from src.db import Event, get_async_session

        async with get_async_session() as s:
            ev = (await s.execute(select(Event))).scalar_one()
        assert ev.start_time.replace(tzinfo=UTC) == datetime(2026, 5, 3, 8, 30, tzinfo=UTC)
