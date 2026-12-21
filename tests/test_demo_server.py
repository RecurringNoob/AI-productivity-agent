"""The offline demo server is the real app with stand-ins at the edges; keep it honest."""
from __future__ import annotations

import pytest_asyncio
import structlog
from httpx import ASGITransport, AsyncClient

from scripts.demo_server import stand_ins
from scripts.standins import today_base


@pytest_asyncio.fixture
async def client(monkeypatch):
    import src.api.main as api

    for name, replacement in stand_ins(today_base()).items():
        monkeypatch.setattr(api, name, replacement)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)  # prove no key is needed

    async with api.app.router.lifespan_context(api.app):
        async with AsyncClient(transport=ASGITransport(app=api.app), base_url="http://t") as c:
            yield c
    api.app.state._state.clear()
    structlog.reset_defaults()


async def run(client, text):
    r = await client.post("/agent/run", json={"user_input": text})
    assert r.status_code == 200, r.text
    return r.json()


async def test_contest_flow_books_short_and_holds_long(client):
    short = await run(client, "Find me a Codeforces contest")
    assert short["agent_used"] == "CONTEST_AGENT" and short["pending_action_id"] is None
    assert short["response"].startswith("Scheduled 'Codeforces Round 1001'")

    long = await run(client, "Book the marathon")
    assert long["pending_action_id"] and "5-hour" in long["response"]


async def test_email_flow_summarises_and_holds_the_attack_for_review(client):
    out = await run(client, "Check my inbox")
    assert out["agent_used"] == "EMAIL_AGENT"
    assert out["response"] == (
        "Email triage complete: 6 emails processed "
        "(2 scheduled, 1 declined (slot busy), 2 held for your review, 1 asked to clarify)."
    )

    pending = (await client.get("/agent/pending")).json()
    descriptions = [p["description"] for p in pending["pending"]]
    assert pending["count"] == 2
    assert any("FLAGGED" in d for d in descriptions)           # the injection attempt
    assert any(d.startswith("Delete spam") for d in descriptions)

    # Re-running changes nothing (idempotent).
    assert (await run(client, "Check my inbox"))["response"] == "No emails to process."


async def test_general_requests_get_a_helpful_offline_answer(client):
    out = await run(client, "what's the weather like?")
    assert out["agent_used"] == "GENERAL" and "offline demo model" in out["response"]


async def test_a_held_contest_is_refused_once_triage_books_over_it(client):
    """The story the dashboard tells, reproducible with API calls alone."""
    marathon = (await run(client, "Book the marathon"))["pending_action_id"]
    await run(client, "Check my inbox")          # books 'Design review' inside the marathon window

    r = await client.post(f"/agent/confirm/{marathon}", json={"decision": "confirm"})

    assert r.status_code == 409
    assert "Design review" in r.json()["detail"]
    metrics = (await client.get("/metrics")).json()
    assert metrics["pending_failed"] == 1
