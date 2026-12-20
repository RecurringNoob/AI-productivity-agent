"""API hardening: auth, CORS, error hygiene, request ids, boot without an API key."""
from __future__ import annotations

import io
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
import structlog
from httpx import ASGITransport, AsyncClient

from src.hitl import HITLManager
from src.llm_client import LLMNotConfigured
from src.parsers import RoutingDecision


@pytest_asyncio.fixture
async def client(calendar_adapter, stub_email):
    from src.api.main import app

    chain = AsyncMock()
    chain.ainvoke = AsyncMock(return_value=RoutingDecision(agent="CONTEST_AGENT", confidence=0.99))
    llm = MagicMock()
    llm.with_structured_output = MagicMock(return_value=chain)
    contest_agent = MagicMock()
    contest_agent.run = AsyncMock(return_value={"result": "ok", "pending_action_id": None})

    app.state.hitl_manager = HITLManager(calendar_adapter=calendar_adapter, email_adapter=stub_email)
    app.state.contest_agent = contest_agent
    app.state.email_agent = MagicMock()
    app.state.llm = llm
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        yield c
    app.state._state.clear()


@pytest.fixture(autouse=True)
def _restore_structlog():
    """Some tests reconfigure structlog to capture output; never leak that to other tests."""
    yield
    structlog.reset_defaults()


PROTECTED = [
    ("POST", "/agent/run", {"json": {"user_input": "find a contest"}}),
    ("GET", "/agent/pending", {}),
    ("POST", "/agent/confirm/nope", {"json": {"decision": "undo"}}),
    ("GET", "/metrics", {}),
]


class TestApiKey:
    @pytest.mark.parametrize(("method", "path", "kw"), PROTECTED)
    async def test_open_when_no_key_configured(self, client, method, path, kw):
        r = await client.request(method, path, **kw)
        assert r.status_code != 401

    @pytest.mark.parametrize(("method", "path", "kw"), PROTECTED)
    async def test_missing_or_wrong_key_is_rejected(self, client, monkeypatch, method, path, kw):
        monkeypatch.setenv("API_KEY", "s3cret")
        assert (await client.request(method, path, **kw)).status_code == 401
        r = await client.request(method, path, headers={"X-API-Key": "wrong"}, **kw)
        assert r.status_code == 401 and r.headers["www-authenticate"] == "ApiKey"

    @pytest.mark.parametrize(("method", "path", "kw"), PROTECTED)
    async def test_correct_key_is_accepted(self, client, monkeypatch, method, path, kw):
        monkeypatch.setenv("API_KEY", "s3cret")
        r = await client.request(method, path, headers={"X-API-Key": "s3cret"}, **kw)
        assert r.status_code != 401

    async def test_health_stays_open(self, client, monkeypatch):
        monkeypatch.setenv("API_KEY", "s3cret")
        assert (await client.get("/health")).status_code == 200

    async def test_non_ascii_key_is_a_401_not_a_crash(self, client, monkeypatch):
        monkeypatch.setenv("API_KEY", "s3cret")
        r = await client.get("/agent/pending", headers={"X-API-Key": "séçret".encode("latin-1")})
        assert r.status_code == 401


class TestCors:
    def test_defaults_are_local_dev_origins_without_credentials(self, monkeypatch):
        from src.api.main import cors_settings

        monkeypatch.delenv("CORS_ORIGINS", raising=False)
        cfg = cors_settings()
        assert "*" not in cfg["allow_origins"]
        assert "http://localhost:3000" in cfg["allow_origins"]
        assert cfg["allow_credentials"] is False

    def test_configured_origins_are_parsed_and_credentials_stay_off(self, monkeypatch):
        from src.api.main import cors_settings

        monkeypatch.setenv("CORS_ORIGINS", " https://app.example.com , https://b.example.com ")
        cfg = cors_settings()
        assert cfg["allow_origins"] == ["https://app.example.com", "https://b.example.com"]
        assert cfg["allow_credentials"] is False

    async def test_unlisted_origin_gets_no_cors_headers(self, client):
        r = await client.options(
            "/agent/run",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
        )
        assert "access-control-allow-origin" not in r.headers

    async def test_default_dev_origin_is_allowed_without_credentials(self, client):
        r = await client.options(
            "/agent/run",
            headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
        )
        assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
        assert "access-control-allow-credentials" not in r.headers


class TestErrorHygiene:
    async def test_internal_errors_do_not_leak_details(self, client):
        boom = AsyncMock(side_effect=ValueError("password=hunter2 at /srv/app/secret.py"))
        with patch("src.api.main.dispatch", boom):
            r = await client.post("/agent/run", json={"user_input": "hi"})
        assert r.status_code == 500
        assert "hunter2" not in r.text and "/srv/app" not in r.text
        assert r.headers["x-request-id"] in r.json()["detail"]

    async def test_missing_api_key_is_a_clear_503(self, client):
        with patch("src.api.main.dispatch", AsyncMock(side_effect=LLMNotConfigured("no key"))):
            r = await client.post("/agent/run", json={"user_input": "hi"})
        assert r.status_code == 503 and "GOOGLE_API_KEY" in r.json()["detail"]

    async def test_user_text_is_not_written_to_error_logs(self, client):
        buf = io.StringIO()
        structlog.configure(
            processors=[structlog.processors.format_exc_info, structlog.processors.JSONRenderer()],
            logger_factory=structlog.PrintLoggerFactory(buf),
            cache_logger_on_first_use=False,
        )
        with patch("src.api.main.dispatch", AsyncMock(side_effect=RuntimeError("x"))):
            await client.post("/agent/run", json={"user_input": "my private medical question"})
        out = buf.getvalue()
        assert "run_agent_error" in out  # the error WAS logged (guards against a vacuous pass)
        assert "private medical" not in out


class TestRequestId:
    async def test_generated_when_absent(self, client):
        r = await client.get("/health")
        assert len(r.headers["x-request-id"]) == 32

    async def test_valid_inbound_id_is_honoured(self, client):
        r = await client.get("/health", headers={"X-Request-ID": "trace-abc_123.4"})
        assert r.headers["x-request-id"] == "trace-abc_123.4"

    @pytest.mark.parametrize("bad", ["x" * 200, "has space", 'quote"inject', "new\\nline"])
    async def test_unsafe_inbound_id_is_replaced(self, client, bad):
        r = await client.get("/health", headers={"X-Request-ID": bad})
        assert r.headers["x-request-id"] != bad and len(r.headers["x-request-id"]) == 32

    async def test_request_id_appears_in_log_lines(self, client):
        from src.logger import configure_logging

        buf = io.StringIO()
        import sys

        real, sys.stdout = sys.stdout, buf
        try:
            structlog.reset_defaults()
            configure_logging("INFO")
            await client.get("/health", headers={"X-Request-ID": "rid-42"})
        finally:
            sys.stdout = real
        lines = [json.loads(ln) for ln in buf.getvalue().splitlines() if ln.startswith("{")]
        req = next(ln for ln in lines if ln["event"] == "request")
        assert req["request_id"] == "rid-42" and req["path"] == "/health"
        assert req["logger"] == "src.api.main"  # real module name, not a constant


class TestBootWithoutApiKey:
    async def test_server_starts_and_serves_health_without_an_llm_key(self, monkeypatch):
        """Previously crashed at startup: the agents called get_llm() eagerly."""
        from src.api.main import app
        from src.llm_client import get_llm

        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        get_llm.cache_clear()

        async with app.router.lifespan_context(app):
            assert app.state.llm is None
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
                assert (await c.get("/health")).status_code == 200
                r = await c.post("/agent/run", json={"user_input": "find a contest"})
                assert r.status_code == 503
        app.state._state.clear()
