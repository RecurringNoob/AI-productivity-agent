"""The API documents every error it can actually return (what /docs shows to a reader)."""
from __future__ import annotations

import pytest

from src.api.main import app

SCHEMA = app.openapi()


@pytest.mark.parametrize(
    ("method", "path", "codes"),
    [
        ("post", "/agent/run", {"200", "401", "422", "500", "503"}),
        ("post", "/agent/confirm/{action_id}", {"200", "401", "404", "409", "410", "422"}),
        ("get", "/agent/pending", {"200", "401"}),
        ("get", "/metrics", {"200", "401"}),
    ],
)
def test_error_responses_are_documented(method, path, codes):
    documented = set(SCHEMA["paths"][path][method]["responses"])
    assert codes <= documented, f"{path} is missing {codes - documented}"


def test_error_bodies_share_one_schema():
    ref = SCHEMA["paths"]["/agent/confirm/{action_id}"]["post"]["responses"]["409"]["content"][
        "application/json"
    ]["schema"]["$ref"]
    assert ref.endswith("/ErrorResponse")
    assert SCHEMA["components"]["schemas"]["ErrorResponse"]["required"] == ["detail"]


def test_health_stays_undocumented_for_auth_because_it_is_open():
    assert "401" not in SCHEMA["paths"]["/health"]["get"]["responses"]
