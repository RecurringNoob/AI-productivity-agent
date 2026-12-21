"""
The dashboard (dashboard/) is a separate JavaScript project that reads this API's JSON.
Its first version guessed the field names and silently showed an empty queue and blank
metrics. These tests parse the dashboard's own source and fail if it references a field the
API does not actually define, so the two can no longer drift apart unnoticed.
"""
from __future__ import annotations

import re
from pathlib import Path

from src.api.main import app

DASH = Path(__file__).resolve().parents[2] / "dashboard" / "src"
SCHEMAS = app.openapi()["components"]["schemas"]


def referenced(file: Path, receiver: str) -> set[str]:
    """Field names accessed as `<receiver>.field` or `<receiver>?.field` in a JS file."""
    return set(re.findall(rf"\b{receiver}\??\.([a-z][a-z_]*)", file.read_text()))


def properties(model: str) -> set[str]:
    return set(SCHEMAS[model]["properties"])


def test_metrics_fields_the_dashboard_reads_exist():
    # Every `data.<field>` in contract.js is either a metrics counter or the `pending` wrapper
    # key checked below. No name-prefix filter: that would exempt exactly the guessed names.
    metric_fields = referenced(DASH / "api" / "contract.js", "data") - {"pending"}
    assert len(metric_fields) >= 6, "expected normalizeMetrics to read all six counters"
    assert metric_fields <= properties("MetricsResponse"), (
        f"dashboard reads {metric_fields - properties('MetricsResponse')} which /metrics does not return"
    )


def test_pending_list_is_wrapped_in_the_key_the_dashboard_unwraps():
    assert "pending" in properties("PendingListResponse")
    assert "pending" in referenced(DASH / "api" / "contract.js", "data")


def test_pending_card_fields_exist():
    used = referenced(DASH / "components" / "PendingPanel.jsx", "action")
    # `action_payload` is a defensive fallback for non-string descriptions, not an API field.
    api_fields = used - {"action_payload"}
    assert api_fields <= properties("PendingActionItem"), (
        f"card reads {api_fields - properties('PendingActionItem')} which /agent/pending does not return"
    )
    assert {"id", "description", "expires_at", "created_at"} <= api_fields


def test_request_and_response_fields_used_by_the_hook_exist():
    hook = (DASH / "hooks" / "useAgentAPI.js").read_text()
    for field in re.findall(r"\b(user_input|user_timezone)\b", hook):
        assert field in properties("RunRequest")
    for field in ("response", "agent_used", "pending_action_id"):
        assert field in properties("RunResponse")
        assert f"data.{field}" in hook
    assert "decision" in properties("ConfirmRequest")


def test_the_api_key_header_name_matches_what_the_server_expects():
    params = app.openapi()["paths"]["/agent/run"]["post"]["parameters"]
    assert {p["name"] for p in params if p["in"] == "header"} == {"x-api-key"}
    assert "'X-API-Key'" in (DASH / "api" / "contract.js").read_text()
