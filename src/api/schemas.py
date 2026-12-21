"""
src/api/schemas.py — Pydantic request / response models for the REST API.

Design Document Reference: Section 10 (API Contract)

All HTTP-level validation is handled here. Domain schemas (RoutingDecision etc.)
live in src/parsers.py and are NEVER exposed directly as API response types.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.timeutil import InvalidTimezone, resolve_timezone

# ==============================================================================
# POST /agent/run
# ==============================================================================


class RunRequest(BaseModel):
    """Body for POST /agent/run."""

    user_input: str = Field(
        min_length=1,
        max_length=2000,
        description="The user's natural-language request.",
    )
    user_timezone: str | None = Field(
        default=None,
        description=(
            "IANA time zone of the user, e.g. 'Asia/Kolkata'. Relative times in emails "
            "('tomorrow at 2pm') are resolved against this zone. Defaults to the server's "
            "DEFAULT_USER_TIMEZONE. Abbreviations such as 'IST' are rejected as ambiguous."
        ),
    )

    @field_validator("user_timezone")
    @classmethod
    def _valid_iana_zone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return resolve_timezone(value).key
        except InvalidTimezone as exc:
            raise ValueError(str(exc)) from None

    model_config = {"json_schema_extra": {"example": {"user_input": "Find me a Codeforces contest this weekend"}}}


class RunResponse(BaseModel):
    """Response for POST /agent/run."""

    response:          str
    agent_used:        str
    pending_action_id: str | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "response": "Scheduled 'CF Round 987' on 2026-05-10 14:00 UTC.",
                "agent_used": "CONTEST_AGENT",
                "pending_action_id": None,
            }
        }
    }


# ==============================================================================
# POST /agent/confirm/{action_id}
# ==============================================================================


class ConfirmRequest(BaseModel):
    """Body for POST /agent/confirm/{action_id}."""

    decision: Literal["confirm", "undo"] = Field(
        description="'confirm' executes the staged action; 'undo' cancels it."
    )


class ConfirmResponse(BaseModel):
    """Response for POST /agent/confirm/{action_id}."""

    action_id: str
    status:    str   # CONFIRMED | CANCELLED
    message:   str


# ==============================================================================
# GET /agent/pending
# ==============================================================================


class PendingActionItem(BaseModel):
    """Single pending action entry in the list response."""

    id:          str
    action_type: str
    description: str
    status:      str
    expires_at:  datetime
    created_at:  datetime


class PendingListResponse(BaseModel):
    """Response for GET /agent/pending."""

    pending: list[PendingActionItem]
    count:   int


# ==============================================================================
# Error response (used by HTTPException handlers, informational only)
# ==============================================================================


class ErrorResponse(BaseModel):
    detail: str


# ==============================================================================
# GET /metrics
# ==============================================================================


class MetricsResponse(BaseModel):
    """Response for GET /metrics — lightweight operational snapshot."""

    pending_requires_review: int = Field(description="Actions awaiting user confirmation.")
    pending_expired:         int = Field(description="Actions that expired without confirmation.")
    pending_confirmed:       int = Field(default=0, description="Actions a human approved and that were applied.")
    pending_cancelled:       int = Field(default=0, description="Actions a human cancelled (undo).")
    pending_failed:          int = Field(default=0, description="Approved actions that could not be applied (e.g. slot taken meanwhile).")
    events_total:            int = Field(description="Total calendar events in the DB.")

