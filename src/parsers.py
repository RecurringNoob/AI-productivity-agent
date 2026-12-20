"""
src/parsers.py — All Pydantic schemas for LLM outputs and inter-layer DTOs.

Design Document Reference:
  §6.2 — Pydantic LLM Output Schemas (RoutingDecision, ContestSelectionResult, EmailClassification)
  §6.3 — DTOs (ContestDTO, EmailDTO, ConflictInfo)

ARCHITECTURE RULE: ALL LLM structured output schemas are defined here.
No schema definitions are allowed in agent or tool files.
LLM output schemas must contain only fields the model may legitimately decide.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

# ==============================================================================
# LLM Output Schemas — used with llm.with_structured_output(SchemaClass)
# Design Document §6.2
# ==============================================================================


class RoutingDecision(BaseModel):
    """
    Supervisor output — determines which sub-agent to dispatch to.

    If confidence < 0.6, the supervisor returns a clarifying question
    rather than routing. (Design Doc §8.1)
    """
    agent: Literal["CONTEST_AGENT", "EMAIL_AGENT", "GENERAL"]
    confidence: float = Field(ge=0.0, le=1.0)


class ContestSelectionResult(BaseModel):
    """
    Contest agent 'select' node output.
    Identifies which contest from the fetched list should be scheduled.
    """
    title: str
    start: datetime
    duration_hours: float
    provider: str                    # "codeforces" | "leetcode"


class EmailClassificationLLM(BaseModel):
    """
    The ONLY shape the email-classification model is allowed to return.

    Deliberately tiny (least privilege). The model reads attacker-controlled text, so it
    must not be able to influence anything that has side effects: there is no start/end,
    no buffer, no email id, no recipient. It copies a time *phrase* verbatim; resolving it
    to an instant, and deciding whether that instant is acceptable, is deterministic code.
    """
    intent: Literal["MEETING_REQUEST", "SPAM", "GENERAL", "NEEDS_CLARIFICATION"]
    meeting_title: str | None = None
    meeting_time_raw: str | None = None   # verbatim phrase from the body, e.g. "tomorrow at 2pm"


class EmailClassification(BaseModel):
    """
    Trusted, validated per-email result used by the reduce node.

    Built by the agent from ``EmailClassificationLLM`` + system-controlled facts; it is
    never produced directly by a model. Fields:

    - email_id / received_at:  from the EmailDTO (not the model)
    - intent:                  model-proposed, then possibly downgraded by guardrails
    - meeting_title:           model-extracted, sanitised and length-capped
    - meeting_time_raw:        model-copied phrase, length-capped
    - travel_buffer_minutes:   system policy (CALENDAR_TRAVEL_BUFFER_MINUTES), not the model
    - start / end:             set only by dateparser + guardrails, never by the model
    - injection_signals:       tripwire hits on the raw email; any hit => human review
    """
    email_id: str | None = None
    intent: Literal["MEETING_REQUEST", "SPAM", "GENERAL", "NEEDS_CLARIFICATION"]
    meeting_title: str | None = None
    meeting_time_raw: str | None = None
    travel_buffer_minutes: int = Field(default=15)
    received_at: datetime | None = None
    start: datetime | None = None
    end: datetime | None = None
    injection_signals: list[str] = Field(default_factory=list)


# ==============================================================================
# DTOs — Data Transfer Objects between tool and agent layers
# Design Document §6.3
# ==============================================================================


class ContestDTO(BaseModel):
    """
    Contest data returned by any ContestProvider implementation.
    Used by the contest agent 'search' node and passed to 'select'.
    """
    title: str
    start: datetime
    end: datetime
    provider: str           # "codeforces" | "leetcode"
    external_id: str        # Enforced by UNIQUE constraint on events.external_id


class EmailDTO(BaseModel):
    """
    Email data returned by any EmailAdapter implementation.
    received_at is used for FIFO arbitration in the email reduce node.
    (Design Doc §5.2 — Phase 2)
    """
    id: str
    sender: str
    subject: str
    body: str
    received_at: datetime   # Used for arbitration ordering in Phase 2 reduce node


class ConflictInfo(BaseModel):
    """
    Returned by CalendarAdapter.check_overlap when a scheduling conflict exists.
    buffer_applied is included for transparency in the API response.
    (Design Doc §6.3, §9.1)
    """
    conflicting_title: str
    conflicting_start: datetime
    conflicting_end: datetime
    buffer_applied: int     # Minutes — shows the user which buffer triggered the conflict
