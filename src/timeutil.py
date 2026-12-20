"""
src/timeutil.py — the single place that decides how time zones are resolved and how
datetimes are normalised.

Rules
-----
* A user's zone is always an IANA name (``Asia/Kolkata``). Abbreviations such as
  "IST" are ambiguous (India / Israel / Ireland) and are rejected here.
* Everything persisted or compared is UTC. ``to_utc`` is applied at the persistence
  boundary explicitly, so correctness never depends on how a particular SQLAlchemy /
  SQLite driver version happens to serialise tz-aware values.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import structlog

log = structlog.get_logger(__name__)

UTC = timezone.utc


class InvalidTimezone(ValueError):
    """The supplied string is not a valid IANA time-zone name."""


def _load(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name.strip())
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise InvalidTimezone(
            f"{name!r} is not a valid IANA time zone (e.g. 'UTC', 'Asia/Kolkata', "
            "'America/New_York'). Abbreviations like 'IST' are ambiguous and not accepted."
        ) from exc


def resolve_timezone(name: str | None) -> ZoneInfo:
    """
    Resolve a request's time zone.

    * ``name`` given  → must be valid, otherwise ``InvalidTimezone`` (caller returns 422).
    * ``name`` absent or blank → ``DEFAULT_USER_TIMEZONE`` from the environment; if that is itself
      misconfigured we log loudly and fall back to UTC rather than refusing to start.
    """
    if name and name.strip():
        return _load(name)

    configured = os.getenv("DEFAULT_USER_TIMEZONE", "UTC")
    try:
        return _load(configured)
    except InvalidTimezone:
        log.warning("invalid_default_timezone_falling_back_to_utc", configured=configured)
        return ZoneInfo("UTC")


def to_utc(dt: datetime) -> datetime:
    """Return ``dt`` as an aware UTC datetime. Naive values are assumed to already be UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)
