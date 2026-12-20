"""
src/tools/dateparser_util.py — time-zone-aware natural-language date parsing.

Why this is more than a thin wrapper
------------------------------------
1. Relative expressions ("tomorrow at 2pm") are resolved against the *user's local clock*,
   not the server's. At 22:00 UTC it is already "tomorrow" in Kolkata, so a UTC base would
   book the wrong day. We pass ``TIMEZONE=<IANA zone>`` and a local ``RELATIVE_BASE``.
2. Ambiguous zone abbreviations are never guessed. ``dateparser`` silently reads "2pm IST"
   as Israel Standard Time (+02:00). An abbreviation is accepted only if it is one of the
   *user's own* zone's names (so "IST" is fine for Asia/Kolkata); otherwise we return
   ``None`` and the caller asks the sender to clarify.
3. The result is always UTC-aware, ready to compare against and persist in the calendar.

Callers MUST handle ``None`` (unparseable / ambiguous) — the email agent turns it into
``NEEDS_CLARIFICATION``.
"""
from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

import dateparser
import structlog

from src.timeutil import UTC, resolve_timezone, to_utc

log = structlog.get_logger(__name__)

# Abbreviations that map to more than one real-world zone.
_AMBIGUOUS_ABBREVIATIONS = ("IST", "CST", "BST", "AST", "MST", "ECT")
_AMBIGUOUS_RE = re.compile(r"\b(" + "|".join(_AMBIGUOUS_ABBREVIATIONS) + r")\b", re.IGNORECASE)


def _zone_abbreviations(tz: ZoneInfo, year: int) -> set[str]:
    """Standard + daylight abbreviations a zone uses (e.g. {'CST','CDT'} for Chicago)."""
    return {
        name.upper()
        for month in (1, 7)
        if (name := datetime(year, month, 1, 12, tzinfo=tz).tzname())
    }


def _resolve_user_tz(user_now: datetime, user_tz: str | ZoneInfo | None) -> ZoneInfo:
    if isinstance(user_tz, ZoneInfo):
        return user_tz
    if user_tz:
        return resolve_timezone(user_tz)
    # No explicit zone: keep the caller's own tzinfo when it is a real IANA zone,
    # otherwise treat the base as UTC (deterministic, independent of environment).
    if isinstance(user_now.tzinfo, ZoneInfo):
        return user_now.tzinfo
    return ZoneInfo("UTC")


def parse(
    raw: str | None,
    user_now: datetime,
    user_tz: str | ZoneInfo | None = None,
) -> datetime | None:
    """
    Parse ``raw`` relative to the user's current time and zone.

    Args:
        raw:      Free-text time, e.g. "tomorrow at 2pm", "next Monday", "2026-05-01 14:00".
        user_now: The user's current instant (timezone-aware).
        user_tz:  IANA zone name (or ZoneInfo) the user lives in. Defaults to ``user_now``'s
                  own zone, else UTC.

    Returns:
        A UTC-aware datetime, or ``None`` if the text is empty, unparseable, or uses an
        ambiguous zone abbreviation that is not the user's own.
    """
    if not raw or not raw.strip():
        return None

    tz = _resolve_user_tz(user_now, user_tz)
    local_now = to_utc(user_now).astimezone(tz)

    text = raw
    match = _AMBIGUOUS_RE.search(text)
    if match:
        if match.group(1).upper() not in _zone_abbreviations(tz, local_now.year):
            log.info("dateparser_ambiguous_abbreviation", raw=raw, abbreviation=match.group(1))
            return None
        # The abbreviation agrees with the user's zone: drop it and parse as local time,
        # which also applies the correct DST rules for that date.
        text = _AMBIGUOUS_RE.sub("", text).strip()

    result = dateparser.parse(
        text,
        settings={
            "PREFER_DATES_FROM": "future",
            "RETURN_AS_TIMEZONE_AWARE": True,
            "TIMEZONE": tz.key,
            "RELATIVE_BASE": local_now.replace(tzinfo=None),
        },
    )

    if result is None:
        log.debug("dateparser_unresolvable", raw=raw)
        return None

    return to_utc(result) if result.tzinfo else result.replace(tzinfo=tz).astimezone(UTC)
