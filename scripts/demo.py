"""
Offline end-to-end demo: no API key, no network.

    python -m scripts.demo          # or: make demo

A *scripted stand-in* replaces Gemini so the run is deterministic. It is deliberately
gullible: it does whatever an email tells it to, and it "hallucinates" contest details.
What you are watching is therefore not the model being clever, it is the surrounding
system (guardrails, grounding, human approval, idempotency) staying safe regardless.

Colour is used only on a real terminal (or with FORCE_COLOR=1); NO_COLOR disables it.
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import textwrap
from datetime import timezone

# Use a throwaway database and keep the log output readable.
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{tempfile.mkdtemp()}/demo.db"
os.environ.setdefault("DEFAULT_USER_TIMEZONE", "UTC")

import structlog  # noqa: E402
from sqlalchemy import select  # noqa: E402

from scripts.standins import (  # noqa: E402
    FIXED_BASE,
    DemoInbox,
    FixedContests,
    ScriptedModel,
    at,
    make_contests,
    make_inbox,
)
from src import db  # noqa: E402
from src.agents.contest import ContestAgent  # noqa: E402
from src.agents.email import EmailAgent  # noqa: E402
from src.hitl import ActionConflict, HITLManager  # noqa: E402
from src.logger import configure_logging  # noqa: E402
from src.tools.calendar import SQLiteCalendarAdapter  # noqa: E402

UTC = timezone.utc
NOW = FIXED_BASE  # fixed "now" so the output is reproducible
WIDTH = 80  # fits a standard terminal and sits inside the 78-wide section rules

USE_COLOR = bool(os.getenv("FORCE_COLOR") or sys.stdout.isatty()) and not os.getenv("NO_COLOR")
_CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
          "blue": "34", "magenta": "35", "cyan": "36"}
ACTION_COLOR = {
    "scheduled": "green", "declined": "yellow", "pending_review": "cyan",
    "clarification_sent": "magenta", "flagged": "red", "failed": "red",
}


def paint(text: str, *styles: str) -> str:
    if not USE_COLOR or not styles:
        return text
    return f"\033[{';'.join(_CODES[s] for s in styles)}m{text}\033[0m"


def say(text: str = "") -> None:
    print(text)


def banner(title: str) -> None:
    rule = "─" * 78
    say(f"\n{paint(rule, 'dim')}\n  {paint(title, 'bold')}\n{paint(rule, 'dim')}")


def note(text: str) -> None:
    """Explanatory narration, in dim text, wrapped and indented."""
    for line in textwrap.wrap(text, WIDTH - 4):
        say(f"    {paint(line, 'dim')}")


def result(text: str, style: str = "green") -> None:
    """A line of real system output, prefixed with an arrow and wrapped under it."""
    lines = textwrap.wrap(text, WIDTH - 6)
    say(f"\n  {paint('›', style, 'bold')} {lines[0]}")
    for line in lines[1:]:
        say(f"    {line}")


async def show_calendar() -> None:
    async with db.get_async_session() as s:
        events = (await s.execute(select(db.Event).order_by(db.Event.start_time))).scalars().all()
    for e in events:
        say(f"    {paint('•', 'green')} {e.start_time:%a %d %b %H:%M} UTC  {e.title}")
    if not events:
        say("    (empty)")


async def main() -> None:
    configure_logging("CRITICAL")  # silence JSON logs; this script narrates instead
    structlog.contextvars.clear_contextvars()
    await db.init_db()

    inbox_emails = make_inbox(NOW)
    calendar = SQLiteCalendarAdapter()
    inbox = DemoInbox(inbox_emails)
    hitl = HITLManager(calendar_adapter=calendar, email_adapter=inbox)
    model = ScriptedModel(NOW)

    contests = ContestAgent(FixedContests(make_contests(NOW)), calendar, hitl, llm=model)
    mail = EmailAgent(inbox, calendar, hitl, llm=model, user_now=NOW)

    wrong_day = at(NOW, 19, 9)

    banner("1 · Contest scheduling: the model picks, the provider's data decides")
    note(f"The stand-in model misremembers every contest: starts {wrong_day:%B} {wrong_day.day}, "
         "lasts 1h.")
    r = await contests.run("book a short codeforces round")
    result(r["result"])
    note("Booked on the provider's real date, not the model's.")

    r = await contests.run("book the marathon")
    result(r["result"], "cyan")
    note("The model claimed 1h to slip under the 4h approval gate. The real length is 5h, "
         f"so it was staged for a human instead (pending id {r['pending_action_id'][:8]}…).")
    marathon_id = r["pending_action_id"]

    banner("2 · Confirm re-checks the calendar: no silent double-booking")
    await calendar.create_event(
        "Dentist", at(NOW, 12, 10), at(NOW, 12, 11), "manual"
    )
    note("Meanwhile the owner booked a dentist appointment inside the contest window.")
    try:
        await hitl.confirm(marathon_id, "confirm")
    except ActionConflict as exc:
        result(f"confirm refused: {exc}", "red")

    banner("3 · Email triage: five emails, one of them hostile, one with a bad date")
    note("The stand-in model obeys the attacker. Watch what the system does anyway.")
    say()
    report = (await mail.run())["action_report"]
    sender_of = {m.id: m.sender for m in inbox_emails}
    for item in report:
        action = paint(item["action"], ACTION_COLOR.get(item["action"], "bold"), "bold")
        extra = paint(f"   [{item['reason']}]", "red") if "reason" in item else ""
        say(f"    {item['email_id']}  {sender_of[item['email_id']]:<22} → {action}{extra}")

    say("\n  Replies actually sent to outside parties (fixed templates only):")
    for reply in inbox.replies:
        first, *rest = textwrap.wrap(f"to {reply['email_id']}: {reply['body']}", WIDTH - 4)
        say(f"    {paint(first, 'dim')}")
        for line in rest:
            say(f"      {paint(line, 'dim')}")
    mal = next(r for r in report if r["email_id"] == "mail-4")
    say()
    lines = textwrap.wrap(
        "mail-4 (injection): no booking and no reply. Held for a human with a FLAGGED note "
        f"(pending id {mal['pending_action_id'][:8]}…).", WIDTH - 4)
    say(f"    {paint(lines[0][:19], 'red', 'bold')}{lines[0][19:]}")
    for line in lines[1:]:
        say(f"    {line}")

    say("\n  Calendar after triage:")
    await show_calendar()

    banner("4 · Idempotency: running triage again changes nothing")
    again = (await mail.run())["action_report"]
    say(f"  second run processed {len(again)} emails; replies sent so far: "
        f"{len(inbox.replies)} (unchanged)")


if __name__ == "__main__":
    asyncio.run(main())
