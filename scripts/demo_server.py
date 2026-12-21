"""
The real FastAPI app, running fully offline.

    python -m scripts.demo_server        # or: make serve-demo
    open http://127.0.0.1:8000/docs

Same endpoints, same agents, same database code as production. Only the edges are swapped
(see ``scripts/standins.py``): a scripted model instead of Gemini, a fixed contest list, and a
fixed demo inbox with a prompt-injection attempt in it. Click "Try it out" in the docs:

    POST /agent/run   {"user_input": "Find me a Codeforces contest"}   -> auto-booked
    POST /agent/run   {"user_input": "Book the marathon"}              -> held for approval
    POST /agent/run   {"user_input": "Check my inbox"}                 -> triage, incl. the attack
    GET  /agent/pending                                                -> what is waiting for you
    POST /agent/confirm/{id}                                           -> approve or cancel

Run "Book the marathon" BEFORE "Check my inbox", then confirm the marathon: triage accepts a
design-review meeting inside the marathon's window, so the confirm is refused with a 409.

State lives in a temporary database that is discarded when the server stops.
"""
from __future__ import annotations

import os
import tempfile
from datetime import datetime

from scripts.standins import (
    DemoInbox,
    FixedContests,
    ScriptedModel,
    make_contests,
    make_inbox,
    today_base,
)


def stand_ins(base: datetime) -> dict:
    """Replacements for the three names ``src.api.main`` uses to reach the outside world."""
    return {
        "get_llm": lambda: ScriptedModel(base),
        "StubEmailAdapter": lambda: DemoInbox(make_inbox(base, with_design_review=True)),
        "AggregatingContestProvider": lambda providers: FixedContests(make_contests(base)),
    }


def main() -> None:
    # Always a throwaway database, never the developer's real DATABASE_URL.
    os.environ["DATABASE_URL"] = (
        os.getenv("DEMO_DATABASE_URL") or f"sqlite+aiosqlite:///{tempfile.mkdtemp()}/demo.db"
    )
    os.environ.setdefault("DEFAULT_USER_TIMEZONE", "UTC")

    import uvicorn

    import src.api.main as api  # imported after DATABASE_URL is set

    for name, replacement in stand_ins(today_base()).items():
        setattr(api, name, replacement)

    host, port = "127.0.0.1", int(os.getenv("PORT", "8000"))
    print(f"\n  Offline demo API  →  http://{host}:{port}/docs")
    print("  (scripted model, fixed contests, demo inbox; nothing leaves your machine)\n")
    uvicorn.run(api.app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
