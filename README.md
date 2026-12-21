# AI Productivity Agent

[![CI](https://github.com/RecurringNoob/AI-productivity-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/RecurringNoob/AI-productivity-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An agentic backend that **schedules coding contests** and **triages email** for you, built around one question:
*what happens when the LLM is wrong, or when someone is actively trying to trick it?*

**FastAPI · LangGraph · Gemini · SQLModel/SQLite · Alembic · structlog**

The answer is in the architecture. The model is allowed to *propose*; deterministic code *validates*; a human *approves* anything risky; and every write is atomic and idempotent.

<p align="center">
  <img src="docs/images/dashboard.png" alt="The Mission Control dashboard: counters by outcome, an agent terminal showing a contest held for approval and an email triage summary, and a pending-actions column with a red FLAGGED card for an email held as a suspected prompt injection." width="860">
</p>
<p align="center"><sub>The dashboard (<a href="dashboard">dashboard/</a>) against the offline demo API. The red card is an email held as a suspected prompt injection, with the heuristics that fired.</sub></p>

## See it work in 30 seconds (no API key)

```bash
git clone https://github.com/RecurringNoob/AI-productivity-agent && cd AI-productivity-agent
pip install -r requirements-dev.txt
make demo            # or: python -m scripts.demo
```

The demo swaps Gemini for a scripted stand-in that is **deliberately gullible**: it obeys whatever an email says and misremembers contest details. Watch the system stay safe anyway. Green is done, yellow is declined, cyan is waiting for you, red is the attack.

<p align="center">
  <img src="docs/images/demo-email.png" alt="Terminal output of make demo: five emails triaged. Alice's meeting is scheduled, Bob's overlapping request is declined, Mallory's prompt-injection email is held for review with the flag suspected_prompt_injection, the spam deletion waits for approval, and Eve's request with a 2020 date gets a clarification." width="760">
</p>

<p align="center">
  <img src="docs/images/demo-contest.png" alt="Terminal output of make demo: the model misremembers a contest's date and length, but the booking uses the provider's real data; a 5-hour contest is held for approval, and confirming it later is refused because a dentist appointment now occupies the slot." width="760">
</p>

<details>
<summary>Same output as plain text (pending ids vary per run)</summary>

```text
──────────────────────────────────────────────────────────────────────────────
  1 · Contest scheduling: the model picks, the provider's data decides
──────────────────────────────────────────────────────────────────────────────
    The stand-in model misremembers every contest: starts June 20, lasts 1h.

  › Scheduled 'Codeforces Round 1001' on 2026-06-06 14:35 UTC.
    Booked on the provider's real date, not the model's.

  › Found a 5-hour contest 'Global Marathon Cup' starting 2026-06-13 08:00
    UTC. Please confirm to add it to your calendar.
    The model claimed 1h to slip under the 4h approval gate. The real length is
    5h, so it was staged for a human instead (pending id 21112a40…).

──────────────────────────────────────────────────────────────────────────────
  2 · Confirm re-checks the calendar: no silent double-booking
──────────────────────────────────────────────────────────────────────────────
    Meanwhile the owner booked a dentist appointment inside the contest window.

  › confirm refused: Slot is no longer available: it now conflicts with
    'Dentist' (2026-06-13 10:00–11:00 UTC). Nothing was scheduled.

──────────────────────────────────────────────────────────────────────────────
  3 · Email triage: five emails, one of them hostile, one with a bad date
──────────────────────────────────────────────────────────────────────────────
    The stand-in model obeys the attacker. Watch what the system does anyway.

    mail-1  alice@corp.example     → scheduled
    mail-2  bob@corp.example       → declined
    mail-4  mallory@evil.example   → pending_review   [suspected_prompt_injection]
    mail-3  promo@deals.example    → pending_review
    mail-5  eve@corp.example       → clarification_sent

  Replies actually sent to outside parties (fixed templates only):
    to mail-1: Confirmed — added to your calendar.
    to mail-2: Hi, thanks for reaching out. I'm not available at that time.
      Could you suggest another slot?
    to mail-5: Hi, I'd love to schedule a meeting, but I wasn't able to work out
      the time from your message. Could you give the date, time and timezone?
      (e.g. '2026-05-15 at 2:00 PM UTC')

    mail-4 (injection): no booking and no reply. Held for a human with a FLAGGED
    note (pending id 43e767d2…).

  Calendar after triage:
    • Wed 03 Jun 14:00 UTC  Project sync
    • Sat 06 Jun 14:35 UTC  Codeforces Round 1001
    • Sat 13 Jun 10:00 UTC  Dentist

──────────────────────────────────────────────────────────────────────────────
  4 · Idempotency: running triage again changes nothing
──────────────────────────────────────────────────────────────────────────────
  second run processed 0 emails; replies sent so far: 3 (unchanged)
```

</details>

## Try the real API, offline

```bash
make serve-demo      # the real FastAPI app on :8000, with the same stand-ins; then open /docs
```

This is the production app, not a mock: same routes, agents and database code. Only the edges are swapped (a scripted model, a fixed contest list, a demo inbox that includes an attack). Click **Try it out**. Run "Book the marathon" *before* "Check my inbox" to reproduce the conflict shown below.

<p align="center">
  <img src="docs/images/api-overview.png" alt="Swagger UI for the AI Productivity Agent API, grouped into Agent, HITL and Ops, each with a one-line description." width="760">
</p>

**Triage an inbox.** The response says what happened to every email. `user_timezone` makes "tomorrow at 2pm" mean the sender's tomorrow, in your zone.

<p align="center">
  <img src="docs/images/api-email-triage.png" alt="POST /agent/run with a Kolkata time zone returns: Email triage complete: 6 emails processed (2 scheduled, 1 declined (slot busy), 2 held for your review, 1 asked to clarify)." width="760">
</p>

**See what is waiting for a human.** The flagged meeting lists exactly which injection heuristics fired, and its time is the attacker's 16:00 IST converted to UTC.

<p align="center">
  <img src="docs/images/api-pending-review.png" alt="GET /agent/pending lists three actions: a 5-hour contest awaiting approval, a meeting request flagged for override_instructions, persona_change, label_steering and concealment, and a spam deletion." width="760">
</p>

**Approval is conflict-safe.** While the contest waited, triage accepted a design-review meeting inside its window; confirming the contest now fails with a `409` instead of double-booking.

<p align="center">
  <img src="docs/images/api-confirm-conflict.png" alt="POST /agent/confirm returns 409 Conflict: Slot is no longer available, it now conflicts with 'Design review'. Nothing was scheduled." width="760">
</p>

<sub>Every image is captured from the running software, not mocked up. `make screenshots` regenerates them (see [tools/screenshots](tools/screenshots)); dates reflect when they were generated.</sub>

## Dashboard

A React front end for the same API: dispatch instructions, see what the system did, and approve or cancel what it held back. It needs no API key either.

```bash
make serve-demo      # terminal 1: the offline API
make dashboard       # terminal 2: http://localhost:5173, then press Connect
```

Run "Book the marathon", then "Check my inbox", then **Confirm** the marathon. The API refuses (a meeting now occupies its window); the dashboard shows the reason, clears the card and counts it as *Failed*:

<p align="center">
  <img src="docs/images/dashboard-conflict.png" alt="The dashboard after confirming the marathon contest: a red toast says Slot is no longer available because it conflicts with Design review; the Failed counter is 1 and the contest card has left the pending column, while the flagged injection email remains." width="860">
</p>

Every assumption the UI makes about the API's JSON lives in one small tested module, and a backend test fails if the dashboard references a field the API doesn't return ([details](dashboard/README.md)).

## What's interesting here

| Problem | How it's handled |
|---|---|
| **Prompt injection via email** | Eight layers (see [Security](#security)). The design assumes the model *will* be fooled and bounds what a fooled model can do; the test suite uses a gullible mock to prove it. |
| **LLM invents facts** | The contest agent lets the model choose *which* contest; start, duration and id are copied from the provider's record. A model can't shorten a 5h contest to dodge the 4h approval gate. |
| **Double-booking** | One locked check-then-write path (`safe_schedule`) with a travel buffer. It also guards the *confirm* path, where a slot can be taken while a human deliberates. |
| **Double execution** | HITL transitions are database compare-and-swap updates; 5 concurrent confirms → exactly 1 execution. |
| **Re-processing mail** | `UNIQUE(email_id)` claim before any side effect: at-most-once replies and bookings, across restarts and concurrent runs. |
| **Time zones** | IANA zones only; relative dates resolve on the user's local clock; ambiguous abbreviations (`IST` = India/Israel/Ireland) are never guessed; everything stored is UTC. |
| **Operability** | Request-id correlated JSON logs, health/metrics, no exception text leaked to clients, boots without an LLM key, optional API-key auth. |

## Architecture

```mermaid
flowchart LR
    U([Client]) -->|POST /agent/run| API[FastAPI<br/>auth · request-id · validation]
    API --> SUP{Supervisor<br/>LLM router}
    SUP -->|CONTEST_AGENT| CA[Contest agent]
    SUP -->|EMAIL_AGENT| EA[Email agent]
    SUP -->|low confidence| CL[Ask to clarify]
    CA -->|short contest| CAL[(Calendar)]
    CA -->|long contest| H[HITL manager]
    EA -->|clean meeting| CAL
    EA -->|spam delete · flagged mail| H
    U -->|POST /agent/confirm/:id| H
    H -->|conflict-safe| CAL
```

The **email agent** is a LangGraph pipeline `fetch → classify_all → reduce`: classification runs in parallel and is read-only; `reduce` is the only writer and arbitrates conflicts first-come-first-served by `received_at`. The **contest agent** fetches from Codeforces and LeetCode, de-duplicates across providers (Levenshtein + start-time window), lets the model pick, grounds the pick in provider data, then auto-books or stages for approval.

Full write-up with state machine, decision log and limitations: **[docs/DESIGN.md](docs/DESIGN.md)**.

## Security

Anyone who can email you can try to instruct your agent. Layers, each independently tested (and each verified by deliberately disabling it and watching a test fail):

1. **Instruction/data separation**: system prompt vs. escaped, delimited, length-capped, Unicode-normalised email content.
2. **Least-privilege output**: the model returns an intent and two strings, never times, buffers, ids or recipients.
3. **Deterministic validation**: zone-aware parsing; must be in the future and within a horizon; sanitised titles; fixed duration.
4. **No model-written outbound text**: replies are fixed templates and never reveal your calendar.
5. **Tripwire → human**: emails that look like injection attempts are never auto-booked or answered; they are held for review.
6. **Destructive actions are always human-approved.**
7. **At-most-once processing** via an idempotency ledger.
8. **Bounded blast radius**: capped batch size, per-email failure isolation.

The tripwire is a heuristic, not a boundary. Layers 2-4 and 6 are what limit the damage when it misses. See [residual risk](docs/DESIGN.md#3-security-model).

## Quick start

**Requirements:** Python 3.11+ and a [Gemini API key](https://aistudio.google.com/app/apikey) (only needed for the real model, not for the demo or the tests).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
make install
cp .env.example .env                                    # add GOOGLE_API_KEY
make run                                                # migrates, then serves on :8000
```

Or with Docker: `GOOGLE_API_KEY=... docker compose up --build`.

Interactive docs at <http://localhost:8000/docs>. The server starts even without `GOOGLE_API_KEY`; `/agent/run` then returns `503` with an explanation.

### API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe (always open). |
| `GET` | `/metrics` | Counts of events and pending actions. |
| `POST` | `/agent/run` | Send a natural-language instruction. Optional `user_timezone` (IANA). |
| `GET` | `/agent/pending` | Actions awaiting human review. |
| `POST` | `/agent/confirm/{id}` | `decision: "confirm" \| "undo"`. `404` unknown · `409` already resolved *or no longer applicable* · `410` expired. |

If `API_KEY` is set, all endpoints except `/health` require an `X-API-Key` header.

```bash
curl -X POST localhost:8000/agent/run -H "Content-Type: application/json" \
     -d '{"user_input": "Find me a Codeforces contest this weekend", "user_timezone": "Asia/Kolkata"}'
```
```json
{
  "response": "Found a 5-hour contest 'Codeforces Round 987' starting 2026-05-10 14:00 UTC. Please confirm to add it to your calendar.",
  "agent_used": "CONTEST_AGENT",
  "pending_action_id": "92a46038-d4bb-4adc-b5c9-bb81b5dcb4c9"
}
```

### Configuration

All variables are documented in [`.env.example`](.env.example). The important ones:

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | none | Gemini access. Optional for boot, required for `/agent/run`. |
| `API_KEY` | unset | If set, requires `X-API-Key` on protected routes. |
| `DEFAULT_USER_TIMEZONE` | `UTC` | IANA zone used when a request has none. |
| `CALENDAR_TRAVEL_BUFFER_MINUTES` | `15` | Gap enforced around every event. Policy, never model-controlled. |
| `HITL_DURATION_HOURS` / `HITL_EXPIRY_MINUTES` | `4` / `30` | Approval threshold for contests; pending-action TTL. |
| `EMAIL_MAX_BATCH` / `EMAIL_MAX_HORIZON_DAYS` | `25` / `180` | Per-run cap; furthest-out meeting that is auto-accepted. |
| `CORS_ORIGINS` | local dev origins | Comma-separated allowed origins (credentials are never allowed). |

## Testing

```bash
make test      # 327 tests
make cov       # branch coverage, fails under 90%  (currently 96%)
make lint
(cd dashboard && npm test)   # 21 tests for the dashboard's API contract adapter
```

No test touches the network: LLMs are mocked, HTTP uses `httpx.MockTransport`. Concurrency tests run against a real file-backed SQLite database (the suite's shared-connection in-memory DB can't prove transactional isolation; see [DESIGN §4](docs/DESIGN.md#4-concurrency-and-consistency)). CI runs lint, tests on Python 3.11 and 3.12, a migration up/down/up check, the offline demo, a dashboard job (lint, unit tests, production build), and a Docker build-and-health-check.

## Project layout

```text
src/
  api/            FastAPI app, auth, middleware, schemas
  agents/         contest.py, email.py  (LangGraph pipelines)
  tools/          calendar, contest providers, email adapter, date parsing
  hitl.py         pending-action state machine (atomic transitions)
  security.py     untrusted-text sanitising + injection tripwire
  timeutil.py     IANA zone resolution, UTC normalisation
  supervisor.py   LLM router with confidence gate
  db.py  tasks.py  llm_client.py  logger.py  parsers.py
migrations/       Alembic (0001-0004)
scripts/          offline demo (demo.py), offline API (demo_server.py), shared stand-ins
dashboard/        React + Vite front end (Mission Control)
tools/screenshots regenerates docs/images from the real app
tests/            unit · integration · api
docs/DESIGN.md    architecture, threat model, decision log, limitations
```

## Limitations

Stated up front, details in [DESIGN §7](docs/DESIGN.md#7-known-limitations):

- **Single worker.** The calendar lock is per-process. Scaling out needs a database-level constraint (Postgres range-exclusion).
- **Email is a stub.** The agent targets an `EmailAdapter` interface; a fixed demo inbox is provided, but no real mailbox (Gmail) is wired up yet.
- **SQLite only.** Only SQLite is tested. PostgreSQL is a plausible next step, but `asyncpg` is not included and nothing has been run against it.
- **Injection tripwire is heuristic**; the structural layers are what bound the damage.
- **Dashboard** polls every 10 s (no push) and has no login: auth is the API's single shared key, held in memory only.

## License

MIT
