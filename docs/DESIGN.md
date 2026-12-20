# Design notes

How the system is put together, why it is shaped that way, and where it is still weak.

- [1. Architecture](#1-architecture)
- [2. Human-in-the-loop state machine](#2-human-in-the-loop-state-machine)
- [3. Security model](#3-security-model)
- [4. Concurrency and consistency](#4-concurrency-and-consistency)
- [5. Time and time zones](#5-time-and-time-zones)
- [6. Decision log](#6-decision-log)
- [7. Known limitations](#7-known-limitations)
- [8. How this was verified](#8-how-this-was-verified)

---

## 1. Architecture

```mermaid
flowchart LR
    U([Client]) -->|POST /agent/run| API[FastAPI<br/>auth · request-id · validation]
    API --> SUP{Supervisor<br/>LLM router<br/>confidence ≥ 0.6}
    SUP -->|CONTEST_AGENT| CA[Contest agent<br/>LangGraph]
    SUP -->|EMAIL_AGENT| EA[Email agent<br/>LangGraph]
    SUP -->|GENERAL| LLM[(Gemini)]
    SUP -->|low confidence| CL[Ask to clarify]

    CA --> CP[Codeforces + LeetCode<br/>deduplicated]
    CA -->|short contest| CAL[(Calendar<br/>SQLite)]
    CA -->|long contest| H[HITL manager]
    EA --> INB[Email adapter]
    EA -->|clean meeting| CAL
    EA -->|spam delete · flagged mail| H

    U -->|POST /agent/confirm/:id| H
    H -->|safe_schedule| CAL
```

| Layer | Responsibility |
|---|---|
| `src/api` | HTTP only: validation, auth, request correlation, mapping domain errors to status codes. |
| `src/supervisor.py` | Routes a natural-language request to an agent; below 0.6 confidence it asks instead of guessing. |
| `src/agents/*` | LangGraph pipelines. LLMs, adapters and the HITL manager are injected, so every path is testable without network. |
| `src/hitl.py` | The only place irreversible actions are executed, and only after a human decision. |
| `src/tools/*` | Adapters behind abstract base classes (calendar, email, contests). |
| `src/security.py`, `src/timeutil.py` | Cross-cutting rules for untrusted text and for time zones. |

All LLM calls go through `src/llm_client.py` and the model is resolved lazily, so the server boots (and serves `/health`, `/docs`) without an API key; `/agent/run` then answers `503`.

---

## 2. Human-in-the-loop state machine

```mermaid
stateDiagram-v2
    [*] --> REQUIRES_REVIEW: agent stages action
    REQUIRES_REVIEW --> EXECUTING: confirm (atomic claim)
    REQUIRES_REVIEW --> CANCELLED: undo
    REQUIRES_REVIEW --> EXPIRED: TTL elapsed
    EXECUTING --> CONFIRMED: action applied
    EXECUTING --> FAILED: slot taken meanwhile / adapter error
    CONFIRMED --> [*]
    CANCELLED --> [*]
    EXPIRED --> [*]
    FAILED --> [*]
```

Every arrow is one conditional `UPDATE … WHERE status = :expected`, i.e. a compare-and-swap done by the database. Two concurrent confirms race on `REQUIRES_REVIEW → EXECUTING`; exactly one wins and the other gets `409`. The action runs after the claim, outside its transaction, so a slow adapter never holds a write lock.

Confirming **re-checks the calendar**. A slot that was free when the action was staged can be taken before the human answers, so execution goes through `safe_schedule` (same lock and buffered overlap check as every other writer) and fails with `409` rather than double-booking.

Recorded trade-off: if the process dies while an action is `EXECUTING`, it stays there and cannot be retried automatically. That is deliberate (at-most-once beats a possible duplicate booking) and visible, not silent.

---

## 3. Security model

**Asset:** the owner's calendar and mailbox. **Adversary:** anyone who can send the owner an email (and, secondarily, whoever controls a contest title on a third-party API). Goal: make the agent book, reply, or delete on their behalf.

Prompt injection cannot be filtered away, so the design assumes **the model will sometimes be fooled** and limits what a fooled model can do. The test suite uses a deliberately gullible mock model for exactly this reason.

| # | Layer | Attack it stops | Where |
|---|---|---|---|
| 1 | **Instruction/data separation.** Instructions are a system message; sender/subject/body are NFKC-normalised, stripped of invisible/bidi/tag characters, length-capped, HTML-escaped and wrapped in tags. | Breaking out of the data block with `</email_body>` (incl. full-width look-alikes), invisible-text smuggling, token flooding. | `security.py`, `agents/email.py` |
| 2 | **Least-privilege output.** The model returns only `intent` + two strings (`EmailClassificationLLM`). It cannot set start/end, travel buffer, email id or recipient. | A hijacked model choosing its own slot, disabling the conflict buffer, or spoofing ids. The previous schema allowed all three. | `parsers.py` |
| 3 | **Deterministic validation.** The time *phrase* is parsed zone-aware by `dateparser`; it must be in the future and within `EMAIL_MAX_HORIZON_DAYS`; titles are sanitised; duration is fixed by policy. | Past/absurd dates, multi-day bookings, markup/control characters in event titles. | `agents/email.py` |
| 4 | **No model-written outbound text.** Replies are fixed templates; a decline never reveals what is on the calendar. | Using the agent to exfiltrate data or send attacker-chosen text to third parties; schedule disclosure. | `agents/email.py` |
| 5 | **Tripwire → human.** Heuristics (override phrases, role impersonation, label steering, concealment…) flag a message. Flagged mail is never auto-booked and never answered; a proposed meeting is staged for review and the reply is sent only after approval. | The cases where layers 1-4 are not enough. | `security.py`, `agents/email.py` |
| 6 | **Destructive actions are always HITL.** | Mass deletion via injected "spam" classification. | `hitl.py` |
| 7 | **At-most-once processing.** Each email is claimed by an `INSERT` on `UNIQUE(email_id)` before any side effect. | Re-runs and concurrent runs double-booking or double-replying; also stops a reply loop with the sender. | `db.py`, migration `0004` |
| 8 | **Blast radius.** `EMAIL_MAX_BATCH` per run, oldest first; one failing email never aborts the rest. | Cost/flooding attacks; one poison email blocking the inbox. | `agents/email.py` |

The contest agent applies the same idea to *facts*: the model only picks **which** candidate; start, duration, provider and id are copied from the provider's record (`ContestAgent._ground`). Otherwise a hallucinated start time is booked, and a short duration reported by the model (or swayed by a crafted contest title) can slip a 5-hour contest under the 4-hour approval threshold.

API surface: optional `X-API-Key` (constant-time compare), CORS limited to configured origins with credentials off, no exception text in responses (a request id instead), user text not written to error logs, `X-Request-ID` accepted only as a short safe token.

**Residual risk, stated plainly**

- The tripwire is a heuristic. A novel phrasing will pass it; layers 2-4 and 6 are what actually bound the damage. A message that evades it can still get an ordinary-looking meeting booked, because the sender legitimately controls the *time they ask for*. The damage is bounded by policy: one hour, in the future, within `EMAIL_MAX_HORIZON_DAYS`, never overlapping an existing event (plus buffer), at most `EMAIL_MAX_BATCH` per run, and visible on the owner's calendar. It cannot delete mail, cause attacker-written text to be sent, or touch events it does not overlap.
- The auth model is one shared key, not per-user identity.
- Contest titles are flattened before entering the prompt, but a title can still influence *which* real contest is picked (not its facts).

---

## 4. Concurrency and consistency

| Concern | Mechanism |
|---|---|
| Two writers booking the same slot | `CalendarAdapter._lock` (class-level `asyncio.Lock`) around check-then-write in `safe_schedule`. |
| Confirm racing confirm/undo | Compare-and-swap `UPDATE … WHERE status` (see §2). |
| Same email processed twice | `INSERT` claim on `UNIQUE(email_id)`. |
| Same contest added twice | Levenshtein de-duplication across providers, backed by `UNIQUE(external_id)`. |

The calendar lock is **per process**. That is why the container runs a single worker. Scaling out needs a database-level guarantee (see §7).

A testing note worth knowing: the suite's in-memory database uses `StaticPool`, i.e. *one* connection shared by every session. That is fine for functional tests, but it destroys transactional isolation (when one session closes, the pool rolls the shared connection back, silently discarding another session's uncommitted `UPDATE`). It initially made the compare-and-swap look broken. Race tests therefore use the `file_db` fixture: a real file-backed SQLite database with separate connections.

---

## 5. Time and time zones

- Users are identified by an **IANA zone** (`Asia/Kolkata`). Abbreviations are rejected at the API (`422`) because they are ambiguous.
- Relative expressions are resolved against the **user's local clock**. At 22:00 UTC it is already "tomorrow" in Kolkata; parsing against UTC would book the wrong day.
- `dateparser` silently reads "2pm **IST**" as Israel Standard Time (UTC+2). An abbreviation from {IST, CST, BST, AST, MST, ECT} is accepted only if it is a name of the *user's own* zone (so "IST" is fine for `Asia/Kolkata`, and means Israel for `Asia/Jerusalem`); otherwise the parse fails and the sender is asked to clarify. Never guessing is cheaper than a wrong meeting.
- Everything persisted or compared is **UTC**, normalised explicitly in the calendar adapter instead of relying on how a given SQLAlchemy/SQLite version serialises tz-aware values.

---

## 6. Decision log

| Decision | Why |
|---|---|
| `asyncio.gather` for parallel email classification instead of LangGraph `Send` | Fan-out via `Send` complicates state reduction; `gather` gives the same parallelism and keeps the read-only classify stage trivially side-effect free. |
| Classify (parallel, read-only) → reduce (sequential, only writer) | Meeting requests contend for slots, so arbitration must be ordered (FIFO by `received_at`); classification can be unordered. Keeps all writes in one auditable place. |
| Fixed reply templates | If the model never writes outbound text, prompt injection cannot be used to send attacker-chosen content to third parties. |
| Claim-then-act, at-most-once, no automatic retry of `failed` | A duplicate booking/reply is worse than a visible `failed` row a human can look at. |
| Tripwire downgrades to "ask a human" instead of dropping | False positives cost one click; silently discarding real mail would be worse. Verified on benign mail that contains words like "ignore" and "don't tell". |
| Typed HITL exceptions (still `ValueError` subclasses) | The API used to match substrings of error messages. Now it maps types; old callers keep working. |
| Model resolved lazily | A missing API key should degrade one endpoint, not prevent the server from booting. |

---

## 7. Known limitations

- **Single process.** The calendar lock is in-process. Horizontal scaling needs a database constraint, e.g. PostgreSQL `EXCLUDE USING gist (tstzrange(start_time, end_time) WITH &&)`, plus a Postgres-backed `DATABASE_URL`.
- **Email is a stub.** `StubEmailAdapter` serves a fixed inbox; `GmailEmailAdapter` is an unimplemented placeholder. The agent is written against the `EmailAdapter` interface, but no real mailbox has been exercised.
- **Pre-existing schema drift.** `alembic`'s autogenerate reports differences on the `event` table that predate this work (nullability of `end_time`/`source`, unique *index* vs *constraint* on `external_id`). Functionally harmless; left alone rather than risking a data-altering migration for a cosmetic mismatch.
- **Times shown to users are UTC** in agent messages, even though input is zone-aware.
- **Heuristic tripwire**, see §3.
- **Not verified here:** the Docker image build and Python 3.11 are exercised by CI only.

---

## 8. How this was verified

- The full suite runs against real code paths with mocked LLMs/HTTP (no network); race tests use real isolated connections.
- Each defensive layer in §3 was **mutation-checked**: disabling it on purpose (allow past dates, drop HTML escaping, drop NFKC normalisation, let the model set the buffer, skip the idempotency claim, leak the calendar in a decline, bypass auth, leak exception text, trust the model's contest facts) makes at least one test fail. Tests that cannot fail protect nothing.
- Bugs fixed in this version were first **reproduced** with throw-away probes (double-confirm created two events; confirm double-booked a taken slot; re-running triage answered "I'm already booked" to the sender whose meeting had just been booked; the server crashed at startup without an API key) and then pinned with regression tests.
- Migrations are applied, rolled back and re-applied in CI.
