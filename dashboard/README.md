# Mission Control: dashboard for the AI Productivity Agent

A React + Vite front end for the agent's API: dispatch instructions, watch what the system
did, and approve or cancel the actions it held back for a human.

**Stack:** React 19, Vite, Framer Motion, CSS Modules. Fonts (Orbitron, IBM Plex) are
self-hosted through `@fontsource`, so the page makes no third-party requests.

| Left | Centre | Right |
|---|---|---|
| Counters by outcome (awaiting, confirmed, cancelled, failed), activity feed, endpoints | Agent terminal: type an instruction, read the response | Pending actions with a live expiry bar and Confirm / Undo. Emails held as suspected prompt injection are red, with the heuristics that fired. |

## Run it

No API key and no Gemini account needed: use the repo's offline demo API.

```bash
# terminal 1, from the repo root: the real API with scripted stand-ins
make serve-demo

# terminal 2
make dashboard          # = cd dashboard && npm install && npm run dev
```

Open <http://localhost:5173> and press **Connect**. Try, in order:

1. `Book the marathon`: a 5-hour contest is held for approval.
2. `Check my inbox and handle any meeting requests`: five emails triaged, one of them an
   injection attempt, which appears as a red **FLAGGED** card.
3. **Confirm** the marathon. Triage just accepted a design-review meeting inside its window, so
   the API refuses with a `409`. The dashboard shows the reason and clears the card.

Against a real deployment, enter its URL (or set `VITE_API_URL` at build time). If the server
sets `API_KEY`, paste it into the **API key** field; it is held in memory only and sent as
`X-API-Key`.

## How it talks to the API

Every assumption about the JSON lives in [`src/api/contract.js`](src/api/contract.js), as small
pure functions with unit tests. The backend test
[`tests/api/test_dashboard_contract.py`](../tests/api/test_dashboard_contract.py) reads that file
and fails if it references a field the API does not return. (The first version of this UI guessed
the shapes and silently rendered an empty queue.)

| Call | When |
|---|---|
| `GET /health`, `/metrics`, `/agent/pending` | on connect, every 10 s, and after every action |
| `POST /agent/run` | Run button / Enter. Sends the browser's IANA time zone as `user_timezone` |
| `POST /agent/confirm/{id}` | Confirm / Undo. `409`/`410`/`404` are shown with the server's explanation |

CORS: the API allows `http://localhost:5173` by default. For any other origin set
`CORS_ORIGINS` on the server.

## Scripts

```bash
npm run dev        # dev server on :5173
npm run build      # production build to dist/
npm run lint       # eslint
npm test           # vitest: unit tests for the API contract adapter
```
