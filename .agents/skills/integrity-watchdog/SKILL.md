---
name: integrity-watchdog
description: >
  System integrity and code quality watchdog. Automatically audits SQLite database
  health (WAL mode, PRAGMA integrity, schema), checks for mismatched/orphaned API
  endpoints between frontend and backend, and audits code quality standards.
trigger: /integrity-watchdog
---

# /integrity-watchdog

Autonomous watchdog for system integrity, database consistency, endpoint parity, and code quality.

## When to Run

Run this skill:
1. Whenever modifying database schemas (`store.py`, `calls.db`).
2. Whenever adding, modifying, or deleting API routes in backend (`src/kavach/serving/app.py`).
3. Whenever changing frontend API clients (`frontend/src/lib/api.ts`, `websocket.ts`, `webrtc.ts`).
4. Prior to committing code or pushing releases to guarantee zero regressions.

## Command

Execute the automated system watchdog directly:

```bash
uv run python scripts/audit_integrity.py
```

## What It Audits

### 1. Database Health
- **Integrity**: Runs `PRAGMA integrity_check` and `PRAGMA foreign_key_check`.
- **Concurrency**: Asserts Write-Ahead Logging (`PRAGMA journal_mode=WAL`) and `busy_timeout`.
- **Schema & Indexes**: Validates presence of `calls` table, column types, and timestamp index `calls_started_at`.
- **Data Hygiene**: Confirms no raw audio or unauthorized transcripts are stored.

### 2. API Endpoint & Client Parity
- Extracts all `@app.get`, `@app.post`, `@app.delete`, `@app.websocket` endpoints in `app.py`.
- Extracts all `fetch`, `apiClient`, and `WebSocket` calls across `frontend/src/`.
- Cross-references each frontend request path and HTTP method against backend handlers.
- Flags any:
  - 404 / Missing endpoints.
  - HTTP method mismatches (e.g., frontend sends POST where backend expects GET).
  - Path parameter mismatches (e.g., `/call/{call_id}`).

### 3. Code Quality Standards
- Runs `uv run ruff check src tests scripts` to ensure zero unused imports, dead code, or styling violations.
- Runs `tsc -b` in `frontend/` to verify strict TypeScript typing.
- Runs backend test suites (`pytest`) to guarantee zero behavioral regressions.

## Remediation Protocol

- If database check fails: inspect `src/kavach/serving/store.py` and run SQLite VACUUM/re-index.
- If endpoint mismatch detected: align method and path in `frontend/src/lib/api.ts` or add route in `app.py`.
- If code quality check fails: run `uv run ruff check --fix` and resolve any remaining linter issues.
