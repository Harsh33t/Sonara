"""What the operator console remembers between calls.

SQLite, because a call list drawn from nothing is a mock and a mock is not worth building.

**Raw audio is never written here, and neither is the transcript by default.** The storage
rule this project runs on is features and scores only, and a transcript is not audio but it
is still the content of somebody's phone call - held in a database it becomes a record of
what people said to their bank, which is a worse liability than the fraud it documents. So
what persists is the *evidence phrases* the markers actually matched, a handful of short
spans that justify the recommendation an operator was shown, and nothing else. Whole
transcripts are stored only when explicitly enabled, and the schema records which choice
was in force so a later reader knows what they are looking at.

A recommendation an operator cannot audit is worse than no recommendation, so the trade is
deliberate: enough to answer "why did it say that", not enough to reconstruct the call.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id                TEXT PRIMARY KEY,
    started_at        REAL NOT NULL,
    label             TEXT,
    duration_s        REAL,
    windows           INTEGER,
    speech_s          REAL,
    peak_risk         REAL,
    final_risk        REAL,
    band              TEXT,
    declared_at_s     REAL,
    challenge_verdict TEXT,
    challenge_detail  TEXT,
    semantic_level    TEXT,
    semantic_detail   TEXT,
    oob_detail        TEXT,
    stores_transcript INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS calls_started_at ON calls (started_at DESC);
"""


@dataclass
class CallRecord:
    """One call as the console shows it. No audio, and no transcript unless asked for."""

    id: str
    started_at: float
    label: str = ""
    duration_s: float | None = None
    windows: int | None = None
    speech_s: float | None = None
    peak_risk: float | None = None
    final_risk: float | None = None
    band: str | None = None
    declared_at_s: float | None = None
    challenge_verdict: str | None = None
    challenge_detail: dict | None = None
    semantic_level: str | None = None
    semantic_detail: dict | None = None
    oob_detail: dict | None = None
    stores_transcript: bool = False

    def as_dict(self) -> dict:
        data = {k: v for k, v in vars(self).items()}
        data["stores_transcript"] = bool(self.stores_transcript)
        return data


@dataclass
class CallStore:
    """Thin wrapper over SQLite. One connection per operation, so it is thread-safe enough
    for a demo server without holding a lock across a GPU call."""

    path: Path
    keep_transcripts: bool = False
    _ready: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA temp_store = MEMORY;")
            conn.executescript(SCHEMA)
            try:
                conn.execute("ALTER TABLE calls ADD COLUMN oob_detail TEXT")
            except sqlite3.OperationalError:
                pass
            conn.execute("PRAGMA user_version = 2")
        self._ready = True

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- writing ----------------------------------------------------------------------

    def record(self, **fields) -> CallRecord:
        """Insert or update one call safely without deleting conflicting rows."""
        record = CallRecord(
            id=fields.pop("id", None) or uuid.uuid4().hex[:12],
            started_at=fields.pop("started_at", None) or time.time(),
            stores_transcript=self.keep_transcripts,
            **fields,
        )
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO calls
                   (id, started_at, label, duration_s, windows, speech_s, peak_risk,
                    final_risk, band, declared_at_s, challenge_verdict, challenge_detail,
                    semantic_level, semantic_detail, stores_transcript)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET
                    label=excluded.label,
                    duration_s=excluded.duration_s,
                    windows=excluded.windows,
                    speech_s=excluded.speech_s,
                    peak_risk=excluded.peak_risk,
                    final_risk=excluded.final_risk,
                    band=excluded.band,
                    declared_at_s=excluded.declared_at_s,
                    challenge_verdict=COALESCE(excluded.challenge_verdict, calls.challenge_verdict),
                    challenge_detail=COALESCE(excluded.challenge_detail, calls.challenge_detail),
                    semantic_level=COALESCE(excluded.semantic_level, calls.semantic_level),
                    semantic_detail=COALESCE(excluded.semantic_detail, calls.semantic_detail),
                    oob_detail=COALESCE(excluded.oob_detail, calls.oob_detail)""",
                (
                    record.id,
                    record.started_at,
                    record.label,
                    record.duration_s,
                    record.windows,
                    record.speech_s,
                    record.peak_risk,
                    record.final_risk,
                    record.band,
                    record.declared_at_s,
                    record.challenge_verdict,
                    json.dumps(self._scrub(record.challenge_detail)) if record.challenge_detail else None,
                    record.semantic_level,
                    json.dumps(self._scrub(record.semantic_detail)) if record.semantic_detail else None,
                    int(record.stores_transcript),
                ),
            )
        return record

    def update_multisignal(
        self,
        call_id: str,
        challenge_verdict: str | None = None,
        challenge_detail: dict | None = None,
        semantic_level: str | None = None,
        semantic_detail: dict | None = None,
        oob_detail: dict | None = None,
    ) -> bool:
        """Fuse secondary signals (challenge outcome, semantic analysis, OOB verification) into an existing call record."""
        updates: list[str] = []
        params: list[object] = []

        if challenge_verdict is not None:
            updates.append("challenge_verdict = ?")
            params.append(challenge_verdict)
        if challenge_detail is not None:
            updates.append("challenge_detail = ?")
            params.append(json.dumps(self._scrub(challenge_detail)))
        if semantic_level is not None:
            updates.append("semantic_level = ?")
            params.append(semantic_level)
        if semantic_detail is not None:
            updates.append("semantic_detail = ?")
            params.append(json.dumps(self._scrub(semantic_detail)))
        if oob_detail is not None:
            updates.append("oob_detail = ?")
            params.append(json.dumps(oob_detail))

        if not updates:
            return False

        params.append(call_id)
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE calls SET {', '.join(updates)} WHERE id = ?",
                tuple(params),
            )
            return cursor.rowcount > 0

    def _scrub(self, detail: dict | None) -> dict | None:
        """Drop the transcript unless keeping it was an explicit choice.

        Evidence phrases stay: they are what lets an operator see why a call was flagged,
        and a recommendation nobody can audit is worse than none.
        """
        if detail is None:
            return None
        if self.keep_transcripts:
            return detail
        cleaned = dict(detail)
        for key in ("transcript", "heard", "summary", "benign_explanation"):
            cleaned.pop(key, None)
        return cleaned

    # -- reading ----------------------------------------------------------------------

    def _row(self, row: sqlite3.Row) -> CallRecord:
        data = dict(row)
        for key in ("challenge_detail", "semantic_detail", "oob_detail"):
            raw = data.get(key)
            data[key] = json.loads(raw) if raw else None
        data["stores_transcript"] = bool(data.get("stores_transcript"))
        return CallRecord(**data)

    def recent(self, limit: int = 50) -> list[CallRecord]:
        """Fetch recent calls with strict bounds enforcement (1 to 100)."""
        safe_limit = max(1, min(int(limit), 100))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM calls ORDER BY started_at DESC LIMIT ?", (safe_limit,)
            ).fetchall()
        return [self._row(r) for r in rows]

    def get(self, call_id: str) -> CallRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()
        return self._row(row) if row else None

    def delete(self, call_id: str) -> bool:
        """Delete one call record by ID."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM calls WHERE id = ?", (call_id,))
            return cursor.rowcount > 0

    def prune(self, max_age_days: int = 7, max_records: int = 1000) -> int:
        """Enforce data retention policy: prune old records beyond max_age_days and keep max_records."""
        cutoff = time.time() - (max_age_days * 86400)
        deleted = 0
        with self._connect() as conn:
            # Delete older than retention cutoff
            cur1 = conn.execute("DELETE FROM calls WHERE started_at < ?", (cutoff,))
            deleted += cur1.rowcount
            # Enforce ceiling limit
            cur2 = conn.execute(
                """DELETE FROM calls WHERE id NOT IN (
                    SELECT id FROM calls ORDER BY started_at DESC LIMIT ?
                )""",
                (max_records,),
            )
            deleted += cur2.rowcount
        return deleted

    def counts(self) -> dict[str, int]:
        """Band tallies for the console header."""
        with self._connect() as conn:
            rows = conn.execute("SELECT band, COUNT(*) AS n FROM calls GROUP BY band").fetchall()
        return {(r["band"] or "unscored"): r["n"] for r in rows}

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM calls")
