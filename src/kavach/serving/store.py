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
            conn.executescript(SCHEMA)
        self._ready = True

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- writing ----------------------------------------------------------------------

    def record(self, **fields) -> CallRecord:
        """Insert one call. `challenge_detail` and `semantic_detail` are JSON blobs."""
        record = CallRecord(
            id=fields.pop("id", None) or uuid.uuid4().hex[:12],
            started_at=fields.pop("started_at", None) or time.time(),
            stores_transcript=self.keep_transcripts,
            **fields,
        )
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO calls
                   (id, started_at, label, duration_s, windows, speech_s, peak_risk,
                    final_risk, band, declared_at_s, challenge_verdict, challenge_detail,
                    semantic_level, semantic_detail, stores_transcript)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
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
                    json.dumps(self._scrub(record.challenge_detail)),
                    record.semantic_level,
                    json.dumps(self._scrub(record.semantic_detail)),
                    int(record.stores_transcript),
                ),
            )
        return record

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
        for key in ("challenge_detail", "semantic_detail"):
            raw = data.get(key)
            data[key] = json.loads(raw) if raw else None
        data["stores_transcript"] = bool(data.get("stores_transcript"))
        return CallRecord(**data)

    def recent(self, limit: int = 50) -> list[CallRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM calls ORDER BY started_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row(r) for r in rows]

    def get(self, call_id: str) -> CallRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()
        return self._row(row) if row else None

    def counts(self) -> dict[str, int]:
        """Band tallies for the console header."""
        with self._connect() as conn:
            rows = conn.execute("SELECT band, COUNT(*) AS n FROM calls GROUP BY band").fetchall()
        return {(r["band"] or "unscored"): r["n"] for r in rows}

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM calls")
