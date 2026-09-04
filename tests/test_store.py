"""What the console remembers, and what it deliberately forgets.

The rule this project runs on is features and scores, never raw audio. A transcript is not
audio, but it is still what somebody said to their bank, and a database full of those is a
worse liability than the fraud it documents. So the test that matters most here is the one
asserting the transcript is gone by default while the evidence that justifies a
recommendation survives - an operator who cannot audit a flag is worse served than one who
never saw it.
"""

from __future__ import annotations

import pytest

from kavach.serving.store import CallStore


@pytest.fixture
def store(tmp_path):
    return CallStore(tmp_path / "calls.db")


def semantic_detail():
    return {
        "level": "high",
        "transcript": "transfer fifty thousand and don't tell anyone",
        "summary": "asks for a transfer under pressure",
        "benign_explanation": "a relative in a genuine hurry",
        "patterns": {"families": ["payment", "secrecy"],
                     "markers": [{"family": "payment", "evidence": ["transfer"]}]},
    }


# -- what it forgets --------------------------------------------------------------------


def test_the_transcript_is_dropped_by_default(store):
    call = store.record(band="ELEVATED", semantic_level="high",
                        semantic_detail=semantic_detail())
    stored = store.get(call.id)
    assert "transcript" not in stored.semantic_detail
    assert "summary" not in stored.semantic_detail
    assert "benign_explanation" not in stored.semantic_detail
    assert stored.stores_transcript is False


def test_the_evidence_that_justifies_the_flag_survives(store):
    """A recommendation an operator cannot audit is worse than no recommendation."""
    call = store.record(semantic_level="high", semantic_detail=semantic_detail())
    detail = store.get(call.id).semantic_detail
    assert detail["patterns"]["families"] == ["payment", "secrecy"]
    assert detail["patterns"]["markers"][0]["evidence"] == ["transfer"]


def test_keeping_transcripts_is_possible_and_recorded_as_a_choice(tmp_path):
    """A later reader must be able to tell which policy was in force."""
    store = CallStore(tmp_path / "c.db", keep_transcripts=True)
    call = store.record(semantic_level="high", semantic_detail=semantic_detail())
    stored = store.get(call.id)
    assert stored.semantic_detail["transcript"].startswith("transfer")
    assert stored.stores_transcript is True


def test_no_audio_column_exists_at_all(store):
    """Not a policy that can be forgotten - there is nowhere to put it."""
    from kavach.serving.store import SCHEMA
    lowered = SCHEMA.lower()
    for forbidden in ("audio", "waveform", "pcm", "samples", "blob"):
        assert forbidden not in lowered


# -- what it remembers ------------------------------------------------------------------


def test_a_call_round_trips(store):
    call = store.record(label="avi_03.wav", duration_s=37.1, windows=35,
                        peak_risk=0.343, band="NO ACTION")
    stored = store.get(call.id)
    assert stored.label == "avi_03.wav"
    assert stored.peak_risk == pytest.approx(0.343)
    assert stored.band == "NO ACTION"


def test_recent_calls_come_back_newest_first(store):
    for i in range(5):
        store.record(label=f"call-{i}", started_at=1000.0 + i)
    labels = [c.label for c in store.recent()]
    assert labels == ["call-4", "call-3", "call-2", "call-1", "call-0"]


def test_recent_respects_its_limit(store):
    for i in range(10):
        store.record(label=f"c{i}", started_at=float(i))
    assert len(store.recent(limit=3)) == 3


def test_an_unknown_call_is_none_not_an_error(store):
    assert store.get("does-not-exist") is None


def test_band_counts_feed_the_header(store):
    store.record(band="NO ACTION")
    store.record(band="NO ACTION")
    store.record(band="ELEVATED")
    assert store.counts() == {"NO ACTION": 2, "ELEVATED": 1}


def test_ids_are_unique_without_being_supplied(store):
    ids = {store.record(label=str(i)).id for i in range(50)}
    assert len(ids) == 50


def test_all_three_signals_live_on_one_record(store):
    """The console's whole point: one call, every signal beside the others."""
    call = store.record(
        band="ELEVATED", peak_risk=0.86,
        challenge_verdict="FAILED",
        challenge_detail={"content_score": 0.2, "onset_s": 4.1},
        semantic_level="high", semantic_detail=semantic_detail(),
    )
    stored = store.get(call.id)
    assert stored.band == "ELEVATED"
    assert stored.challenge_verdict == "FAILED"
    assert stored.semantic_level == "high"


def test_the_store_survives_being_reopened(tmp_path):
    path = tmp_path / "calls.db"
    first = CallStore(path)
    call = first.record(label="persisted", band="ELEVATED")
    reopened = CallStore(path)
    assert reopened.get(call.id).label == "persisted"
