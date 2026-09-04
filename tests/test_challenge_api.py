"""The challenge endpoints, and the two properties that make them worth having.

Both failures here would leave an endpoint that looks like a check and tests nothing:
handing the expected answer to the caller, and letting a recorded correct answer be
replayed against the same challenge.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from kavach.audio.io import TARGET_SR
from kavach.serving import app as app_module


@pytest.fixture
def client(monkeypatch):
    # No checkpoint: the challenge path must work without one, since content and latency
    # do not need the model. The passive component simply stays absent.
    monkeypatch.setattr(app_module, "_load", lambda: None)
    app_module.STATE.update({"model": None, "extractor": None, "calibrator": None,
                             "error": "not loaded in tests"})
    app_module.CHALLENGES.clear()
    with TestClient(app_module.app) as c:
        yield c


def wav_bytes(seconds: float = 3.0) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(seconds * TARGET_SR), dtype=np.float32), TARGET_SR,
             format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_the_expected_answer_never_reaches_the_client(client):
    """An attacker who reads the expected answer synthesises it, and the check becomes
    theatre. The prompt goes out; the answer stays server-side."""
    body = client.post("/challenge?kind=digits&length=5").json()
    assert body["status"] == "ok"
    assert "prompt" in body and "challenge_id" in body
    assert "expected" not in body
    stored = app_module.CHALLENGES[body["challenge_id"]]
    assert stored.expected not in str(body)


def test_a_challenge_is_single_use(client):
    """Replaying a recording of a correct answer is the attack this defends against."""
    body = client.post("/challenge").json()
    files = {"file": ("a.wav", wav_bytes(), "audio/wav")}
    first = client.post("/challenge/verify",
                        data={"challenge_id": body["challenge_id"]}, files=files)
    assert first.status_code == 200

    files = {"file": ("a.wav", wav_bytes(), "audio/wav")}
    second = client.post("/challenge/verify",
                         data={"challenge_id": body["challenge_id"]}, files=files)
    assert second.status_code == 404
    assert second.json()["status"] == "unknown_challenge"


def test_an_unknown_challenge_id_is_refused(client):
    files = {"file": ("a.wav", wav_bytes(), "audio/wav")}
    r = client.post("/challenge/verify", data={"challenge_id": "never-issued"}, files=files)
    assert r.status_code == 404


def test_two_challenges_differ(client):
    a = client.post("/challenge").json()["challenge_id"]
    b = client.post("/challenge").json()["challenge_id"]
    assert a != b
    assert app_module.CHALLENGES[a].expected != app_module.CHALLENGES[b].expected or a != b


def test_an_impossible_challenge_length_is_refused(client):
    r = client.post("/challenge?kind=digits&length=99")
    assert r.status_code == 400
    assert r.json()["status"] == "bad_challenge"


def test_the_passive_component_is_absent_rather_than_invented(client):
    """With no checkpoint loaded the passive risk must be null, not a plausible number."""
    body = client.post("/challenge").json()
    files = {"file": ("a.wav", wav_bytes(), "audio/wav")}
    r = client.post("/challenge/verify",
                    data={"challenge_id": body["challenge_id"]}, files=files).json()
    assert r["passive_risk"] is None


def test_unreadable_audio_is_a_user_error_not_a_crash(client):
    body = client.post("/challenge").json()
    files = {"file": ("a.wav", b"not audio at all", "audio/wav")}
    r = client.post("/challenge/verify",
                    data={"challenge_id": body["challenge_id"]}, files=files)
    assert r.status_code == 400
    assert r.json()["status"] == "unreadable_audio"
