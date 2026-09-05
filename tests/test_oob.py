"""Tests for Out-of-Band (OOB) Challenge Verification and Gateway Dispatch."""

from __future__ import annotations

import time

from kavach.serving.oob import OOBRegistry


def test_oob_issuance_and_simulated_gateway():
    registry = OOBRegistry()
    challenge = registry.issue(
        recipient_phone="+91 98765 43210",
        channel="sms",
        call_id="call_test_123",
        reason="Digital arrest detected",
    )

    assert challenge.id.startswith("oob_")
    assert len(challenge.token) == 6
    assert challenge.token.isdigit()
    assert challenge.channel == "sms"
    assert challenge.gateway == "simulated"
    assert challenge.delivery_id.startswith("del_")
    assert challenge.status == "DISPATCHED"
    assert "98" in challenge.masked_phone
    assert "10" in challenge.masked_phone


def test_oob_verification_success_burns_token():
    registry = OOBRegistry()
    challenge = registry.issue(
        recipient_phone="+91 99999 88888",
        channel="whatsapp",
        call_id="call_test_456",
    )

    # Correct code succeeds
    ok, msg, ch = registry.verify(challenge.id, challenge.token)
    assert ok is True
    assert "confirmed" in msg
    assert ch is not None
    assert ch.status == "VERIFIED"
    assert ch.verified_at is not None

    # Replay attempt fails because token was already consumed
    ok_replay, msg_replay, _ = registry.verify(challenge.id, challenge.token)
    assert ok_replay is False
    assert "already consumed" in msg_replay


def test_oob_verification_wrong_code():
    registry = OOBRegistry()
    challenge = registry.issue(
        recipient_phone="+91 91234 56789",
        channel="sms",
    )

    # Wrong code fails
    wrong_token = "000000" if challenge.token != "000000" else "111111"
    ok, msg, ch = registry.verify(challenge.id, wrong_token)
    assert ok is False
    assert "Incorrect" in msg
    assert ch.status == "DISPATCHED"


def test_oob_expiration():
    registry = OOBRegistry()
    challenge = registry.issue(
        recipient_phone="+91 91234 56789",
        channel="sms",
    )
    # Artificially expire the challenge
    challenge.issued_at = time.time() - 200
    assert challenge.is_expired is True

    ok, msg, ch = registry.verify(challenge.id, challenge.token)
    assert ok is False
    assert "expired" in msg.lower()
    assert ch.status == "EXPIRED"
