"""Integration tests for Out-of-Band (OOB) and Cybercrime Dossier endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from kavach.serving import app as app_module
from kavach.serving.oob import OOB_MANAGER


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "_load", lambda: None)
    app_module.STATE.update(
        {"model": None, "extractor": None, "calibrator": None, "error": "test_mode"}
    )
    with TestClient(app_module.app) as c:
        yield c


def test_oob_dispatch_and_verify_flow(client):
    # 1. Dispatch challenge
    dispatch_res = client.post(
        "/actions/dispatch-oob",
        json={
            "recipient_phone": "+91 98765 43210",
            "channel": "sms",
            "call_id": "call_flow_test",
            "reason": "Suspected KYC Fraud",
        },
    )
    assert dispatch_res.status_code == 200
    data = dispatch_res.json()
    assert data["status"] == "ok"
    assert data["demo_mode"] is True
    challenge = data["challenge"]
    assert challenge["channel"] == "sms"
    assert challenge["gateway"] == "simulated"
    challenge_id = challenge["id"]
    token = challenge["token"]  # Supplied in demo mode for operator testing

    # 2. Verify with wrong token fails
    wrong_res = client.post(
        "/actions/verify-oob",
        json={
            "challenge_id": challenge_id,
            "token": "000000" if token != "000000" else "111111",
            "call_id": "call_flow_test",
        },
    )
    assert wrong_res.status_code == 200
    wrong_data = wrong_res.json()
    assert wrong_data["status"] == "failed"
    assert wrong_data["verified"] is False

    # 3. Verify with correct token succeeds
    verify_res = client.post(
        "/actions/verify-oob",
        json={
            "challenge_id": challenge_id,
            "token": token,
            "call_id": "call_flow_test",
        },
    )
    assert verify_res.status_code == 200
    verify_data = verify_res.json()
    assert verify_data["status"] == "ok"
    assert verify_data["verified"] is True
    assert "Identity possession confirmed" in verify_data["message"]

    # 4. Replay verification is rejected
    replay_res = client.post(
        "/actions/verify-oob",
        json={
            "challenge_id": challenge_id,
            "token": token,
            "call_id": "call_flow_test",
        },
    )
    assert replay_res.status_code == 200
    assert replay_res.json()["verified"] is False


def test_dossier_export_endpoint(client):
    # Record a test call in STORE
    record = app_module.STORE.record(
        label="Dossier Test Call",
        duration_s=42.0,
        windows=10,
        speech_s=20.0,
        peak_risk=0.89,
        final_risk=0.85,
        band="synthetic",
        declared_at_s=4.0,
        semantic_level="high",
        semantic_detail={
            "scam_patterns": {
                "primary_family": "digital_arrest",
                "pattern_label": "Digital Arrest / Law Enforcement Coercion",
                "level": "high",
                "axes": ["law_enforcement_impersonation"],
                "matches": [{"family": "digital_arrest", "explanation": "Police threat over phone"}],
            },
            "patterns": {
                "markers": [
                    {
                        "family": "credentials",
                        "evidence": ["Transfer immediately to police safe account"],
                    }
                ]
            },
        },
    )

    dossier_res = client.get(f"/call/{record.id}/dossier")
    assert dossier_res.status_code == 200
    assert "attachment" in dossier_res.headers.get("content-disposition", "")
    data = dossier_res.json()
    assert data["status"] == "ok"
    assert data["dossier"]["session_id"] == record.id
    assert data["dossier"]["ncrp_schema_version"] == "1930.2026.1"
    assert data["dossier"]["digital_integrity_seal"]["checksum"].startswith("sha256:")
