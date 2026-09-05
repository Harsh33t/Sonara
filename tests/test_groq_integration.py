"""Tests for Groq LPU Hardware Acceleration, Resilient Fallbacks, and Legal FIR Engine."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from kavach.semantic.analyse import analyse as analyse_semantics
from kavach.semantic.dossier import generate_1930_dossier
from kavach.serving.app import app
from kavach.utils.groq_client import (
    GROQ_ASR_MODEL,
    GROQ_LLM_MODEL,
    deterministic_fir_brief,
    get_groq_api_key,
    groq_analyse_scam,
    groq_generate_fir_brief,
    groq_transcribe,
    is_groq_available,
    set_groq_api_key,
    test_groq_connection as check_groq_connection,
)


def test_groq_availability_and_key_handling():
    # Setting an empty string makes it unavailable
    set_groq_api_key("", persist=False)
    assert not is_groq_available()
    assert check_groq_connection()["status"] == "unconfigured"

    # Setting a temporary key
    set_groq_api_key("gsk_testdummy12345", persist=False)
    assert is_groq_available()
    assert get_groq_api_key() == "gsk_testdummy12345"

    # Reset
    set_groq_api_key("", persist=False)
    assert not is_groq_available()


def test_groq_transcribe_handles_unconfigured_gracefully():
    set_groq_api_key("", persist=False)
    audio = np.zeros(16000, dtype=np.float32)
    # When unconfigured, it returns None so caller falls back to faster-whisper
    res = groq_transcribe(audio, sample_rate=16000)
    assert res is None


def test_groq_analyse_scam_handles_unconfigured_gracefully():
    set_groq_api_key("", persist=False)
    res = groq_analyse_scam("Transfer 50000 rupees", "system", "user")
    assert res is None


def test_deterministic_fir_brief_generation():
    incident_data = {
        "session_id": "test-sess-01",
        "incident_classification": {
            "indian_scam_playbook": "Digital Arrest (CBI Impersonation)",
            "playbook_family_code": "digital_arrest",
        },
        "voice_biometrics_forensics": {
            "peak_synthetic_probability": 0.942,
            "risk_band": "synthetic",
        },
    }
    brief = deterministic_fir_brief(incident_data)
    assert "BSA Sec 63 Certified" in brief["engine"]
    assert "Digital Arrest" in brief["executive_synopsis"]
    assert len(brief["statutory_offences"]) >= 4
    # Check that both BNS 2023 and IT Act 2000 are represented
    acts = [o["act"] for o in brief["statutory_offences"]]
    assert any("Bharatiya Nyaya Sanhita" in a for a in acts)
    assert any("Information Technology Act" in a for a in acts)
    assert len(brief["recommended_police_actions"]) >= 3


def test_generate_1930_dossier_includes_ai_legal_fir_brief():
    record_data = {
        "started_at": 1700000000.0,
        "peak_risk": 0.89,
        "final_risk": 0.85,
        "band": "synthetic",
        "semantic_level": "high",
        "semantic_detail": {
            "scam_patterns": {
                "primary_family": "fake_kyc",
                "pattern_label": "Fake KYC Expiration Bank Block",
                "level": "high",
                "axes": ["account_freeze_threat", "credential_phishing"],
            },
            "patterns": {
                "markers": [
                    {
                        "family": "credentials",
                        "evidence": ["send OTP now"],
                    }
                ]
            },
        },
    }
    dossier_res = generate_1930_dossier("call-xyz-88", record_data)
    assert dossier_res["status"] == "ok"
    dossier = dossier_res["dossier"]
    assert "ai_legal_fir_brief" in dossier
    brief = dossier["ai_legal_fir_brief"]
    assert "executive_synopsis" in brief
    assert len(brief["statutory_offences"]) > 0
    # Cryptographic integrity seal must be present and seal the dossier
    seal = dossier["digital_integrity_seal"]["checksum"]
    assert seal.startswith("sha256:")


def test_groq_status_endpoint():
    client = TestClient(app)
    resp = client.get("/actions/groq-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "configured" in data
    assert "models" in data
    assert data["models"]["asr"] == GROQ_ASR_MODEL
    assert data["models"]["llm"] == GROQ_LLM_MODEL


def test_configure_groq_endpoint():
    client = TestClient(app)
    # Configure with dummy key (not persisting to disk during test)
    resp = client.post(
        "/actions/configure-groq",
        json={"api_key": "gsk_test_key_abc", "persist": False},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["configured"] is True

    # Clean up
    client.post(
        "/actions/configure-groq",
        json={"api_key": "", "persist": False},
    )


def test_semantic_analyse_with_groq_mock(monkeypatch):
    """Verify semantic analyse() incorporates Groq LPU opinion when available."""
    monkeypatch.setattr("kavach.utils.groq_client.is_groq_available", lambda: True)

    def mock_groq_analyse(transcript, system, prompt):
        return {
            "level": "high",
            "summary": "Threat actor impersonating CBI officer demanding video call arrest.",
            "signals": ["CBI officer impersonation", "demanding video isolation"],
            "benign_explanation": "A citizen receiving a notification regarding legal proceedings.",
            "scam_family": "digital_arrest",
            "indian_scam_pattern": True,
            "pattern_label": "Digital Arrest",
            "_groq_model": "llama-3.3-70b-versatile",
        }

    monkeypatch.setattr("kavach.utils.groq_client.groq_analyse_scam", mock_groq_analyse)

    opinion = analyse_semantics("This is CBI officer Sharma. You are under digital arrest.")
    assert opinion.available is True
    assert opinion.level == "high"
    assert opinion.model == "groq/llama-3.3-70b-versatile"
    assert opinion.scam_family == "digital_arrest"
    assert opinion.indian_scam_pattern is True
