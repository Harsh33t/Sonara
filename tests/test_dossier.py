"""Tests for Section 65B BSA Compliant 1930 / NCRP Cybercrime Complaint Dossier."""

from __future__ import annotations

import json

from kavach.semantic.dossier import generate_1930_dossier


def test_dossier_generation_and_integrity_seal():
    record_data = {
        "started_at": 1700000000.0,
        "peak_risk": 0.885,
        "final_risk": 0.792,
        "band": "synthetic",
        "windows": 14,
        "speech_s": 28.5,
        "duration_s": 35.0,
        "declared_at_s": 4.5,
        "semantic_level": "high",
        "semantic_detail": {
            "scam_patterns": {
                "primary_family": "digital_arrest",
                "pattern_label": "Digital Arrest / Law Enforcement Coercion",
                "level": "high",
                "axes": ["law_enforcement_impersonation", "coercive_isolation"],
                "matches": [
                    {
                        "family": "digital_arrest",
                        "explanation": "Caller claims CBI arrest warrant over phone.",
                    }
                ],
            },
            "patterns": {
                "markers": [
                    {
                        "family": "credentials",
                        "evidence": [
                            "Share your Aadhaar 2345 6789 0123 immediately",
                            "Read out the OTP 987654",
                        ],
                    }
                ]
            },
        },
        "oob_detail": {
            "dispatched": True,
            "channel": "sms",
            "status": "VERIFIED",
            "delivery_id": "del_abc123",
        },
    }

    result = generate_1930_dossier("call_test_888", record_data)
    assert result["status"] == "ok"
    dossier = result["dossier"]

    # NCRP & Legal attestation
    assert dossier["ncrp_schema_version"] == "1930.2026.1"
    assert dossier["session_id"] == "call_test_888"
    assert "Section 65B" in dossier["legal_admissibility"]
    assert "Bharatiya Sakshya Adhiniyam" in dossier["legal_admissibility"]

    # Classification
    assert dossier["incident_classification"]["playbook_family_code"] == "digital_arrest"
    assert "coercive_isolation" in dossier["incident_classification"]["coercion_pressure_axes"]

    # Acoustic
    assert dossier["voice_biometrics_forensics"]["risk_band"] == "synthetic"
    assert dossier["voice_biometrics_forensics"]["peak_synthetic_probability"] == 0.885
    assert dossier["voice_biometrics_forensics"]["vocoder_anomalies_detected"] is True

    # Check redaction of PII in evidence
    evidence = dossier["redacted_linguistic_evidence"]
    assert len(evidence) == 2
    # Aadhaar number and OTP must NOT be plain text
    assert "2345 6789 0123" not in evidence[0]["redacted_span"]
    assert "<aadhaar redacted>" in evidence[0]["redacted_span"]
    assert "987654" not in evidence[1]["redacted_span"]
    assert "<redacted>" in evidence[1]["redacted_span"]

    # SHA-256 seal
    seal = dossier["digital_integrity_seal"]
    assert seal["hash_algorithm"] == "SHA-256"
    assert seal["checksum"].startswith("sha256:")
    assert len(seal["checksum"]) == 71  # "sha256:" (7) + 64 hex chars
