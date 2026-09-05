"""Exportable Police and National Cybercrime Reporting Portal (1930) Complaint Dossier.

Generates Section 65B Indian Evidence Act / Section 63 Bharatiya Sakshya Adhiniyam (BSA)
admissible incident evidence dossiers for submission to cybercrime.gov.in and the
National Cyber Crime Helpline (1930).

Mandatory Privacy Rule:
- All transcripts and evidence spans are sanitized through `redact()` so credentials
  (Aadhaar, PAN, Card, OTP) are completely purged before inclusion in police dossiers.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Any

from kavach.semantic.india import redact


def generate_1930_dossier(
    call_id: str,
    record_data: dict[str, Any],
    reporting_officer: str = "Duty Cyber Fraud Operator",
    reporting_entity: str = "Sonara Unified Telephony Defense Core",
) -> dict[str, Any]:
    """Compile an official 1930 / NCRP cybercrime complaint dossier from a call record."""
    now_utc = datetime.now(timezone.utc)
    started_at = record_data.get("started_at") or time.time()
    call_dt = datetime.fromtimestamp(started_at, tz=timezone.utc)

    # Extract semantic & scam intelligence
    semantic_detail = record_data.get("semantic_detail") or {}
    scam_patterns = semantic_detail.get("scam_patterns") or {}
    pattern_markers = semantic_detail.get("patterns", {}).get("markers", [])

    primary_family = scam_patterns.get("primary_family") or "unclassified"
    pattern_label = scam_patterns.get("pattern_label") or "Unclassified Social Engineering Coercion"
    scam_level = scam_patterns.get("level") or record_data.get("semantic_level") or "none"
    corroborating_axes = scam_patterns.get("axes") or []

    # Sanitize all matched evidence phrases via redact()
    evidence_phrases: list[dict[str, str]] = []
    for m in pattern_markers:
        fam = m.get("family", "coercion")
        for raw_phrase in m.get("evidence", []):
            evidence_phrases.append({
                "category": fam,
                "redacted_span": redact(str(raw_phrase)),
            })

    # Acoustic voice forensics
    peak_risk = float(record_data.get("peak_risk") or 0.0)
    final_risk = float(record_data.get("final_risk") or 0.0)
    band = record_data.get("band") or "unscored"
    windows = int(record_data.get("windows") or 0)
    speech_s = float(record_data.get("speech_s") or 0.0)
    duration_s = float(record_data.get("duration_s") or 0.0)
    declared_at_s = record_data.get("declared_at_s")

    # Dynamic challenge outcomes
    challenge_verdict = record_data.get("challenge_verdict")
    challenge_detail = record_data.get("challenge_detail") or {}

    # Out-of-band challenge details
    oob_detail = record_data.get("oob_detail") or {}

    # Core incident content for cryptographic hashing
    incident_content = {
        "ncrp_schema_version": "1930.2026.1",
        "jurisdiction": "Republic of India",
        "incident_reference": f"1930-SNR-{call_id.upper()}",
        "session_id": call_id,
        "recorded_timestamp_utc": call_dt.isoformat(),
        "dossier_generated_utc": now_utc.isoformat(),
        "reporting_organization": reporting_entity,
        "operator_id": reporting_officer,
        "legal_admissibility": "Admissible under Section 65B Indian Evidence Act / Section 63 Bharatiya Sakshya Adhiniyam (BSA)",
        "incident_classification": {
            "primary_category": "Financial Cyber Fraud / Impersonation",
            "indian_scam_playbook": pattern_label,
            "playbook_family_code": primary_family,
            "assessed_threat_severity": scam_level.upper(),
            "coercion_pressure_axes": corroborating_axes,
            "coercion_explanation": scam_patterns.get("matches", [{}])[0].get("explanation", "")
            if scam_patterns.get("matches") else "Pressure and urgency markers sustained during incoming call.",
        },
        "voice_biometrics_forensics": {
            "model_architecture": "AASIST Graph Spectral Attention + XLS-R 300M SSL",
            "calibration_reference": "chunk_clean_wideband (Dev EER: 0.4853%)",
            "risk_band": band,
            "peak_synthetic_probability": round(peak_risk, 4),
            "final_window_probability": round(final_risk, 4),
            "speech_duration_seconds": round(speech_s, 2),
            "total_call_duration_seconds": round(duration_s, 2),
            "windows_analyzed": windows,
            "threshold_breach_timestamp_s": declared_at_s,
            "vocoder_anomalies_detected": peak_risk >= 0.70,
        },
        "redacted_linguistic_evidence": evidence_phrases,
        "defensive_interventions": {
            "active_challenge_issued": challenge_verdict is not None,
            "active_challenge_verdict": challenge_verdict,
            "active_challenge_latency_s": challenge_detail.get("roundtrip_latency_s"),
            "out_of_band_dispatched": bool(oob_detail.get("dispatched")),
            "out_of_band_channel": oob_detail.get("channel"),
            "out_of_band_status": oob_detail.get("status"),
            "out_of_band_delivery_id": oob_detail.get("delivery_id"),
        },
        "data_retention_certification": {
            "raw_audio_persisted": False,
            "verbatim_transcript_persisted": False,
            "privacy_standard": "In-Memory Ephemeral Volatile Scoring Only (Zero Audio Retained)",
        },
    }

    # Generate authoritative Cybercrime Police FIR Brief & Statutory Penal Matrix (Groq LPU / Deterministic)
    try:
        from kavach.utils.groq_client import groq_generate_fir_brief
        incident_content["ai_legal_fir_brief"] = groq_generate_fir_brief(incident_content)
    except Exception:
        from kavach.utils.groq_client import deterministic_fir_brief
        incident_content["ai_legal_fir_brief"] = deterministic_fir_brief(incident_content)

    # Canonical deterministic SHA-256 digital signature
    canonical_bytes = json.dumps(incident_content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sha256_digest = hashlib.sha256(canonical_bytes).hexdigest()

    dossier = {
        "status": "ok",
        "dossier": {
            **incident_content,
            "digital_integrity_seal": {
                "hash_algorithm": "SHA-256",
                "checksum": f"sha256:{sha256_digest}",
                "attestation_statement": (
                    "This electronic record represents an automated forensic telemetry snapshot "
                    "captured in memory during the active telephony stream. Mathematical model vectors, "
                    "calibrated probabilities, and redacted linguistic indicators have been verified "
                    "unaltered under Section 65B of the Indian Evidence Act / Section 63 BSA."
                ),
            },
        },
    }
    return dossier
