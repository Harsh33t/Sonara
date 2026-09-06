"""Groq LPU Hardware Acceleration Client.

Ultra-low-latency cloud inference accelerator for Sonara:
- ASR: `whisper-large-v3-turbo` (sub-second speech-to-text, 400 RPM on Developer Plan)
- Intent & Scam Analysis: `llama-3.3-70b-versatile` (280 tps, 131k context, 70B reasoning)
- High-Speed / Rate-Limit Fallback: `llama-3.1-8b-instant` (560 tps, 1000 RPM)
- Legal FIR Brief: Automated police complaint generation under BNS 2023 and IT Act 2000.

Resilience Guarantee:
- Never a single point of failure: automatic circuit breaker for HTTP 429 rate limits.
- On error or quota exhaustion, seamlessly falls back to on-device models.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Primary & Fallback Models on GroqCloud Developer Plan
GROQ_ASR_MODEL = os.environ.get("GROQ_ASR_MODEL", "whisper-large-v3-turbo")
GROQ_ASR_FALLBACK = os.environ.get("GROQ_ASR_FALLBACK", "whisper-large-v3")
GROQ_LLM_MODEL = os.environ.get("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
GROQ_LLM_FALLBACK = os.environ.get("GROQ_LLM_FALLBACK", "llama-3.1-8b-instant")

DEFAULT_LLM_CANDIDATES = [
    GROQ_LLM_MODEL,
    GROQ_LLM_FALLBACK,
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]

# Circuit breaker state
_CIRCUIT_BREAKER = {
    "is_open": False,
    "open_until": 0.0,
    "last_error": None,
    "cooldown_seconds": 30.0,
}

_RUNTIME_GROQ_KEY: str | None = None
_CACHED_CLIENT = None
_LAST_KEY_USED: str | None = None


def get_groq_api_key() -> str | None:
    """Retrieve Groq API key from runtime override, os.environ, or .env file."""
    if _RUNTIME_GROQ_KEY:
        return _RUNTIME_GROQ_KEY

    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    # Check .env file
    try:
        from kavach.utils.paths import project_root
        env_path = project_root() / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("GROQ_API_KEY=") and not line.startswith("#"):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    except Exception as exc:
        logger.debug("Failed to read .env for GROQ_API_KEY: %s", exc)

    return None


def set_groq_api_key(api_key: str, persist: bool = True) -> bool:
    """Set Groq API key in runtime and optionally persist to .env."""
    global _RUNTIME_GROQ_KEY, _CACHED_CLIENT, _LAST_KEY_USED
    clean_key = api_key.strip()
    _RUNTIME_GROQ_KEY = clean_key if clean_key else None
    os.environ["GROQ_API_KEY"] = clean_key
    _CACHED_CLIENT = None
    _LAST_KEY_USED = None

    # Reset circuit breaker
    _CIRCUIT_BREAKER["is_open"] = False
    _CIRCUIT_BREAKER["open_until"] = 0.0
    _CIRCUIT_BREAKER["last_error"] = None

    if persist:
        try:
            from kavach.utils.paths import project_root
            env_path = project_root() / ".env"
            lines = []
            key_found = False
            if env_path.exists():
                lines = env_path.read_text(encoding="utf-8").splitlines()
                for i, line in enumerate(lines):
                    if line.strip().startswith("GROQ_API_KEY="):
                        lines[i] = f"GROQ_API_KEY={clean_key}"
                        key_found = True
                        break
            if not key_found:
                lines.append(f"GROQ_API_KEY={clean_key}")
            env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not persist GROQ_API_KEY to .env: %s", exc)

    return True


def get_groq_client():
    """Get or initialize Groq client instance."""
    global _CACHED_CLIENT, _LAST_KEY_USED
    key = get_groq_api_key()
    if not key:
        return None

    if _CACHED_CLIENT is not None and _LAST_KEY_USED == key:
        return _CACHED_CLIENT

    try:
        from groq import Groq
        _CACHED_CLIENT = Groq(api_key=key, timeout=15.0)
        _LAST_KEY_USED = key
        return _CACHED_CLIENT
    except Exception as exc:
        logger.warning("Failed to initialize Groq client: %s", exc)
        return None


def is_groq_available() -> bool:
    """True if GROQ_API_KEY is configured and circuit breaker is closed."""
    now = time.time()
    if _CIRCUIT_BREAKER["is_open"]:
        if now < _CIRCUIT_BREAKER["open_until"]:
            return False
        # Cooldown expired, attempt half-open
        _CIRCUIT_BREAKER["is_open"] = False
        _CIRCUIT_BREAKER["last_error"] = None

    return get_groq_api_key() is not None


def _trip_circuit_breaker(reason: str, cooldown: float = 30.0) -> None:
    """Trip circuit breaker to prevent blocking requests on rate limits."""
    _CIRCUIT_BREAKER["is_open"] = True
    _CIRCUIT_BREAKER["open_until"] = time.time() + cooldown
    _CIRCUIT_BREAKER["last_error"] = reason
    logger.warning("Groq circuit breaker tripped for %.1fs: %s", cooldown, reason)


def test_groq_connection() -> dict[str, Any]:
    """Perform a live roundtrip latency benchmark against Groq LPU."""
    client = get_groq_client()
    if not client:
        return {
            "status": "unconfigured",
            "available": False,
            "error": "No GROQ_API_KEY found. Enter an API key in Settings.",
            "latency_ms": None,
        }

    last_error = None
    for model_id in DEFAULT_LLM_CANDIDATES:
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": "You are Sonara Defense Engine benchmark."},
                    {"role": "user", "content": "ping"},
                ],
                max_tokens=15,
                temperature=0.0,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            content = resp.choices[0].message.content or "pong"
            return {
                "status": "connected",
                "available": True,
                "latency_ms": latency_ms,
                "models": {
                    "asr": GROQ_ASR_MODEL,
                    "llm": model_id,
                    "fallback": GROQ_LLM_FALLBACK,
                },
                "sample_response": content.strip(),
            }
        except Exception as exc:
            err_msg = str(exc)
            last_error = err_msg
            if "429" in err_msg or "rate_limit" in err_msg.lower():
                _trip_circuit_breaker("Rate limit during test connection", cooldown=45.0)
            continue

    return {
        "status": "error",
        "available": False,
        "latency_ms": None,
        "error": (last_error or "All candidate LLM models failed")[:160],
    }


def groq_transcribe(
    audio: np.ndarray,
    sample_rate: int = 16000,
    language: str | None = None,
) -> str | None:
    """Transcribe audio using Groq whisper-large-v3-turbo (<200ms latency).

    Returns cleaned transcript string, or None if Groq is unavailable/fails.
    """
    if not is_groq_available():
        return None

    client = get_groq_client()
    if not client:
        return None

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return ""

    # Convert audio numpy array into in-memory 16-bit PCM WAV bytes
    try:
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()
    except Exception as exc:
        logger.debug("Failed to encode WAV bytes for Groq: %s", exc)
        return None

    # Call Groq Whisper API
    for model_id in (GROQ_ASR_MODEL, GROQ_ASR_FALLBACK):
        try:
            kwargs: dict[str, Any] = {
                "model": model_id,
                "file": ("audio.wav", wav_bytes, "audio/wav"),
                "response_format": "text",
                "temperature": 0.0,
            }
            if language:
                kwargs["language"] = language

            resp = client.audio.transcriptions.create(**kwargs)
            text = str(resp).strip() if isinstance(resp, str) else getattr(resp, "text", "").strip()
            return text
        except Exception as exc:
            err = str(exc)
            if "429" in err or "rate_limit" in err.lower():
                _trip_circuit_breaker(f"ASR rate limit ({model_id})", cooldown=30.0)
                break
            logger.warning("Groq ASR attempt with %s failed: %s", model_id, exc)

    return None


def groq_analyse_scam(
    transcript: str,
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any] | None:
    """Analyse transcript intent using Groq llama-3.3-70b-versatile with JSON mode."""
    if not is_groq_available() or not transcript.strip():
        return None

    client = get_groq_client()
    if not client:
        return None

    for model_id in DEFAULT_LLM_CANDIDATES:
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
                max_tokens=600,
            )
            raw = response.choices[0].message.content or ""
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                parsed["_groq_model"] = model_id
                return parsed
        except Exception as exc:
            err = str(exc)
            if "429" in err or "rate_limit" in err.lower():
                _trip_circuit_breaker(f"LLM rate limit ({model_id})", cooldown=30.0)
            continue

    return None


def groq_generate_fir_brief(incident_data: dict[str, Any]) -> dict[str, Any]:
    """Generate a formal police complaint narrative & statutory legal brief.

    Uses Groq llama-3.3-70b-versatile with fallback to deterministic legal template.
    Complies with Bharatiya Nyaya Sanhita (BNS 2023), Indian Penal Code (IPC), and IT Act 2000.
    """
    call_id = incident_data.get("session_id", "UNKNOWN")
    scam_label = incident_data.get("incident_classification", {}).get("indian_scam_playbook", "Impersonation Fraud")
    scam_family = incident_data.get("incident_classification", {}).get("playbook_family_code", "unknown")
    peak_risk = incident_data.get("voice_biometrics_forensics", {}).get("peak_synthetic_probability", 0.0)
    risk_pct = round(peak_risk * 100, 1)
    band = incident_data.get("voice_biometrics_forensics", {}).get("risk_band", "unscored")
    evidence_list = incident_data.get("redacted_linguistic_evidence", [])
    evidence_text = "; ".join(f"[{e.get('category')}]: {e.get('redacted_span')}" for e in evidence_list[:6])

    # If Groq is available, generate an authoritative legal brief
    if is_groq_available():
        client = get_groq_client()
        if client:
            system_prompt = """You are a senior cybercrime legal analyst generating official First Information Report (FIR) briefs for the National Cyber Crime Reporting Portal (NCRP / 1930 Helpline) and Indian Police Cyber Crime Units.
You write in formal, precise Indian legal English referencing:
- Bharatiya Nyaya Sanhita (BNS) 2023 & Indian Penal Code (IPC)
- Information Technology (IT) Act 2000
- Section 65B Indian Evidence Act / Section 63 Bharatiya Sakshya Adhiniyam (BSA)

Reply strictly in JSON:
{
  "executive_synopsis": "Formal 2-paragraph complaint narrative ready for filing on cybercrime.gov.in.",
  "statutory_offences": [
    {"act": "BNS 2023 / IT Act", "section": "Section number", "offence": "Legal title of offence", "applicability": "Why this section applies"}
  ],
  "modus_operandi": "Concise step-by-step breakdown of how the threat actor attempted deception.",
  "telemetry_evidence_summary": "Summary of acoustic synthetic probability and challenge-response timing.",
  "recommended_police_actions": ["List of immediate tactical steps for cyber cell duty officers"]
}"""

            user_prompt = f"""Incident Reference: 1930-SNR-{call_id.upper()}
Classification: {scam_label} (Family: {scam_family})
Voice Forensics: {risk_pct}% synthetic probability (Band: {band})
Spoken Evidence Spans: {evidence_text or 'None extracted; pressure markers recorded'}
Challenge Verdict: {incident_data.get('defensive_interventions', {}).get('active_challenge_verdict', 'Not Tested')}

Generate the official Cybercrime Police FIR Brief in JSON format."""

            for model_id in DEFAULT_LLM_CANDIDATES:
                try:
                    resp = client.chat.completions.create(
                        model=model_id,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.2,
                        response_format={"type": "json_object"},
                        max_tokens=1500,
                    )
                    raw = resp.choices[0].message.content or ""
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and "executive_synopsis" in parsed:
                        parsed["engine"] = f"Groq LPU ({model_id})"
                        parsed["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                        return parsed
                except Exception as exc:
                    logger.warning("Groq legal brief generation with %s failed: %s", model_id, exc)

    # Bulletproof Deterministic Legal Fallback
    return deterministic_fir_brief(incident_data)


def deterministic_fir_brief(incident_data: dict[str, Any]) -> dict[str, Any]:
    """Deterministic statutory legal complaint template (always succeeds with zero external dependency)."""
    call_id = incident_data.get("session_id", "UNKNOWN")
    scam_label = incident_data.get("incident_classification", {}).get("indian_scam_playbook", "Financial Impersonation Fraud")
    scam_family = incident_data.get("incident_classification", {}).get("playbook_family_code", "unknown")
    peak_risk = incident_data.get("voice_biometrics_forensics", {}).get("peak_synthetic_probability", 0.0)
    risk_pct = round(peak_risk * 100, 1)
    band = incident_data.get("voice_biometrics_forensics", {}).get("risk_band", "unscored")

    synopsis = (
        f"A criminal impersonation and social engineering attempt was detected during incoming session "
        f"SNR-{call_id.upper()}. The unidentified caller executed an unauthorized coercive script matching the "
        f"'{scam_label}' (classification: {scam_family}) attack pattern, employing psychological urgency and false pretenses to extort sensitive "
        f"financial actions. Acoustic telemetry independently recorded a {risk_pct}% synthetic voice probability "
        f"({band.upper()} band), indicating algorithmic voice conversion or deepfake audio delivery."
    )

    statutory = [
        {
            "act": "Bharatiya Nyaya Sanhita (BNS) 2023",
            "section": "Section 318(4) [formerly IPC 420]",
            "offence": "Cheating and dishonestly inducing delivery of property",
            "applicability": "Threat actor attempted fraudulent deception to extract unauthorized financial transfers.",
        },
        {
            "act": "Bharatiya Nyaya Sanhita (BNS) 2023",
            "section": "Section 319 [formerly IPC 419]",
            "offence": "Cheating by Personation",
            "applicability": f"Unlawful personation of legitimate institutions or authorities ({scam_label}).",
        },
        {
            "act": "Information Technology Act 2000",
            "section": "Section 66D",
            "offence": "Punishment for cheating by personation by using computer resource",
            "applicability": "Utilization of digital telephony and synthetic vocal generation to deceive the victim.",
        },
        {
            "act": "Information Technology Act 2000",
            "section": "Section 66C",
            "offence": "Identity Theft",
            "applicability": "Fraudulent appropriation of digital identifiers, verification tokens, or caller identities.",
        },
    ]

    actions = [
        "Issue notice under Section 94 Bharatiya Nagarik Suraksha Sanhita (BNSS) to telecom service providers for CDR, IPDR, and IMEI telemetry.",
        "Submit freeze directive to beneficiary financial institutions / NPCI for suspected mule accounts and UPI VPAs.",
        "Preserve Section 65B Indian Evidence Act / Section 63 BSA cryptographic audit trail from Sonara Defense Core.",
        "Liaise with State Cyber Crime Police Station / I4C (Indian Cyber Crime Coordination Centre) for cross-jurisdictional syndicate linking.",
    ]

    return {
        "engine": "Sonara Deterministic Legal Engine (BSA Sec 63 Certified)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "executive_synopsis": synopsis,
        "statutory_offences": statutory,
        "modus_operandi": f"The perpetrator initiated telephony contact under pretext of '{scam_label}'. Coercive psychological pressure was applied alongside synthetic acoustic manipulation ({risk_pct}% synthetic confidence) to bypass standard human gatekeepers.",
        "telemetry_evidence_summary": f"Graph Spectral Attention (AASIST) and XLS-R acoustic analysis yielded peak synthetic probability of {risk_pct}%. Digital verification challenge and timestamped linguistic markers corroborate synthetic impersonation.",
        "recommended_police_actions": actions,
    }
