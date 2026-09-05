"""FastAPI serving for the live demo.

    uv run uvicorn kavach.serving.app:app --host 127.0.0.1 --port 8100

Three ways in, one scoring path behind them:

- `POST /analyze` - upload a wav, get the whole trajectory back at once.
- `WS /stream` - push PCM as it is captured, get a result per second of speech.
- `GET /health` - what is loaded, so a demo can check before it starts rather than
  discovering a missing checkpoint on stage.

The model and the calibrator are loaded once at startup and shared. If either is missing
every scoring route returns `model_not_trained` rather than a number: an untrained model
that produces plausible output is the one failure this project refuses to ship.

Raw audio is never written to disk. Uploads are decoded in memory and discarded once
scored, and the WebSocket keeps only the ring buffer the chunker needs. What persists is
features and scores, which is the storage rule the whole system is built to.

Security Note: Prototype — no authentication on endpoints. Production deployment
requires JWT or API-key middleware. Intended for LAN-only demo use.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.websockets import WebSocketState

from kavach.audio.io import TARGET_SR, load_audio
from kavach.challenge.prompts import new_challenge
from kavach.challenge.verify import transcribe
from kavach.challenge.verify import verify as verify_challenge
from kavach.fusion.calibrate import ScoreFusion
from kavach.semantic.analyse import analyse as analyse_semantics
from kavach.semantic.analyse import combine as combine_semantics
from kavach.semantic.dossier import generate_1930_dossier
from kavach.semantic.india import assess_scam_patterns
from kavach.semantic.markers import assess as assess_markers
from kavach.serving.engine import BANDS, DEPLOYMENT_PRIOR, StreamingSession
from kavach.serving.oob import OOB_MANAGER
from kavach.serving.store import CallStore
from kavach.utils.paths import load_dotenv, models_dir, project_root
from pydantic import BaseModel, Field

load_dotenv()

logger = logging.getLogger(__name__)

STATE: dict = {"model": None, "extractor": None, "calibrator": None, "error": None}

# Defaults name artifacts that are actually in this repo, so a fresh clone starts.
# `modern_phone` was the previous default and exists on one machine only; pointing at it
# meant the server came up with an error state for everyone else. Both are overridable
# with KAVACH_CHECKPOINT / KAVACH_CALIBRATOR.
#
# `codec_wideband` because it is the only arm that generalises. On In-the-Wild - 31,779
# clips, a corpus none of these models trained on - it reaches 15.44% EER [15.01-15.82]
# against codec_augmented's 25.44% [24.91-25.84] and codec_narrowband_control's 24.32%
# [23.85-24.79]. Non-overlapping intervals, and the corpora share zero speakers and zero
# paths. It also removes the false positive a genuine caller triggered on a starved line,
# 0.749 -> 0.574 against a 0.70 threshold.
#
# `chunk_clean_wideband` is its matching calibrator, fitted exactly as `chunk_clean` was
# for codec_augmented - validation split, clean condition, 11,067 windows - so the two are
# comparable. A checkpoint served with another model's calibrator is a mis-scaled number.
#
# Not one of the fused calibrators, on purpose: fitting artifact and prosody together on
# held-out speakers moved EER not at all - 0.15% either way - and the prosody coefficient
# changed sign between two fits on the same corpus (+0.274, then -0.296) while artifact
# stayed near +5.5. A term worth a twentieth of the decision whose direction is unstable
# is fitting noise, and it made ECE slightly worse.
import re
import time
from typing import Any

DEFAULT_CHECKPOINT = "models_store/codec_wideband/best.pt"
DEFAULT_CALIBRATOR = "chunk_clean_wideband"

# Module-level so it is not a call in a default argument, which ruff flags as B008.
_UPLOAD = File(...)
_CHALLENGE_FORM = Form(...)
_TEXT_FORM = Form(default="")
_OPTIONAL_UPLOAD = File(default=None)

# Maximum upload thresholds to defend against resource exhaustion & memory DOS
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_AUDIO_DURATION_S = 300.0  # 5 minutes
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".ogg", ".mp3", ".m4a", ".flac", ".aac"}

class StoredChallenge:
    """Wrapper around Challenge providing TTL and issuance timestamp while delegating attributes."""

    def __init__(self, challenge: Any, issued_at: float | None = None):
        self._challenge = challenge
        self.issued_at = issued_at if issued_at is not None else time.time()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._challenge, name)

    @property
    def challenge(self) -> Any:
        return self._challenge


# Issued challenges, held strictly with TTL expiration (default 90s)
CHALLENGE_TTL_S = 90.0
MAX_ACTIVE_CHALLENGES = 100
CHALLENGES: dict[str, StoredChallenge] = {}


def _prune_challenges() -> None:
    """Evict expired challenge tokens from memory."""
    now = time.time()
    stale = [k for k, v in list(CHALLENGES.items()) if now - getattr(v, "issued_at", 0) > CHALLENGE_TTL_S]
    for k in stale:
        CHALLENGES.pop(k, None)


# Signalling rooms for the WebRTC demo with bounded cardinality & strict name regex.
ROOM_NAME_REGEX = re.compile(r"^[a-zA-Z0-9_\-]{3,32}$")
MAX_ACTIVE_ROOMS = 50
MAX_SIGNALING_MSG_LEN = 65536  # 64 KB
ROOMS: dict[str, list] = {}

# Setup only. `restart` asks the offering peer to regather ICE, which the answering peer
# cannot do for itself; `ping` is answered here and never relayed.
RELAYED_SIGNAL_TYPES = frozenset({"offer", "answer", "ice", "bye", "restart"})


def _prune_dead_peers(peers: list) -> list:
    """Drop sockets whose client is already gone.

    A killed tab, a slept laptop, or a phone moving from wifi to mobile data leaves a
    socket the server still counts as a peer. Two of those and the room is full forever:
    the next real caller is refused from a room with nobody in it, and the only fix is
    restarting the server or waiting out a ping timeout. Starlette already tracks the
    transport state, so checking costs nothing and has to happen before the capacity test
    rather than after it.
    """
    alive = [peer for peer in peers if peer.client_state == WebSocketState.CONNECTED]
    if len(alive) != len(peers):
        peers[:] = alive
    return peers


async def _relay(peers: list, sender, message: str) -> None:
    """Pass a frame to the other peer, and forget a peer that cannot take it.

    Without the guard, one dead socket raises here and unwinds the *sender's* handler -
    so the peer that was still fine gets disconnected because the other one left badly.
    """
    for other in list(peers):
        if other is sender:
            continue
        try:
            await other.send_text(message)
        except Exception:
            if other in peers:
                peers.remove(other)

# Calls the console remembers. Features and scores only - see store.py for what
# is deliberately dropped and why.
STORE = CallStore(
    Path(os.environ.get("SONARA_DB") or os.environ.get("KAVACH_DB", str(project_root() / "data" / "calls.db"))),
    keep_transcripts=(os.environ.get("SONARA_KEEP_TRANSCRIPTS") or os.environ.get("KAVACH_KEEP_TRANSCRIPTS", "")) == "1",
)


def _load() -> None:
    """Load once at startup. Failure is recorded, not raised: /health must stay up."""
    from kavach.features.ssl import FrozenSslExtractor, SslConfig
    from kavach.signals.scorer import SignalScorer
    from kavach.training.loop import load_checkpoint

    checkpoint_env = os.environ.get("SONARA_CHECKPOINT") or os.environ.get("KAVACH_CHECKPOINT", DEFAULT_CHECKPOINT)
    checkpoint = Path(checkpoint_env)
    if not checkpoint.is_absolute():
        checkpoint = project_root() / checkpoint

    name = os.environ.get("SONARA_CALIBRATOR") or os.environ.get("KAVACH_CALIBRATOR", DEFAULT_CALIBRATOR)
    calibrator_path = models_dir() / "calibrators" / f"{name}.joblib"

    try:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {checkpoint}")
        if not calibrator_path.exists():
            raise FileNotFoundError(
                f"Calibrator not found at: {calibrator_path}. Expected matching calibrator for model."
            )
        model, payload = load_checkpoint(checkpoint)
        STATE["model"] = model
        STATE["extractor"] = FrozenSslExtractor(
            SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
        )
        STATE["calibrator"] = ScoreFusion.load(calibrator_path)

        # Load secondary prosody forensics scorer if available
        prosody_path = models_dir() / "signals" / "prosody.joblib"
        STATE["prosody_scorer"] = SignalScorer.load(prosody_path) if prosody_path.exists() else None

        STATE["meta"] = {
            "checkpoint": checkpoint.name,
            "epoch": payload["epoch"],
            "dev_eer": round(float(payload["val_eer"]), 6),
            "calibrator": calibrator_path.stem,
            "prosody_fusion": STATE["prosody_scorer"] is not None,
            "is_fallback": False,
        }
    except Exception as exc:  # noqa: BLE001 - recorded and surfaced by /health
        logger.exception("Failed to load model artifacts")
        STATE["error"] = str(exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load()
    # Prune old database records on startup to enforce retention policy
    try:
        STORE.prune(max_age_days=7, max_records=1000)
    except Exception:
        logger.exception("Initial store prune error")
    yield


app = FastAPI(title="Sonara", lifespan=lifespan)

# Allow localhost and RFC-1918 LAN origins for multi-device mobile demonstration
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

_DOCS = project_root() / "docs"
_FRONTEND_DIST = project_root() / "frontend" / "dist"


if (_FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_FRONTEND_DIST / "assets")), name="react-assets")

@app.get("/sonara-logo.png")
@app.get("/kavach-logo.png")
def sonara_logo() -> FileResponse:
    logo_file = _FRONTEND_DIST / "sonara-logo.png"
    if not logo_file.exists():
        logo_file = _FRONTEND_DIST / "kavach-logo.png"
    if not logo_file.exists():
        logo_file = project_root() / "frontend" / "public" / "sonara-logo.png"
    if not logo_file.exists():
        logo_file = project_root() / "frontend" / "public" / "kavach-logo.png"
    if not logo_file.exists():
        logo_file = project_root() / "ChatGPT Image Sep 1, 2026, 09_01_45 PM.png"
    return FileResponse(logo_file, media_type="image/png")

if _DOCS.exists():
    app.mount("/static", StaticFiles(directory=str(_DOCS)), name="static")


def _not_trained() -> JSONResponse:
    return JSONResponse({"status": "model_not_trained", "detail": STATE["error"]}, status_code=503)


def _session(sample_rate: int = TARGET_SR, warmup_emit: bool = True) -> StreamingSession:
    return StreamingSession(
        STATE["model"],
        STATE["extractor"],
        STATE["calibrator"],
        prosody_scorer=STATE.get("prosody_scorer"),
        sample_rate=sample_rate,
        # The window must match the crop the head was trained on. Every training config
        # in this repo - codec_augmented, modern_phone, call_robust - uses
        # crop_seconds: 4.0, so a 2 s window scores the model off its own distribution.
        # Measured on the demo clips: at 2 s the cloned call peaks at 0.646 and is MISSED,
        # at 4 s it peaks at 0.862 and is flagged. Genuine audio is fine either way, so
        # the shorter window bought responsiveness by quietly losing the attack.
        window_s=4.0,
        # The hop is what drives responsiveness, and it costs nothing: 0.5 s gives an
        # update twice a second - 68 windows on the demo call against 35 at a 1 s hop -
        # while every window the model sees is still 4 s.
        hop_s=0.5,
        # Two updates, so one noisy window cannot permanently raise a sticky band.
        dwell=2,
        warmup_emit=warmup_emit,
    )


def _spa_response() -> FileResponse | JSONResponse:
    if (_FRONTEND_DIST / "index.html").exists():
        return FileResponse(_FRONTEND_DIST / "index.html")
    for name in ("app.html", "live.html"):
        page = _DOCS / name
        if page.exists():
            return FileResponse(page)
    return JSONResponse({"status": "no_ui", "detail": "no UI page found in frontend/dist or docs/"}, 404)


@app.get("/health")
def health() -> dict:
    ready = STATE["model"] is not None and STATE["calibrator"] is not None
    from kavach.utils.groq_client import (
        GROQ_ASR_MODEL,
        GROQ_LLM_MODEL,
        get_groq_api_key,
        is_groq_available,
    )

    groq_ready = is_groq_available()
    return {
        "status": "ready" if ready else "model_not_trained",
        "detail": STATE["error"],
        **STATE.get("meta", {}),
        "groq": {
            "configured": get_groq_api_key() is not None,
            "available": groq_ready,
            "asr_model": GROQ_ASR_MODEL,
            "llm_model": GROQ_LLM_MODEL,
            "mode": "lpu_turbo" if groq_ready else "on_device_fallback",
        },
        # The prior and the band floors belong in the same payload as the score they
        # govern. A risk of 0.72 means nothing without them, and reading it against the
        # wrong pair is how the operating point drifted from the docs in the first place.
        "bonafide_prior": DEPLOYMENT_PRIOR,
        "bands": {label: floor for floor, label in BANDS},
        "note": (
            "Probability is calibrated in-domain: ECE 0.061 on the fitting split, 0.26 "
            "cross-dataset. Off-domain it ranks reliably and means less than it appears to. "
            f"Risk is 1 - P(bonafide) against an assumed base rate of {DEPLOYMENT_PRIOR} "
            "bonafide (SONARA_BONAFIDE_PRIOR); the bands are only meaningful against it."
        ),
    }


@app.get("/", response_model=None)
@app.get("/home", response_model=None)
def index() -> FileResponse | JSONResponse:
    return _spa_response()


@app.get("/live", response_model=None)
def live_page() -> FileResponse | JSONResponse:
    return _spa_response()


@app.get("/history", response_model=None)
def history_page() -> FileResponse | JSONResponse:
    return _spa_response()


@app.get("/report/{call_id}", response_model=None)
def report_page(call_id: str) -> FileResponse | JSONResponse:
    return _spa_response()


@app.get("/settings", response_model=None)
def settings_page() -> FileResponse | JSONResponse:
    return _spa_response()


@app.get("/app", response_model=None)
def app_page() -> FileResponse | JSONResponse:
    """Direct link to the SPA shell."""
    return _spa_response()


@app.get("/call", response_model=None)
def call_page() -> FileResponse | JSONResponse:
    """Direct link to the WebRTC Call demo in the SPA."""
    return _spa_response()


@app.get("/calls")
def list_calls(limit: int = 50) -> JSONResponse:
    """Recent calls for the console, newest first, with the band tallies for the header."""
    return JSONResponse(
        {
            "status": "ok",
            "counts": STORE.counts(),
            "calls": [c.as_dict() for c in STORE.recent(limit)],
            "stores_transcripts": STORE.keep_transcripts,
        }
    )


@app.get("/call/{call_id}/report", response_model=None)
def call_report(call_id: str) -> JSONResponse:
    """Everything retained about one call - every signal beside the others."""
    record = STORE.get(call_id)
    if record is None:
        return JSONResponse({"status": "unknown_call", "detail": call_id}, 404)
    return JSONResponse({"status": "ok", **record.as_dict()})


@app.delete("/call/{call_id}")
def delete_call(call_id: str) -> JSONResponse:
    """Delete a single call record by ID."""
    deleted = STORE.delete(call_id)
    if not deleted:
        return JSONResponse({"status": "unknown_call", "detail": call_id}, 404)
    return JSONResponse({"status": "ok", "deleted": call_id})


class OOBDispatchRequest(BaseModel):
    recipient_phone: str = Field(default="+919258842110")
    channel: str = Field(default="sms")
    call_id: str | None = None
    reason: str = Field(default="Acoustic or scam-script risk elevated")
    mode: str = Field(default="auto")  # 'auto', 'twilio', 'simulated'


class OOBVerifyRequest(BaseModel):
    challenge_id: str
    token: str
    call_id: str | None = None


@app.post("/actions/dispatch-oob")
def dispatch_oob(req: OOBDispatchRequest) -> JSONResponse:
    """Dispatch an Out-of-Band verification token to customer's registered channel (SMS/WhatsApp)."""
    challenge = OOB_MANAGER.issue(
        recipient_phone=req.recipient_phone,
        channel=req.channel if req.channel in ("sms", "whatsapp") else "sms",
        call_id=req.call_id,
        reason=req.reason,
        mode=req.mode,
    )
    if req.call_id:
        STORE.update_multisignal(
            req.call_id,
            oob_detail={
                "dispatched": True,
                "challenge_id": challenge.id,
                "channel": challenge.channel,
                "recipient_masked": challenge.masked_phone,
                "gateway": challenge.gateway,
                "delivery_id": challenge.delivery_id,
                "status": challenge.status,
                "issued_at": challenge.issued_at,
            },
        )
    return JSONResponse({
        "status": "ok",
        "challenge": challenge.as_dict(include_token=True),
        "demo_mode": challenge.gateway == "simulated",
        "gateway": challenge.gateway,
        "delivery_id": challenge.delivery_id,
        "is_live_carrier": challenge.is_live_carrier,
    })


@app.post("/actions/verify-oob")
def verify_oob(req: OOBVerifyRequest) -> JSONResponse:
    """Validate customer-provided 6-digit verification token against server-side challenge."""
    success, message, challenge = OOB_MANAGER.verify(req.challenge_id, req.token)
    call_id = req.call_id or (challenge.call_id if challenge else None)
    if call_id and challenge:
        STORE.update_multisignal(
            call_id,
            oob_detail={
                "dispatched": True,
                "challenge_id": challenge.id,
                "channel": challenge.channel,
                "recipient_masked": challenge.masked_phone,
                "gateway": challenge.gateway,
                "delivery_id": challenge.delivery_id,
                "status": challenge.status,
                "verified_at": challenge.verified_at,
                "verified": success,
            },
        )
    return JSONResponse({
        "status": "ok" if success else "failed",
        "verified": success,
        "message": message,
        "challenge": challenge.as_dict() if challenge else None,
    })


class ConfigureGroqRequest(BaseModel):
    api_key: str
    persist: bool = True


@app.get("/actions/groq-status")
def groq_status() -> JSONResponse:
    """Return Groq LPU hardware acceleration availability, active models, and latency benchmark."""
    from kavach.utils.groq_client import (
        GROQ_ASR_MODEL,
        GROQ_LLM_MODEL,
        get_groq_api_key,
        is_groq_available,
        test_groq_connection,
    )

    key = get_groq_api_key()
    bench = test_groq_connection() if key else {"status": "unconfigured", "latency_ms": None}
    masked = f"gsk_...{key[-4:]}" if key and len(key) > 8 else (key if key else None)
    return JSONResponse({
        "status": "ok",
        "configured": key is not None,
        "available": is_groq_available(),
        "masked_key": masked,
        "models": {
            "asr": GROQ_ASR_MODEL,
            "llm": GROQ_LLM_MODEL,
        },
        "benchmark": bench,
    })


@app.post("/actions/configure-groq")
def configure_groq(req: ConfigureGroqRequest) -> JSONResponse:
    """Configure or update Groq API key with immediate live validation and persistence."""
    from kavach.utils.groq_client import set_groq_api_key, test_groq_connection

    set_groq_api_key(req.api_key, persist=req.persist)
    bench = test_groq_connection() if req.api_key.strip() else {"status": "unconfigured"}
    return JSONResponse({
        "status": "ok" if bench.get("available") or not req.api_key.strip() else "warning",
        "configured": bool(req.api_key.strip()),
        "benchmark": bench,
    })


@app.get("/call/{call_id}/dossier")
def call_dossier(call_id: str) -> JSONResponse:
    """Export Section 65B Indian Evidence Act / Section 63 BSA compliant cybercrime complaint dossier."""
    record = STORE.get(call_id)
    if record is None:
        return JSONResponse({"status": "unknown_call", "detail": call_id}, 404)
    dossier_data = generate_1930_dossier(call_id, record.as_dict())
    return JSONResponse(
        dossier_data,
        headers={"Content-Disposition": f'attachment; filename="1930_dossier_{call_id}.json"'},
    )



def _lan_addresses() -> list[str]:
    """Addresses another device on the same network could actually reach us on.

    A machine has many interfaces and most of them are useless here - loopback, VirtualBox
    host-only adapters, Bluetooth PANs, link-local 169.254 addresses left over from
    interfaces with no DHCP lease. Handing the demo a list including those is how you end
    up typing an address into a phone that was never going to answer, which is exactly
    what happened once. The route-to-the-internet trick finds the interface the OS would
    actually use, and that one is listed first.
    """
    import socket

    found: list[str] = []
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # No packet is sent; connect() on UDP just picks the outbound interface.
        probe.connect(("10.255.255.255", 1))
        found.append(probe.getsockname()[0])
    except OSError:
        pass
    finally:
        probe.close()

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if address not in found:
                found.append(address)
    except OSError:
        pass

    return [
        a for a in found
        if not a.startswith(("127.", "169.254."))
    ]


@app.get("/net")
def network() -> dict:
    """Where to point the second device. Used by the call page to show a join URL."""
    return {"status": "ok", "addresses": _lan_addresses()}


@app.get("/ops", response_model=None)
def operator_console() -> FileResponse | JSONResponse:
    """The operator console: recent calls, every signal beside the others, the decision."""
    return _spa_response()


@app.get("/operator", response_model=None)
def operator_page() -> FileResponse | JSONResponse:
    """Direct link to operator console in the SPA."""
    return _spa_response()


@app.get("/evidence", response_model=None)
def evidence_console() -> FileResponse | JSONResponse:
    """The presentation evidence console: telemetry, robustness matrices, benchmark trajectories."""
    return _spa_response()


@app.get("/console", response_model=None)
def console_page() -> FileResponse | JSONResponse:
    """Direct link to presentation evidence console in the SPA."""
    return _spa_response()


@app.get("/ops/legacy", response_model=None)
def legacy_operator_console() -> FileResponse | JSONResponse:
    """Legacy HTML operator console."""
    page = _DOCS / "ops.html"
    if not page.exists():
        return JSONResponse({"status": "no_ui", "detail": f"{page} not found"}, 404)
    return FileResponse(page)


@app.get("/console/legacy", response_model=None)
def legacy_presentation_console() -> FileResponse | JSONResponse:
    """Legacy HTML presentation console."""
    page = _DOCS / "console.html"
    if not page.exists():
        return JSONResponse({"status": "no_ui", "detail": f"{page} not found"}, 404)
    return FileResponse(page)


@app.post("/analyze")
async def analyze(file: UploadFile = _UPLOAD) -> JSONResponse:
    """Score an uploaded clip end to end with hard size and duration limits."""
    if STATE["model"] is None:
        return _not_trained()

    ext = Path(file.filename or "").suffix.lower()
    if ext and ext not in SUPPORTED_AUDIO_EXTENSIONS:
        return JSONResponse(
            {"status": "invalid_audio_type", "detail": f"Unsupported format: {ext}. Expected WAV, OGG, MP3, M4A, or FLAC"},
            status_code=400,
        )

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            {"status": "payload_too_large", "detail": f"Audio file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit"},
            status_code=413,
        )

    try:
        audio, rate = load_audio(io.BytesIO(raw), target_sr=TARGET_SR)
    except Exception as exc:  # noqa: BLE001 - bad upload is a user error
        return JSONResponse(
            {"status": "unreadable_audio", "detail": f"Could not decode {file.filename!r}: {exc}"},
            status_code=400,
        )

    duration = audio.size / rate
    if duration > MAX_AUDIO_DURATION_S:
        return JSONResponse(
            {"status": "audio_too_long", "detail": f"Audio duration {duration:.1f}s exceeds maximum limit of {MAX_AUDIO_DURATION_S:.0f}s"},
            status_code=400,
        )

    if audio.size < int(1.0 * rate):
        return JSONResponse(
            {
                "status": "insufficient_audio",
                "detail": f"{audio.size / rate:.2f}s decoded; need at least 1s",
            },
            status_code=400,
        )

    session = _session()
    session.push(audio)
    session.flush()
    summary = session.summary()
    if not summary.history:
        return JSONResponse(
            {
                "status": "insufficient_audio",
                "detail": "No analysis window completed; the clip is shorter than 4s",
            },
            status_code=400,
        )
    record = STORE.record(
        label=file.filename or "upload",
        duration_s=round(audio.size / rate, 2),
        windows=summary.windows,
        speech_s=summary.speech_s,
        peak_risk=summary.peak,
        final_risk=summary.final,
        band=summary.band,
        declared_at_s=summary.declared_at,
    )
    return JSONResponse(
        {
            "status": "ok",
            "call_id": record.id,
            "filename": file.filename,
            "duration_s": round(audio.size / rate, 2),
            "summary": {k: v for k, v in vars(summary).items() if k != "history"},
            "history": [vars(h) for h in summary.history],
        }
    )


@app.post("/challenge")
def issue_challenge(kind: str = "digits", length: int | None = None) -> JSONResponse:
    """Mint a challenge and keep the answer server-side with bounded TTL expiration."""
    _prune_challenges()
    if len(CHALLENGES) >= MAX_ACTIVE_CHALLENGES:
        return JSONResponse(
            {"status": "rate_limited", "detail": "Too many pending challenges in queue. Please retry shortly."},
            429,
        )

    try:
        challenge = new_challenge(kind, length)
    except ValueError as exc:
        return JSONResponse({"status": "bad_challenge", "detail": str(exc)}, 400)

    token = secrets.token_urlsafe(16)
    CHALLENGES[token] = StoredChallenge(challenge)
    return JSONResponse(
        {
            "status": "ok",
            "challenge_id": token,
            "kind": challenge.kind,
            "prompt": challenge.prompt,
            "spoken_length": challenge.spoken_length,
            "expires_in_s": CHALLENGE_TTL_S,
        }
    )


@app.post("/challenge/verify")
async def verify_response(
    challenge_id: str = _CHALLENGE_FORM,
    call_id: str | None = Form(default=None),
    file: UploadFile = _UPLOAD,
) -> JSONResponse:
    """Score a recorded answer. Validates audio before burning challenge to prevent transient loss."""
    _prune_challenges()
    record = CHALLENGES.get(challenge_id)
    if record is None:
        return JSONResponse(
            {"status": "unknown_challenge", "detail": "Challenge expired, already answered, or never issued"},
            404,
        )

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        return JSONResponse(
            {"status": "payload_too_large", "detail": f"Verification audio exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit"},
            status_code=413,
        )

    try:
        audio, rate = load_audio(io.BytesIO(raw), target_sr=TARGET_SR)
    except Exception as exc:  # noqa: BLE001 - bad upload is a user error; do not consume token
        return JSONResponse({"status": "unreadable_audio", "detail": str(exc)}, 400)

    # Audio decoded successfully: consume challenge token to prevent replay attacks
    CHALLENGES.pop(challenge_id, None)
    challenge = getattr(record, "challenge", record)
    server_latency_s = round(time.time() - getattr(record, "issued_at", time.time()), 3)

    # The passive detector still runs on the answer
    passive = None
    if STATE["model"] is not None:
        session = _session()
        session.push(audio)
        session.flush()
        summary = session.summary()
        passive = summary.peak if summary.windows else None

    result = verify_challenge(challenge, audio, rate, passive_risk=passive)
    res_dict = result.as_dict()
    # Redact raw secret answer from API response to prevent disclosure in logs/evidence
    res_dict["expected"] = "••••••••"
    res_dict["roundtrip_latency_s"] = server_latency_s

    # Fuse with persistent call record if call_id was provided
    if call_id:
        STORE.update_multisignal(
            call_id,
            challenge_verdict=result.verdict,
            challenge_detail=res_dict,
        )

    return JSONResponse({"status": "ok", **res_dict})


@app.post("/semantic")
async def semantic(
    transcript: str = _TEXT_FORM,
    call_id: str | None = Form(default=None),
    file: UploadFile | None = _OPTIONAL_UPLOAD,
) -> JSONResponse:
    """Score request intent & social engineering pressure. Fuses into call record if call_id supplied."""
    text = (transcript or "").strip()
    if not text and file is not None:
        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                {"status": "payload_too_large", "detail": "Audio file exceeds upload limit"},
                status_code=413,
            )
        try:
            audio, rate = load_audio(io.BytesIO(raw), target_sr=TARGET_SR)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"status": "unreadable_audio", "detail": str(exc)}, 400)
        text = transcribe(audio, rate)
    if not text:
        return JSONResponse(
            {
                "status": "no_transcript",
                "detail": "Provide `transcript` text or an audio file to transcribe",
            },
            400,
        )

    markers = assess_markers(text)
    # The playbook layer runs before the model and is unaffected by it: if Ollama is down,
    # /semantic still answers with both deterministic readings rather than degrading to
    # the generic one.
    scam = assess_scam_patterns(text)
    opinion = analyse_semantics(text)
    level, provenance = combine_semantics(markers.level, opinion, scam.level)
    scam_flagged = scam.level in ("high", "elevated")
    markers_flagged = markers.level in ("high", "critical")
    oob_eligible = scam_flagged or markers_flagged
    oob_reason = (
        f"Indian scam pattern detected: {scam.pattern_label}"
        if scam.pattern_label
        else ("Elevated social engineering pressure" if oob_eligible else "")
    )

    detail = {
        "patterns": markers.as_dict(),
        "scam_patterns": scam.as_dict(),
        "language_model": opinion.as_dict(),
    }
    payload = {
        "status": "ok",
        "transcript": text,
        "level": level,
        "provenance": provenance,
        "oob_eligible": oob_eligible,
        "oob_reason": oob_reason,
        **detail,
    }

    # Fuse with persistent call record if call_id provided
    if call_id:
        STORE.update_multisignal(call_id, semantic_level=level, semantic_detail=detail)

    return JSONResponse(payload)



@app.get("/call/legacy", response_model=None)
def legacy_call_page() -> FileResponse | JSONResponse:
    """Two-party call with the incoming leg scored live (legacy HTML)."""
    page = _DOCS / "call.html"
    if not page.exists():
        return JSONResponse({"status": "no_ui", "detail": f"{page} not found"}, 404)
    return FileResponse(page)


@app.websocket("/rtc/{room}")
async def signalling(ws: WebSocket, room: str) -> None:
    """Relay WebRTC signalling between two peers with room validation and schema checks."""
    if not ROOM_NAME_REGEX.match(room):
        await ws.accept()
        await ws.send_json(
            {"type": "error", "detail": "Invalid room name: must be 3-32 alphanumeric characters, dashes or underscores"}
        )
        await ws.close(code=1008)
        return

    # Sweep abandoned sockets out of every room first, so a room held open by a peer
    # that is already gone counts against neither its own capacity nor the server's.
    for name, existing in list(ROOMS.items()):
        if not _prune_dead_peers(existing):
            ROOMS.pop(name, None)

    if room not in ROOMS and len(ROOMS) >= MAX_ACTIVE_ROOMS:
        await ws.accept()
        await ws.send_json(
            {"type": "error", "detail": "Maximum active room capacity reached. Please try again shortly."}
        )
        await ws.close(code=1008)
        return

    await ws.accept()
    peers = _prune_dead_peers(ROOMS.setdefault(room, []))
    if len(peers) >= 2:
        await ws.send_json({"type": "full", "detail": f"Room {room!r} already has two peers"})
        await ws.close()
        return

    peers.append(ws)
    await ws.send_json(
        {"type": "joined", "room": room, "peers": len(peers), "initiator": len(peers) == 2}
    )
    if len(peers) == 2:
        with contextlib.suppress(Exception):
            await peers[0].send_json({"type": "peer-joined", "peers": 2})

    try:
        while True:
            message = await ws.receive_text()
            if len(message) > MAX_SIGNALING_MSG_LEN:
                continue
            # Validate JSON schema
            try:
                parsed = json.loads(message)
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue

            kind = parsed.get("type")
            # Answered here, never relayed: it exists so a client can prove the socket is
            # still two-way before it trusts the room it is sitting in.
            if kind == "ping":
                await ws.send_json({"type": "pong"})
                continue
            if kind not in RELAYED_SIGNAL_TYPES:
                continue

            await _relay(peers, ws, message)
    except WebSocketDisconnect:
        pass
    finally:
        if ws in peers:
            peers.remove(ws)
        _prune_dead_peers(peers)
        for other in list(peers):
            with contextlib.suppress(Exception):
                await other.send_json({"type": "peer-left"})
        if not peers:
            ROOMS.pop(room, None)


@app.websocket("/stream")
async def stream(ws: WebSocket) -> None:
    """Live scoring with payload alignment, frame size validation, and sanitized errors."""
    await ws.accept()
    if STATE["model"] is None:
        await ws.send_json({"status": "model_not_trained", "detail": STATE["error"]})
        await ws.close()
        return

    session = _session()
    source_rate = TARGET_SR
    # Buffer for live and end-of-stream ASR + India scam-script analysis.
    # Frames are cheap to accumulate: 1 minute of 16 kHz float32 is 3.84 MB.
    pcm_buffer: list[np.ndarray] = []
    last_periodic_samples = 0
    pending_semantic_task: asyncio.Task | None = None
    await ws.send_json({"status": "ready", **STATE.get("meta", {})})

    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if "text" in message and message["text"] is not None:
                try:
                    payload = json.loads(message["text"])
                except Exception:
                    continue

                if payload.get("type") == "config":
                    raw_rate = payload.get("sample_rate", TARGET_SR)
                    try:
                        parsed_rate = int(raw_rate)
                        source_rate = parsed_rate if 8000 <= parsed_rate <= 192000 else TARGET_SR
                    except (ValueError, TypeError):
                        source_rate = TARGET_SR
                    session = _session(sample_rate=source_rate)
                    pcm_buffer.clear()
                    last_periodic_samples = 0
                    await ws.send_json({"status": "configured", "sample_rate": source_rate})
                elif payload.get("type") == "end":
                    tail = session.flush()
                    if tail is not None:
                        try:
                            await ws.send_json({"status": "chunk", **vars(tail)})
                        except Exception:
                            pass
                    summary = session.summary()
                    try:
                        await ws.send_json(
                            {
                                "status": "summary",
                                **{k: v for k, v in vars(summary).items() if k != "history"},
                            }
                        )
                    except Exception:
                        pass

                    # Cancel any in-flight live task
                    if pending_semantic_task and not pending_semantic_task.done():
                        pending_semantic_task.cancel()

                    # -- Option A: end-of-stream comprehensive India scam analysis --
                    total_samples = sum(f.size for f in pcm_buffer) if pcm_buffer else 0
                    if total_samples >= int(source_rate * 0.8):
                        try:
                            full_audio = np.concatenate(pcm_buffer)
                            loop = asyncio.get_running_loop()
                            transcript_text = await loop.run_in_executor(
                                None, transcribe, full_audio, source_rate
                            )
                            if transcript_text and transcript_text.strip():
                                markers = assess_markers(transcript_text)
                                scam = assess_scam_patterns(transcript_text)
                                opinion = analyse_semantics(transcript_text)
                                level, provenance = combine_semantics(
                                    markers.level, opinion, scam.level
                                )
                                scam_flagged = scam.level in ("high", "elevated")
                                markers_flagged = markers.level in ("high", "critical")
                                await ws.send_json({
                                    "status": "semantic",
                                    "transcript": transcript_text,
                                    "level": level,
                                    "provenance": provenance,
                                    "oob_eligible": scam_flagged or markers_flagged,
                                    "oob_reason": scam.pattern_label or "",
                                    "patterns": markers.as_dict(),
                                    "scam_patterns": scam.as_dict(),
                                    "language_model": opinion.as_dict(),
                                })
                            else:
                                await ws.send_json({
                                    "status": "semantic",
                                    "transcript": "",
                                    "level": "none",
                                    "provenance": "no_speech_detected",
                                    "oob_eligible": False,
                                    "oob_reason": "",
                                    "patterns": {"level": "none", "families": [], "markers": []},
                                    "scam_patterns": {"level": "none", "matches": [], "primary_family": None, "pattern_label": None, "axes": []},
                                    "language_model": {"level": "none", "rationale": "No intelligible speech detected in session", "indicators": []},
                                })
                        except Exception as exc:  # noqa: BLE001
                            logger.exception("End-of-stream semantic analysis error")
                            try:
                                await ws.send_json({
                                    "status": "semantic",
                                    "transcript": "",
                                    "level": "none",
                                    "provenance": "analysis_error",
                                    "oob_eligible": False,
                                    "oob_reason": "",
                                    "patterns": {"level": "none", "families": [], "markers": []},
                                    "scam_patterns": {"level": "none", "matches": [], "primary_family": None, "pattern_label": None, "axes": []},
                                    "language_model": {"level": "none", "rationale": f"Semantic analysis error: {str(exc)[:60]}", "indicators": []},
                                })
                            except Exception:
                                pass
                    else:
                        try:
                            await ws.send_json({
                                "status": "semantic",
                                "transcript": "",
                                "level": "none",
                                "provenance": "audio_too_short",
                                "oob_eligible": False,
                                "oob_reason": "",
                                "patterns": {"level": "none", "families": [], "markers": []},
                                "scam_patterns": {"level": "none", "matches": [], "primary_family": None, "pattern_label": None, "axes": []},
                                "language_model": {"level": "none", "rationale": "Audio session too short for analysis", "indicators": []},
                            })
                        except Exception:
                            pass
                    await asyncio.sleep(0.4)
                    break
                continue

            data = message.get("bytes")
            if not data:
                continue
            # Enforce 4-byte float32 alignment and max 1-second frame cap
            if len(data) % 4 != 0 or len(data) > (source_rate * 4):
                continue
            pcm = np.frombuffer(data, dtype=np.float32)
            if not np.isfinite(pcm).all():
                continue
            pcm = np.clip(pcm, -10.0, 10.0)
            pcm_buffer.append(pcm)

            # Live mid-stream evaluation every ~6 seconds of audio
            total_samples = sum(f.size for f in pcm_buffer)
            periodic_stride = int(source_rate * 6)
            if (
                total_samples - last_periodic_samples >= periodic_stride
                and (pending_semantic_task is None or pending_semantic_task.done())
            ):
                last_periodic_samples = total_samples
                max_rolling = int(source_rate * 15)  # 15s context
                recent_chunks: list[np.ndarray] = []
                acc = 0
                for c in reversed(pcm_buffer):
                    recent_chunks.append(c)
                    acc += c.size
                    if acc >= max_rolling:
                        break
                recent_chunks.reverse()
                rolling_audio = np.concatenate(recent_chunks)

                async def _live_semantic_eval(audio_buf: np.ndarray, sr: int) -> None:
                    try:
                        loop = asyncio.get_running_loop()
                        txt = await loop.run_in_executor(None, transcribe, audio_buf, sr)
                        if txt and len(txt.strip()) > 1:
                            mk = assess_markers(txt)
                            sc = assess_scam_patterns(txt)
                            op = analyse_semantics(txt)
                            lvl, prov = combine_semantics(mk.level, op, sc.level)
                            sc_flag = sc.level in ("high", "elevated")
                            mk_flag = mk.level in ("high", "critical")
                            await ws.send_json({
                                "status": "semantic",
                                "transcript": txt,
                                "level": lvl,
                                "provenance": prov,
                                "oob_eligible": sc_flag or mk_flag,
                                "oob_reason": sc.pattern_label or "",
                                "patterns": mk.as_dict(),
                                "scam_patterns": sc.as_dict(),
                                "language_model": op.as_dict(),
                            })
                    except Exception:
                        pass

                pending_semantic_task = asyncio.create_task(_live_semantic_eval(rolling_audio, source_rate))

            for result in session.push(pcm):
                try:
                    await ws.send_json({"status": "chunk", **vars(result)})
                except Exception:
                    break
    except WebSocketDisconnect:
        return
    except Exception:
        logger.exception("WebSocket audio stream error")
        try:
            # Sanitized error response - no raw exception trace leakage
            await ws.send_json({"status": "error", "detail": "Audio stream processing error"})
        except Exception:  # noqa: BLE001, S110
            pass
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001, S110
            pass

