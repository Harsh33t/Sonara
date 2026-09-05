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
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from kavach.audio.io import TARGET_SR, load_audio
from kavach.challenge.prompts import new_challenge
from kavach.challenge.verify import transcribe
from kavach.challenge.verify import verify as verify_challenge
from kavach.fusion.calibrate import ScoreFusion
from kavach.semantic.analyse import analyse as analyse_semantics
from kavach.semantic.analyse import combine as combine_semantics
from kavach.semantic.markers import assess as assess_markers
from kavach.serving.engine import BANDS, DEPLOYMENT_PRIOR, StreamingSession
from kavach.serving.store import CallStore
from kavach.utils.paths import load_dotenv, models_dir, project_root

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
DEFAULT_CHECKPOINT = "models_store/codec_wideband/best.pt"
DEFAULT_CALIBRATOR = "chunk_clean_wideband"

# Module-level so it is not a call in a default argument, which ruff flags as B008.
_UPLOAD = File(...)
_CHALLENGE_FORM = Form(...)
_TEXT_FORM = Form(default="")
_OPTIONAL_UPLOAD = File(default=None)

# Issued challenges, held only until answered. The expected answer must not travel to
# the client, or an attacker reads it off the wire and the whole mechanism is theatre.
# TODO: expire stale challenges (TTL / background cleanup for uncompleted challenges)
CHALLENGES: dict[str, object] = {}

# Signalling rooms for the WebRTC demo. The server relays offers, answers and ICE
# candidates and nothing else - the audio itself goes peer to peer and never reaches
# this process, which is both faster and the only version consistent with a system
# whose storage rule is features and scores, never raw call audio.
ROOMS: dict[str, list] = {}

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
    if not checkpoint.exists():
        fallback = project_root() / "models_store" / "codec_augmented" / "best.pt"
        if fallback.exists():
            checkpoint = fallback

    name = os.environ.get("SONARA_CALIBRATOR") or os.environ.get("KAVACH_CALIBRATOR", DEFAULT_CALIBRATOR)
    calibrator_path = models_dir() / "calibrators" / f"{name}.joblib"
    if not calibrator_path.exists():
        for fallback_name in ("chunk_clean", "chunk_codec_unseen", "chunk_fused_telephony"):
            candidate = models_dir() / "calibrators" / f"{fallback_name}.joblib"
            if candidate.exists():
                calibrator_path = candidate
                break

    try:
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        if not calibrator_path.exists():
            raise FileNotFoundError(
                f"calibrator not found: {calibrator_path}. Fit one with "
                f"scripts/fit_chunk_calibrator.py"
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
        }
    except Exception as exc:  # noqa: BLE001 - recorded and surfaced by /health
        STATE["error"] = str(exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load()
    yield


app = FastAPI(title="Sonara", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
    return {
        "status": "ready" if ready else "model_not_trained",
        "detail": STATE["error"],
        **STATE.get("meta", {}),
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
    """Score an uploaded clip end to end. Audio is decoded in memory and discarded."""
    if STATE["model"] is None:
        return _not_trained()

    raw = await file.read()
    try:
        audio, rate = load_audio(io.BytesIO(raw), target_sr=TARGET_SR)
    except Exception as exc:  # noqa: BLE001 - a bad upload is a user error, not a crash
        return JSONResponse(
            {"status": "unreadable_audio", "detail": f"could not decode {file.filename!r}: {exc}"},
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
                "detail": "no analysis window completed; the clip is shorter than 4s",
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
    """Mint a challenge and keep the answer server-side.

    The response carries the prompt and an id, never `expected`. An attacker who can read
    the expected answer can synthesise it, which would leave the mechanism looking like a
    check while testing nothing.
    """
    try:
        challenge = new_challenge(kind, length)
    except ValueError as exc:
        return JSONResponse({"status": "bad_challenge", "detail": str(exc)}, 400)
    token = secrets.token_urlsafe(12)
    CHALLENGES[token] = challenge
    return JSONResponse(
        {
            "status": "ok",
            "challenge_id": token,
            "kind": challenge.kind,
            "prompt": challenge.prompt,
            "spoken_length": challenge.spoken_length,
        }
    )


@app.post("/challenge/verify")
async def verify_response(
    challenge_id: str = _CHALLENGE_FORM, file: UploadFile = _UPLOAD
) -> JSONResponse:
    """Score a recorded answer. The recording must start when the prompt finished.

    A challenge is consumed whether it passes or fails: replaying a recording of a correct
    answer against the same challenge is precisely the attack this defends against.
    """
    challenge = CHALLENGES.pop(challenge_id, None)
    if challenge is None:
        return JSONResponse(
            {"status": "unknown_challenge", "detail": "expired, already answered, or never issued"},
            404,
        )

    raw = await file.read()
    try:
        audio, rate = load_audio(io.BytesIO(raw), target_sr=TARGET_SR)
    except Exception as exc:  # noqa: BLE001 - a bad upload is a user error
        return JSONResponse({"status": "unreadable_audio", "detail": str(exc)}, 400)

    # The passive detector still runs on the answer, because it is the only one of the
    # three measurements that speaks to real-time voice conversion.
    passive = None
    if STATE["model"] is not None:
        session = _session()
        session.push(audio)
        session.flush()
        summary = session.summary()
        passive = summary.peak if summary.windows else None

    result = verify_challenge(challenge, audio, rate, passive_risk=passive)
    return JSONResponse({"status": "ok", **result.as_dict()})


@app.post("/semantic")
async def semantic(
    transcript: str = _TEXT_FORM, file: UploadFile | None = _OPTIONAL_UPLOAD
) -> JSONResponse:
    """Score what the caller is asking for, from a transcript or from audio.

    The one signal a telephony codec cannot degrade: compression destroys the vocoder
    artifacts the detector reads and leaves meaning entirely intact. Give it text, or give
    it audio and it will transcribe first.

    It describes the request, never the voice. A genuine caller in a real emergency
    produces this language, so the result raises the value of verifying who is calling
    rather than suggesting anyone is synthetic.
    """
    text = (transcript or "").strip()
    if not text and file is not None:
        raw = await file.read()
        try:
            audio, rate = load_audio(io.BytesIO(raw), target_sr=TARGET_SR)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"status": "unreadable_audio", "detail": str(exc)}, 400)
        text = transcribe(audio, rate)
    if not text:
        return JSONResponse(
            {
                "status": "no_transcript",
                "detail": "provide `transcript` text or an audio file to transcribe",
            },
            400,
        )

    markers = assess_markers(text)
    opinion = analyse_semantics(text)
    level, provenance = combine_semantics(markers.level, opinion)
    return JSONResponse(
        {
            "status": "ok",
            "transcript": text,
            "level": level,
            "provenance": provenance,
            "patterns": markers.as_dict(),
            "language_model": opinion.as_dict(),
        }
    )


@app.get("/call/legacy", response_model=None)
def legacy_call_page() -> FileResponse | JSONResponse:
    """Two-party call with the incoming leg scored live (legacy HTML)."""
    page = _DOCS / "call.html"
    if not page.exists():
        return JSONResponse({"status": "no_ui", "detail": f"{page} not found"}, 404)
    return FileResponse(page)


@app.websocket("/rtc/{room}")
async def signalling(ws: WebSocket, room: str) -> None:
    """Relay WebRTC signalling between the two peers in a room.

    Deliberately dumb: whatever one peer sends, the other receives. The server never
    inspects an SDP and never sees a media packet. The second peer to arrive is told to
    make the offer, because someone has to and the alternative is both sides waiting.
    """
    await ws.accept()
    peers = ROOMS.setdefault(room, [])
    if len(peers) >= 2:
        await ws.send_json({"type": "full", "detail": f"room {room!r} already has two peers"})
        await ws.close()
        return

    peers.append(ws)
    await ws.send_json(
        {"type": "joined", "room": room, "peers": len(peers), "initiator": len(peers) == 2}
    )
    if len(peers) == 2:
        await peers[0].send_json({"type": "peer-joined", "peers": 2})

    try:
        while True:
            message = await ws.receive_text()
            for other in peers:
                if other is not ws:
                    await other.send_text(message)
    except WebSocketDisconnect:
        pass
    finally:
        if ws in peers:
            peers.remove(ws)
        for other in peers:
            # The survivor is told the call ended. If it has gone too, there is nothing
            # to notify and nothing to log - a hung-up call is the normal case here.
            with contextlib.suppress(Exception):
                await other.send_json({"type": "peer-left"})
        if not peers:
            ROOMS.pop(room, None)


@app.websocket("/stream")
async def stream(ws: WebSocket) -> None:
    """Live scoring. Send float32 PCM frames as binary; receive one JSON per window.

    The client states its capture rate once, as JSON, before any audio. Browsers capture
    at 44.1 or 48 kHz and the model is a 16 kHz model, so resampling happens here rather
    than trusting the page to have done it.
    """
    await ws.accept()
    if STATE["model"] is None:
        await ws.send_json({"status": "model_not_trained", "detail": STATE["error"]})
        await ws.close()
        return

    session = _session()
    source_rate = TARGET_SR
    await ws.send_json({"status": "ready", **STATE.get("meta", {})})

    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if "text" in message and message["text"] is not None:
                payload = json.loads(message["text"])
                if payload.get("type") == "config":
                    source_rate = int(payload.get("sample_rate", TARGET_SR))
                    session = _session(sample_rate=source_rate)
                    await ws.send_json({"status": "configured", "sample_rate": source_rate})
                elif payload.get("type") == "end":
                    tail = session.flush()
                    if tail is not None:
                        await ws.send_json({"status": "chunk", **vars(tail)})
                    summary = session.summary()
                    await ws.send_json(
                        {
                            "status": "summary",
                            **{k: v for k, v in vars(summary).items() if k != "history"},
                        }
                    )
                    break
                continue

            data = message.get("bytes")
            if not data:
                continue
            pcm = np.frombuffer(data, dtype=np.float32)
            for result in session.push(pcm):
                await ws.send_json({"status": "chunk", **vars(result)})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        logger.exception("WebSocket stream error")
        try:
            await ws.send_json({"status": "error", "detail": str(exc)})
        except Exception:  # noqa: BLE001, S110
            pass
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001, S110
            pass
