"""A local LLM's reading of the transcript, on top of the deterministic markers.

Qwen2.5 7B through Ollama, on the same GPU as the detector - about 4.7 GB beside the
detector's 2.2 GB, comfortably inside 12 GB. Local because the audio and its transcript
are somebody's phone call, and sending those to a third-party API to be scored would be a
worse privacy failure than anything the system is defending against.

**The model is a second opinion, not the verdict.** It catches what patterns cannot -
implication, an unusual request phrased politely, a story that does not hang together -
and it also hallucinates, flatters, and occasionally refuses. So its output is reported
beside the deterministic markers rather than replacing them, and when it is unavailable or
returns nonsense the marker layer still answers. Nothing here falls back to a plausible
number: an absent model is reported absent.

Same standing rule as `markers.py`, and it matters more here because a language model
sounds authoritative: **this reads the request, not the voice.** A genuine caller in a real
emergency produces exactly this language.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

DEFAULT_MODEL = "qwen2.5:7b-instruct"
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
# The first call pays for Ollama loading ~4.7 GB into VRAM and can take well over 30 s;
# measured steady state afterwards is 0.8-3.0 s. A short timeout therefore fails exactly
# once, on the first call of a demo, and reports the model as unavailable when it is merely
# waking up - so the default is generous and the caller can tighten it.
TIMEOUT_S = 120.0

# Asks for structure and for evidence, and explicitly forbids the one thing a language
# model will otherwise volunteer: a claim about whether the voice is real. It cannot hear
# the audio, so any such judgement would be invention dressed as analysis.
SYSTEM_PROMPT = """You analyse transcripts of phone calls for signs of social engineering.

You are reading text only. You have NOT heard the audio and know nothing about whether the
voice is genuine or synthetic. Never comment on the voice.

Judge only the REQUEST: what is being asked for, how much pressure is applied, and whether
the caller discourages the listener from checking.

Reply with JSON only, no prose around it:
{"level": "none|notable|elevated|high",
 "summary": "one sentence, plain language, addressed to a call-centre operator",
 "signals": ["short phrases naming what you noticed"],
 "benign_explanation": "the most plausible innocent reading of this call"}

`benign_explanation` is required and must be a genuine attempt, because a distressed
relative and a fraudster say similar things and the operator needs both readings."""


@dataclass
class LlmOpinion:
    available: bool
    level: str | None
    summary: str
    signals: list[str]
    benign_explanation: str
    model: str
    detail: str = ""

    def as_dict(self) -> dict:
        return {
            "available": self.available,
            "level": self.level,
            "summary": self.summary,
            "signals": self.signals,
            "benign_explanation": self.benign_explanation,
            "model": self.model,
            "detail": self.detail,
        }

    @classmethod
    def unavailable(cls, model: str, detail: str) -> LlmOpinion:
        """No opinion is a state, not a neutral score."""
        return cls(False, None, "", [], "", model, detail)


def _extract_json(text: str) -> dict | None:
    """Pull the object out of whatever the model wrapped it in.

    Instruction-tuned models add ```json fences and preambles however firmly you ask them
    not to, so the parse is tolerant of packaging and strict about content.
    """
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        candidate = brace.group(0) if brace else None
    if candidate is None:
        return None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def analyse(
    transcript: str,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    timeout_s: float = TIMEOUT_S,
    _post=None,
) -> LlmOpinion:
    """Ask the local model what the caller is asking for. `_post` is injected by tests."""
    if not transcript.strip():
        return LlmOpinion.unavailable(model, "empty transcript")

    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": f"Call transcript:\n\n{transcript.strip()}",
        "stream": False,
        "options": {"temperature": 0.1},
    }

    try:
        if _post is not None:
            raw = _post(payload)
        else:
            import httpx

            response = httpx.post(
                f"{host}/api/generate", json=payload, timeout=timeout_s
            )
            response.raise_for_status()
            raw = response.json().get("response", "")
    except Exception as exc:  # noqa: BLE001 - an absent model is a state, not a crash
        return LlmOpinion.unavailable(model, f"{type(exc).__name__}: {str(exc)[:120]}")

    parsed = _extract_json(raw or "")
    if parsed is None:
        return LlmOpinion.unavailable(model, "model did not return usable JSON")

    level = str(parsed.get("level", "")).lower().strip()
    if level not in {"none", "notable", "elevated", "high"}:
        # A model inventing its own scale is not an opinion this system can use.
        return LlmOpinion.unavailable(model, f"model returned unknown level {level!r}")

    signals = parsed.get("signals") or []
    if not isinstance(signals, list):
        signals = [str(signals)]

    return LlmOpinion(
        available=True,
        level=level,
        summary=str(parsed.get("summary", "")).strip(),
        signals=[str(s).strip() for s in signals][:6],
        benign_explanation=str(parsed.get("benign_explanation", "")).strip(),
        model=model,
    )


def combine(marker_level: str, opinion: LlmOpinion) -> tuple[str, str]:
    """One level to show, and a sentence saying where it came from.

    The higher of the two is taken, deliberately. They are looking for different things -
    patterns catch explicit asks, the model catches implication - so a hit from either is
    a reason to verify. Disagreement is surfaced rather than averaged away, because
    "the model saw something the patterns missed" is exactly what an operator needs told.
    """
    order = ["none", "notable", "elevated", "high"]
    if not opinion.available or opinion.level is None:
        return marker_level, "patterns only; the language model was unavailable"
    highest = max(marker_level, opinion.level, key=order.index)
    if marker_level == opinion.level:
        return highest, "patterns and the language model agree"
    higher = "the language model" if opinion.level == highest else "the patterns"
    return highest, f"{higher} read this higher; the more cautious reading is shown"
