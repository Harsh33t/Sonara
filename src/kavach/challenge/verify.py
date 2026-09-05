"""Scoring a caller's answer to a challenge.

Three independent things are measured, and they are reported separately because they fail
for different reasons and a single blended number would hide which one fired.

**Content.** Did they say the right thing? Transcribed with faster-whisper and compared as
a sequence, so a five-digit answer with one digit wrong scores 0.8 rather than failing
outright - narrowband ASR does mishear digits, and treating that as fraud would punish the
line rather than the caller.

**Latency.** How long after the prompt did speech start? A person answers in roughly
0.3-1.5 s. A live synthesis pipeline has to accept the text, run inference and play the
result, which is seconds. This is the measurement that catches an attacker who *can*
produce the right content.

**Passive risk.** The artifact detector, run on the response audio itself. Weak on
telephony, which is why the other two exist, but it costs nothing to include and it is the
only one of the three that speaks to real-time voice conversion.

**There is no calibrated probability here, and there will not be one until there is data.**
Fitting fusion weights needs a labelled corpus of genuine and attacked challenge responses,
and Kavach has none - so the verdict is an explicit, documented rule over the three
measurements, labelled as a rule. Inventing a probability from an unfitted blend would be
exactly the kind of number this project refuses to ship.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np

from kavach.audio.io import TARGET_SR
from kavach.audio.vad import SileroVAD
from kavach.challenge.prompts import DIGIT_WORDS, Challenge

# A person hearing a short prompt begins answering inside this window. Below the floor the
# answer began before the prompt could have been understood, which is its own anomaly;
# above the ceiling something is generating rather than remembering.
HUMAN_ONSET_MIN_S = 0.15
HUMAN_ONSET_MAX_S = 2.5

# Content below this is not a mishearing, it is a different answer.
CONTENT_PASS = 0.8

# Phrases that only ever appear in the prompt, never in an answer. If the transcript
# contains one, the microphone captured the challenge being read out - over speakers, with
# echo cancellation deliberately off so the detector sees unprocessed audio. The recording
# then contains the digits before the caller says anything, so content scores near 100%
# and every answer passes. That is a measurement failure, not a caller behaviour, and it
# has to be reported as one: silently passing is far worse than refusing to score.
PROMPT_MARKERS = (
    "digits back",
    "read these digits",
    "repeat these words",
    "back to me",
)


@dataclass
class ChallengeResult:
    """Everything measured about one answer, and the rule's reading of it."""

    kind: str
    expected: str
    heard: str
    content_score: float
    onset_s: float | None
    onset_plausible: bool | None
    passive_risk: float | None
    verdict: str
    reasons: list[str]

    def as_dict(self, redact_secret: bool = True) -> dict:
        d = asdict(self)
        if redact_secret:
            d["expected"] = "••••••••"
        return d


def normalise(text: str, kind: str) -> str:
    """Reduce a transcript to the form the challenge is scored in.

    Whisper returns "4 7 2", "four seven two" or "472" for the same speech, so digits are
    mapped to numerals and everything else is stripped. Without this the content score
    would measure transcription style rather than what the caller said.
    """
    lowered = text.lower().strip()
    if kind == "digits":
        tokens = re.findall(r"[a-z]+|\d", lowered)
        out = []
        for token in tokens:
            if token.isdigit():
                out.append(token)
            elif token in DIGIT_WORDS:
                out.append(DIGIT_WORDS[token])
        return "".join(out)
    return " ".join(re.findall(r"[a-z]+", lowered))


def sequence_score(expected: str, heard: str, kind: str) -> float:
    """Fraction of the expected sequence recovered, found anywhere in what was heard.

    Not exact match: an 8 kHz line mishears digits, and failing a caller for one wrong
    digit would blame them for the channel. One error in five scores 0.8 and still passes.

    Not anchored either, which matters more than it looks. People preface an answer -
    "sure, it's four seven two nine one" - and `normalise` maps spoken homophones, so
    "sure, it's" contributes stray digits of its own. Measured on real speech, twenty
    seconds of unrelated prose normalised to "24" purely from the words *for* and *to*.
    Anchored matching would count those as insertions and fail a correct answer, so the
    expected sequence is matched against the best-fitting stretch of the transcript: the
    first row starts at zero (a free start) and the best cell of the last row is taken (a
    free end), which is standard approximate substring matching.
    """
    a = list(expected) if kind == "digits" else expected.split()
    b = list(heard) if kind == "digits" else heard.split()
    if not a or not b:
        return 0.0

    # Row 0 is all zeros: the match may begin at any position in `heard` for free.
    previous = [0] * (len(b) + 1)
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (x != y),
                )
            )
        previous = current
    # Best cell of the final row: the match may end anywhere, also for free.
    return max(0.0, 1.0 - min(previous) / len(a))


def speech_onset(
    audio: np.ndarray, sample_rate: int = TARGET_SR, vad: SileroVAD | None = None
) -> float | None:
    """Seconds from the start of the recording to the first speech.

    The recording is expected to begin the moment the prompt finished, so this is response
    latency. Returns None when no speech is found at all, which is a state and not a zero.
    """
    detector = vad or SileroVAD()
    result = detector.segment(np.asarray(audio, dtype=np.float32), sample_rate)
    if not result.speech:
        return None
    return float(result.speech[0].start_s)


_CACHED_WHISPER = None


def transcribe(
    audio: np.ndarray,
    sample_rate: int = TARGET_SR,
    model=None,
    task: str = "translate",
) -> str:
    """Whisper transcript of the response. Loads a small multilingual model lazily on first use.

    Using task='translate' ensures that speech in Hindi or regional Indian languages is
    translated into English text, which then matches both generic coercion markers and
    India scam playbook rules. English and Hinglish speech are accurately preserved.
    """
    global _CACHED_WHISPER
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return ""
    if sample_rate != TARGET_SR:
        from kavach.audio.io import resample
        arr = resample(arr, sample_rate, TARGET_SR)

    if model is None:
        try:
            from kavach.utils.groq_client import is_groq_available, groq_transcribe
            if is_groq_available():
                groq_text = groq_transcribe(arr, TARGET_SR)
                if groq_text is not None:
                    return groq_text.strip()
        except Exception:
            pass

        if _CACHED_WHISPER is None:
            import torch
            from faster_whisper import WhisperModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            _CACHED_WHISPER = WhisperModel("base", device=device, compute_type=compute_type)
        model = _CACHED_WHISPER
    segments, _ = model.transcribe(
        arr,
        task=task,
        beam_size=1,
    )
    return " ".join(segment.text for segment in segments).strip()


def verify(
    challenge: Challenge,
    audio: np.ndarray,
    sample_rate: int = TARGET_SR,
    passive_risk: float | None = None,
    vad: SileroVAD | None = None,
    asr_model=None,
    transcript: str | None = None,
) -> ChallengeResult:
    """Score one answer. `transcript` skips ASR, which the tests use.

    The verdict is a **rule**, not a fitted model, and says so. Each clause names the
    threat it addresses so a reader can check the reasoning rather than trust the label.
    """
    heard_raw = transcript if transcript is not None else transcribe(audio, sample_rate, asr_model)
    heard = normalise(heard_raw, challenge.kind)
    content = sequence_score(challenge.expected, heard, challenge.kind)
    onset = speech_onset(audio, sample_rate, vad)
    plausible = None if onset is None else HUMAN_ONSET_MIN_S <= onset <= HUMAN_ONSET_MAX_S

    reasons: list[str] = []

    lowered = heard_raw.lower()
    echoed = [m for m in PROMPT_MARKERS if m in lowered]
    if echoed:
        return ChallengeResult(
            kind=challenge.kind,
            expected=challenge.expected,
            heard=heard,
            content_score=round(content, 4),
            onset_s=None if onset is None else round(onset, 3),
            onset_plausible=plausible,
            passive_risk=None if passive_risk is None else round(float(passive_risk), 4),
            verdict="INVALID",
            reasons=[
                (
                    "the recording contains the prompt itself, so the microphone picked up "
                    "the challenge from the speakers - use headphones, or record manually "
                    "after the prompt has finished"
                ),
                f"heard the prompt phrase {echoed[0]!r} in the answer",
            ],
        )

    if onset is None:
        reasons.append("no speech in the response window")
    elif not plausible:
        reasons.append(
            f"answer began {onset:.2f}s after the prompt, outside the "
            f"{HUMAN_ONSET_MIN_S:.2f}-{HUMAN_ONSET_MAX_S:.1f}s a person takes"
        )
    if content < CONTENT_PASS:
        reasons.append(
            f"heard {heard!r} against {challenge.expected!r} ({content:.0%} of the sequence)"
        )
    if passive_risk is not None and passive_risk >= 0.7:
        reasons.append(f"the response audio itself scores {passive_risk:.2f} risk")

    if onset is None or content < CONTENT_PASS:
        verdict = "FAILED"
    elif plausible is False or (passive_risk is not None and passive_risk >= 0.7):
        verdict = "SUSPICIOUS"
    else:
        verdict = "PASSED"

    return ChallengeResult(
        kind=challenge.kind,
        expected=challenge.expected,
        heard=heard,
        content_score=round(content, 4),
        onset_s=None if onset is None else round(onset, 3),
        onset_plausible=plausible,
        passive_risk=None if passive_risk is None else round(float(passive_risk), 4),
        verdict=verdict,
        reasons=reasons,
    )
