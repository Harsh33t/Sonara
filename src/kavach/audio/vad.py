"""Silero VAD wrapper that keeps non-speech as a first-class output.

Most VAD wrappers throw silence away. Kavach cannot: Phase 3's silence-forensics scorer
runs *only* on VAD-negative frames, on the theory that synthetic audio has unnaturally
clean and unnaturally constant noise floors between words - no room tone, no breath, no
mouth clicks. So `segment()` returns both sides of the partition.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from kavach.audio.io import TARGET_SR, resample

# Silero supports exactly these two rates.
SUPPORTED_RATES = (8000, 16000)


@dataclass(frozen=True)
class Segment:
    start: int  # inclusive sample index
    end: int  # exclusive sample index
    sample_rate: int

    @property
    def start_s(self) -> float:
        return self.start / self.sample_rate

    @property
    def end_s(self) -> float:
        return self.end / self.sample_rate

    @property
    def duration_s(self) -> float:
        return (self.end - self.start) / self.sample_rate

    def slice(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x[self.start : self.end], dtype=np.float32)


@dataclass
class VadResult:
    speech: list[Segment]
    non_speech: list[Segment]
    sample_rate: int
    n_samples: int

    @property
    def speech_duration_s(self) -> float:
        return sum(s.duration_s for s in self.speech)

    @property
    def non_speech_duration_s(self) -> float:
        return sum(s.duration_s for s in self.non_speech)

    @property
    def speech_ratio(self) -> float:
        total = self.n_samples / self.sample_rate
        return self.speech_duration_s / total if total > 0 else 0.0

    def speech_audio(self, x: np.ndarray) -> np.ndarray:
        """Concatenated speech only. Feeds the artifact detector."""
        return _gather(x, self.speech)

    def non_speech_audio(self, x: np.ndarray) -> np.ndarray:
        """Concatenated silence only. Feeds Phase 3 silence forensics."""
        return _gather(x, self.non_speech)


def _gather(x: np.ndarray, segments: list[Segment]) -> np.ndarray:
    if not segments:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate([s.slice(x) for s in segments])


@lru_cache(maxsize=1)
def _load_model():
    """Load once per process. The silero-vad wheel ships the weights, so this is offline."""
    from silero_vad import load_silero_vad

    return load_silero_vad()


class SileroVAD:
    """Speech/non-speech partition.

    Defaults are tuned for telephony rather than for clean audio: a lower threshold,
    because codec-degraded speech is quieter and less confidently detected, and a short
    min_silence so inter-word gaps survive as separate silence segments instead of being
    swallowed into the surrounding speech.
    """

    def __init__(
        self,
        threshold: float = 0.45,
        min_speech_ms: int = 200,
        min_silence_ms: int = 100,
        speech_pad_ms: int = 30,
    ):
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.min_silence_ms = min_silence_ms
        self.speech_pad_ms = speech_pad_ms

    def segment(self, x: np.ndarray, sample_rate: int = TARGET_SR) -> VadResult:
        import torch
        from silero_vad import get_speech_timestamps

        audio = np.asarray(x, dtype=np.float32).reshape(-1)
        rate = sample_rate
        if rate not in SUPPORTED_RATES:
            audio = resample(audio, rate, TARGET_SR)
            rate = TARGET_SR

        if audio.size == 0:
            return VadResult([], [], rate, 0)

        stamps = get_speech_timestamps(
            torch.from_numpy(audio),
            _load_model(),
            sampling_rate=rate,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_ms,
            min_silence_duration_ms=self.min_silence_ms,
            speech_pad_ms=self.speech_pad_ms,
            return_seconds=False,
        )
        speech = [Segment(int(s["start"]), int(s["end"]), rate) for s in stamps]
        speech = _merge_overlaps(speech, rate)
        non_speech = complement(speech, audio.size, rate)
        return VadResult(speech, non_speech, rate, audio.size)


def _merge_overlaps(segments: list[Segment], sample_rate: int) -> list[Segment]:
    """speech_pad_ms can push adjacent segments into each other; merge so the
    complement is a clean partition rather than containing negative-length gaps."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: s.start)
    merged = [ordered[0]]
    for seg in ordered[1:]:
        last = merged[-1]
        if seg.start <= last.end:
            merged[-1] = Segment(last.start, max(last.end, seg.end), sample_rate)
        else:
            merged.append(seg)
    return merged


def complement(
    speech: list[Segment], n_samples: int, sample_rate: int, min_samples: int = 1
) -> list[Segment]:
    """Everything the VAD did not call speech, as explicit segments."""
    gaps: list[Segment] = []
    cursor = 0
    for seg in speech:
        if seg.start - cursor >= min_samples:
            gaps.append(Segment(cursor, seg.start, sample_rate))
        cursor = max(cursor, seg.end)
    if n_samples - cursor >= min_samples:
        gaps.append(Segment(cursor, n_samples, sample_rate))
    return gaps
