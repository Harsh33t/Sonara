"""One call's worth of scoring state, driven a chunk at a time.

The offline harnesses score a whole file and then aggregate. A live call arrives in
arbitrarily-sized bursts of PCM and has to produce a number every second, so the same
pipeline has to run incrementally: ring-buffer the audio, score each window as it
completes, calibrate it, fold it into the risk estimate, and report.

Everything here is shared by the upload endpoint and the WebSocket, so a file dropped in
the browser and a live microphone go through exactly one implementation. If they diverged,
the demo would be showing something the measurements do not describe.

Nothing in this module invents a score. With no checkpoint or no calibrator the session
refuses to start, because a plausible-looking number from an untrained model is worse than
an error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from kavach.audio.chunker import StreamChunker
from kavach.audio.io import TARGET_SR, resample
from kavach.audio.vad import SileroVAD
from kavach.fusion.calibrate import ScoreFusion
from kavach.fusion.streaming import (
    DEFAULT_DWELL,
    DEFAULT_HALF_LIFE_S,
    DEFAULT_THRESHOLD,
    EmaRiskAggregator,
)
from kavach.signals.prosody import extract_prosody
from kavach.signals.scorer import SignalScorer

# Advisory labels over one calibrated number. Rejection is not an option the system
# offers - at the measured cross-dataset error rate a confident block would be wrong
# often, and being wrong means refusing a real caller.
BANDS = [
    (0.90, "RECOMMEND VERIFICATION"),
    (0.70, "ELEVATED"),
    (0.00, "NO ACTION"),
]


@dataclass
class ChunkResult:
    """What the operator sees after one window of speech."""

    index: int
    end_s: float
    speech_s: float
    instant: float
    smoothed: float
    peak: float           # highest smoothed value: what the verdict is based on
    peak_instant: float   # loudest single window, which the verdict deliberately is not
    band: str
    declared_at: float | None


@dataclass
class SessionSummary:
    windows: int
    speech_s: float
    peak: float
    peak_instant: float
    final: float
    band: str
    declared_at: float | None
    history: list[ChunkResult] = field(default_factory=list)


class StreamingSession:
    """Scores one call incrementally. Not thread-safe: one session per call."""

    # Consecutive zero-speech windows before the energy fallback concludes the VAD is
    # stuck rather than the caller pausing. Four windows is two seconds at the 0.5 s
    # serving hop, longer than a breath and far shorter than a silent call.
    VAD_STUCK_WINDOWS = 4

    def __init__(
        self,
        model,
        extractor,
        calibrator: ScoreFusion,
        vad: SileroVAD | None = None,
        prosody_scorer: SignalScorer | None = None,
        sample_rate: int = TARGET_SR,
        window_s: float = 4.0,
        hop_s: float = 1.0,
        half_life_s: float = DEFAULT_HALF_LIFE_S,
        threshold: float = DEFAULT_THRESHOLD,
        dwell: int = DEFAULT_DWELL,
        use_vad: bool = True,
        warmup_emit: bool = False,
    ):
        if model is None or calibrator is None:
            raise ValueError("a session needs both a checkpoint and a fitted calibrator")
        self.model = model
        self.extractor = extractor
        self.calibrator = calibrator
        self.vad = vad if (vad is not None or not use_vad) else SileroVAD()
        self.prosody_scorer = prosody_scorer
        self.use_vad = use_vad
        self.sample_rate = sample_rate
        self.window_s = window_s
        self.hop_s = hop_s
        self.dwell = dwell

        self.chunker = StreamChunker(
            sample_rate, window_s, hop_s, warmup_emit=warmup_emit, min_warmup_s=1.0
        )
        self.aggregator = EmaRiskAggregator(
            half_life_s=half_life_s, threshold=threshold, dwell_updates=dwell
        )
        self.history: list[ChunkResult] = []
        self._vad_silent_run = 0
        self._peak = 0.0
        self._peak_instant = 0.0
        self._runs = dict.fromkeys((floor for floor, _ in BANDS), 0)

    # -- scoring ----------------------------------------------------------------------

    def _speech_seconds(self, samples: np.ndarray, window_s: float) -> float:
        """Speech this window *adds*, which is one hop after the first window.

        Windows overlap by `window - hop`, so charging each one its whole content would
        count every second of the call several times over and inflate the clock the
        latency is reported in.
        """
        added = window_s if not self.history else min(self.hop_s, window_s)
        if not self.use_vad:
            return added
        tail = samples[-int(added * TARGET_SR) :] if added < window_s else samples
        result = self.vad.segment(tail, TARGET_SR)
        speech_duration = float(result.speech_duration_s)

        # Energy fallback for a VAD that has stopped answering, not for one that is
        # correctly reporting a pause.
        #
        # The frozen 0.0% scores this guards against came from `_speech_seconds` handing
        # the capture rate to a VAD looking at audio already resampled to 16 kHz; that is
        # fixed just above. With the rate right, Silero finds speech in 84-91% of windows
        # on the demo clips, so a genuinely stuck VAD now means a long unbroken run of
        # zeros - not the 6-11 isolated zeros per 65 windows that are simply gaps between
        # words. Overriding each of those individually charged the risk clock for silence
        # and moved genuine audio from 0.166 to 0.374 at the browser's sample rate.
        #
        # So the override waits for a sustained run before deciding the VAD is the
        # problem. If it is, the run is unbroken and the delay is short; if the caller
        # merely paused, their pauses stay pauses.
        if speech_duration > 0.0:
            self._vad_silent_run = 0
        else:
            self._vad_silent_run += 1
            if self._vad_silent_run >= self.VAD_STUCK_WINDOWS and len(tail) > 0:
                rms = float(np.sqrt(np.mean(tail**2)))
                if rms > 0.005:
                    speech_duration = min(added, len(tail) / TARGET_SR)
        return speech_duration

    def _band(self, smoothed: float, instant: float = 0.0) -> str:
        """The highest band the call has reached so far."""
        current = "NO ACTION"
        for floor, label in BANDS:
            if smoothed >= floor:
                current = label
                break
        order = [label for _, label in BANDS]
        previous = self.history[-1].band if self.history else "NO ACTION"
        return current if order.index(current) <= order.index(previous) else previous

    @torch.no_grad()
    def push(self, pcm: np.ndarray) -> list[ChunkResult]:
        """Feed PCM at the session's sample rate; get a result per completed window."""
        out: list[ChunkResult] = []
        for chunk in self.chunker.push(np.asarray(pcm, dtype=np.float32)):
            out.append(self._score_chunk(chunk))
        return out

    def flush(self) -> ChunkResult | None:
        """Score the trailing remainder at end of call, if there is enough of it."""
        chunk = self.chunker.flush(min_fill=0.3)
        return None if chunk is None else self._score_chunk(chunk)

    def _score_chunk(self, chunk) -> ChunkResult:
        # Ensure 16 kHz sample rate for Wav2Vec2 and feature extractors
        if self.sample_rate != TARGET_SR:
            samples_16k = resample(chunk.samples, self.sample_rate, TARGET_SR)
        else:
            samples_16k = chunk.samples

        device = next(self.model.parameters()).device
        waveform = (
            torch.from_numpy(np.ascontiguousarray(samples_16k, dtype=np.float32))
            .unsqueeze(0)
            .to(device)
        )
        # The extractor and the head are configured separately and can land on different
        # devices - a CPU-loaded checkpoint beside a CUDA front-end raises deep inside the
        # first Linear, where the message names neither. One move makes the pairing safe.
        features = self.extractor(waveform).float().to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logit = float(self.model.score(features).float().cpu().numpy()[0])

        speech_s = self._speech_seconds(samples_16k, len(samples_16k) / TARGET_SR)

        # Build feature dict for multi-signal calibrator
        row: dict[str, float] = {"artifact": logit}
        if hasattr(self.calibrator, "signals") and "prosody" in self.calibrator.signals:
            if self.prosody_scorer is not None and speech_s >= 0.4:
                try:
                    p_feats = extract_prosody(samples_16k, TARGET_SR, method="yin")
                    p_score = float(self.prosody_scorer.predict_proba(pd.DataFrame([p_feats]))[0])
                    row["prosody"] = p_score
                except Exception:  # noqa: BLE001
                    row["prosody"] = np.nan
            else:
                row["prosody"] = np.nan

        # P(bonafide) from the fitted calibrator; risk is its complement, flipped once.
        calib_input = pd.DataFrame([row])
        risk = 1.0 - float(self.calibrator.predict_proba(calib_input)[0])

        # A warmup chunk is real audio zero-padded out to a full window, so most of what
        # the model sees is digital silence. Silence reads as bonafide, which drags the
        # estimate toward "no action" exactly when a caller has said least. Measured at
        # the browser's 48 kHz on the demo clips, letting these into the aggregator cost
        # the cloned call 0.859 -> 0.709 and one XTTS clip 0.806 -> 0.272, while genuine
        # audio did not move at all - the whole effect was missed attacks. So a partial
        # chunk is scored and returned, because the graph should move from the first
        # second, but it does not touch the aggregator, the peak, or the band. The verdict
        # stays a statement about full windows of the length the head was trained on.
        #
        # Only warmup is excluded, not every padded chunk: the flush at end of call is
        # padded too, but that padding stands for audio that will never arrive, and it is
        # the last honest look at the call.
        warmup = getattr(chunk, "is_warmup", False)
        if speech_s > 0.0 and not warmup:
            update = self.aggregator.update(risk, speech_s)
            smoothed = update.smoothed
            # Two different quantities, kept apart. `peak` is the highest *smoothed*
            # value, which is what "sustained" means and what `_band` reads - conflating
            # the raw per-chunk risk into it produced a call reporting "peak 0.910" beside
            # "NO ACTION", because a single loud window pushed the number while the
            # smoothed trace never crossed 0.70. A figure the verdict disagrees with is
            # worse than no figure, so the loudest single window is reported separately.
            self._peak = max(self._peak, smoothed)
            self._peak_instant = max(self._peak_instant, risk)
        else:
            smoothed = self.aggregator.smoothed if self.aggregator.updates > 0 else 0.0

        band = (
            self.history[-1].band
            if warmup and self.history
            else self._band(smoothed, instant=risk if speech_s > 0.0 else 0.0)
        )
        result = ChunkResult(
            index=chunk.index,
            end_s=round(chunk.end_s, 2),
            speech_s=round(speech_s, 2),
            instant=round(risk, 4),
            smoothed=round(smoothed, 4),
            peak=round(self._peak, 4),
            peak_instant=round(self._peak_instant, 4),
            band=band,
            declared_at=(
                round(self.aggregator.declared_at, 2)
                if self.aggregator.declared_at is not None
                else None
            ),
        )
        self.history.append(result)
        return result

    # -- reporting --------------------------------------------------------------------

    def summary(self) -> SessionSummary:
        return SessionSummary(
            windows=len(self.history),
            speech_s=round(self.aggregator.speech_seconds, 2),
            peak=round(self._peak, 4),
            peak_instant=round(self._peak_instant, 4),
            final=round(self.aggregator.smoothed, 4),
            band=self.history[-1].band if self.history else "NO ACTION",
            declared_at=(
                round(self.aggregator.declared_at, 2)
                if self.aggregator.declared_at is not None
                else None
            ),
            history=list(self.history),
        )
