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

import os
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
#
# These floors are read against a risk that has had `DEPLOYMENT_PRIOR` applied. Changing
# one without the other moves the operating point silently: the same 0.90 means a very
# different raw score at a 0.5 prior than at a 0.9 one. README and evidence.md quote
# 0.50/0.70, which described an earlier build; the served numbers are these.
BANDS = [
    (0.90, "RECOMMEND VERIFICATION"),
    (0.70, "ELEVATED"),
    (0.00, "NO ACTION"),
]

# Expected bonafide rate of the incoming call stream.
#
# `ScoreFusion` is fitted with class_weight="balanced", so the probability it emits is
# expressed against a 50/50 base rate: it answers "given an even mix of real and
# synthetic callers, which is this?". A call stream is not an even mix. Left uncorrected
# the effect is large and one-directional - a window the model itself scores as exactly
# undecided (raw log-likelihood ratio 0.0, P(bonafide) == P(spoof)) came back as risk
# 0.894, which is ELEVATED, because the 50% risk point sits at a raw score of +2.97
# rather than at 0.
#
# `predict_proba` has taken a `prior` for exactly this since the calibrator was written
# and eval_fusion.py passes one; the serving path never did, so every live call was
# scored against a base rate nobody deploys into.
#
# 0.7 is measured, not assumed. scripts/eval_operating_point.py swept prior against band
# floor over 600 In-the-Wild calls (280 human, 184 clone) and this is where the curve is
# worth sitting - 71.7% of clones caught for 5.4% of genuine callers challenged:
#
#     prior  floor   humans flagged   clones caught
#     fitted  0.50            9.6%           81.5%
#     0.70    0.70            5.4%           71.7%   <- here
#     fitted  0.90            4.6%           66.8%
#     0.90    0.90            1.8%           46.2%
#
# 0.9 was the first choice here and it was wrong: it caught fewer than half the clones,
# which is not a fraud detector. Detection was worth the extra ~2.5 points of false
# alarm because the action on this side of the line is "ask the caller to verify", not
# "reject the caller" - a challenge costs a real person seconds, and the whole system is
# built to never spend more than that on them.
#
# Note from the same sweep that this and the band floors are ONE knob, not two: prior
# 0.90 with a 0.50 floor lands on exactly the same 4.6%/66.8% as the fitted prior with a
# 0.90 floor. Moving both is moving one thing twice.
#
# The shift is a constant in log-odds, so it cannot reorder anything and EER is unchanged
# at 13.58% wherever it is set. It chooses where the errors fall; it does not reduce
# them. Only a better checkpoint does that.
DEPLOYMENT_PRIOR = float(os.environ.get("SONARA_BONAFIDE_PRIOR", "0.7"))

# How far below a band's floor the smoothed risk must fall, and for how many consecutive
# updates, before the live band steps back down. Two conditions rather than one because
# either alone flaps: a bare floor test oscillates on a boundary, and a bare run test
# steps down off a value still grazing it. Four updates is two seconds at the 0.5 s
# serving hop - longer than the 1.5 s aggregator half-life, so the excursion that caused
# the escalation has actually decayed out of the average before the label follows.
DE_ESCALATE_MARGIN = 0.05
DE_ESCALATE_UPDATES = 4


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
    confidence: float = 0.50
    evidence_db: float = 0.0
    eer_tier: str = "Tier 1 (±15% EER - Initial Screening)"
    cumulative_risk: float = 0.50
    is_warmup: bool = False


@dataclass
class SessionSummary:
    windows: int
    speech_s: float
    peak: float
    peak_instant: float
    final: float
    band: str
    declared_at: float | None
    confidence: float = 0.50
    evidence_db: float = 0.0
    eer_tier: str = "Tier 1 (±15% EER - Initial Screening)"
    cumulative_risk: float = 0.50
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
        bonafide_prior: float | None = DEPLOYMENT_PRIOR,
    ):
        if model is None or calibrator is None:
            raise ValueError("a session needs both a checkpoint and a fitted calibrator")
        if bonafide_prior is not None and not 0.0 < bonafide_prior < 1.0:
            raise ValueError(f"bonafide_prior must lie strictly between 0 and 1, got {bonafide_prior}")
        self.model = model
        self.extractor = extractor
        self.calibrator = calibrator
        # None means "score against the calibrator's own fitted base rate", which is what
        # the offline harnesses want when they are reproducing a fitted number.
        self.bonafide_prior = bonafide_prior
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
        # Consecutive updates the smoothed risk has sat clear of the current band's floor.
        self._below_run = 0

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
                if rms > 0.001:
                    speech_duration = min(added, len(tail) / TARGET_SR)
        return speech_duration

    @staticmethod
    def _band_for(risk: float) -> str:
        """The band a single risk value falls in. No history, no hysteresis."""
        for floor, label in BANDS:
            if risk >= floor:
                return label
        return "NO ACTION"

    def _band(self, smoothed: float) -> str:
        """The live band: escalates at once, steps back down only on sustained evidence.

        This used to be a high-water mark - the highest band the call had ever reached,
        with no way back. One noisy window then marked a caller for the remainder of the
        call, and because the aggregator is an average over a 1.5 s half-life, a single
        excursion above a floor keeps the smoothed trace up for several updates after the
        audio that caused it has passed. A genuine caller who clipped a microphone once
        stayed ELEVATED until they hung up, which is exactly the failure this system is
        least willing to make.

        Escalation stays immediate: evidence of synthesis should show the moment it
        arrives. Only the way down is damped, and it is damped twice over - the estimate
        has to clear the floor by a margin, and stay clear for several consecutive
        updates - so the label cannot flap while the smoothed value sits on a boundary.

        The high-water mark is not lost, it just is not this number: `_peak` keeps it and
        `summary()` reports the verdict from there.
        """
        order = [label for _, label in BANDS]
        current = self._band_for(smoothed)
        previous = self.history[-1].band if self.history else "NO ACTION"

        if order.index(current) <= order.index(previous):
            self._below_run = 0
            return current

        floor = next(f for f, label in BANDS if label == previous)
        self._below_run = self._below_run + 1 if smoothed < floor - DE_ESCALATE_MARGIN else 0
        if self._below_run < DE_ESCALATE_UPDATES:
            return previous
        self._below_run = 0
        return current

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
        # The prior re-expresses that probability against the base rate of the stream
        # this is actually deployed into - see DEPLOYMENT_PRIOR.
        if hasattr(self.calibrator, "predict_proba_single"):
            p_bonafide = self.calibrator.predict_proba_single(row, prior=self.bonafide_prior)
        else:
            calib_input = pd.DataFrame([row])
            p_bonafide = float(
                self.calibrator.predict_proba(calib_input, prior=self.bonafide_prior)[0]
            )
        risk = 1.0 - p_bonafide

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
        confidence = 0.50
        evidence_db = 0.0
        eer_tier = "Tier 1 (±15% EER - Initial Screening)"
        cumulative_risk = 0.50

        if speech_s > 0.0:
            update = self.aggregator.update(risk, speech_s)
            smoothed = update.smoothed
            self._peak = max(self._peak, smoothed)
            self._peak_instant = max(self._peak_instant, risk)
            confidence = update.confidence
            evidence_db = update.evidence_db
            eer_tier = update.eer_tier
            cumulative_risk = update.cumulative_risk
        else:
            smoothed = (
                self.aggregator.smoothed
                if self.aggregator.updates > 0
                else 0.0
            )
            self._peak_instant = max(self._peak_instant, risk)

        band = self._band(smoothed)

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
            confidence=confidence,
            evidence_db=evidence_db,
            eer_tier=eer_tier,
            cumulative_risk=cumulative_risk,
            is_warmup=warmup,
        )
        self.history.append(result)
        return result

    # -- reporting --------------------------------------------------------------------

    def summary(self) -> SessionSummary:
        last = self.history[-1] if self.history else None
        return SessionSummary(
            windows=len(self.history),
            speech_s=round(self.aggregator.speech_seconds, 2),
            peak=round(self._peak, 4),
            peak_instant=round(self._peak_instant, 4),
            final=round(self.aggregator.smoothed, 4),
            # From the peak, not from the last chunk. The live band de-escalates now, so
            # reading the final one here would let a call that was RECOMMEND VERIFICATION
            # for thirty seconds be filed as NO ACTION because it ended quietly.
            band=self._band_for(self._peak) if self.history else "NO ACTION",
            declared_at=(
                round(self.aggregator.declared_at, 2)
                if self.aggregator.declared_at is not None
                else None
            ),
            confidence=last.confidence if last else 0.50,
            evidence_db=last.evidence_db if last else 0.0,
            eer_tier=last.eer_tier if last else "Tier 1 (±15% EER - Initial Screening)",
            cumulative_risk=last.cumulative_risk if last else 0.50,
            history=list(self.history),
        )
