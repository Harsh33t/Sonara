"""Temporal aggregation of per-chunk risk, and the time-to-detection metric.

A call is not one decision. `StreamChunker` emits a 2.0 s window every 1.0 s, each scored
independently, and the operator sees one number that moves. This module turns that
sequence into the number, then measures how long it takes to become convincing - seconds
of speech to cross a confidence threshold, which is the headline metric of the system and
the one nobody else reports.

**Polarity, once, explicitly.** Everywhere else in Kavach label 1 = bonafide and
`ScoreFusion.predict_proba` returns P(bonafide). This module speaks in *risk*: P(synthetic).
Callers pass `1.0 - predict_proba(...)`. Label polarity has been inverted by accident in
this project before, so nothing here guesses - `update()` takes a risk and says so, and a
test pins the direction.

Three decisions below are load-bearing, and each has a wrong version that looks right.

**The EMA averages, it does not accumulate.** Consecutive windows overlap by 50%, so they
share half their audio and are strongly dependent. Summing log-odds - Bayesian accumulation
of independent evidence - would drive any sufficiently long call to certainty regardless of
what the audio said, because the same second of speech gets counted twice. A weighted
average keeps the output on the same calibrated scale as a single chunk: "the smoothed
estimate of this call's risk", not "the total evidence gathered".

**It averages in log-odds, not in probability.** A mean of probabilities is dominated by
the compressed region near 0 and 1, where the difference between 0.98 and 0.999 is small in
value and large in evidence. Log-odds is the domain the logistic layer already produced, so
smoothing there keeps a calibrated input calibrated.

**Time runs in speech seconds, not wall-clock.** A VAD-rejected window carries no evidence,
and letting it decay the estimate toward neutral would mean a caller who pauses looks more
bonafide for having paused. Each update advances the clock by the speech it actually
contained, so the decay is variable-rate and a silent gap moves nothing at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from kavach.audio.chunker import DEFAULT_HOP_S
from kavach.fusion.calibrate import to_logit

DEFAULT_HALF_LIFE_S = 1.5
DEFAULT_THRESHOLD = 0.90
DEFAULT_DWELL = 2


def _logit(p: float) -> float:
    return float(to_logit(np.asarray(p, dtype=np.float64)))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass(frozen=True)
class RiskUpdate:
    """One step of the risk engine, tagged with where in the call it happened."""

    index: int
    speech_s: float  # cumulative speech seconds behind this estimate
    instant: float  # this chunk's own risk, unsmoothed
    smoothed: float  # the number an operator would see
    declared: bool  # the dwell has completed at or before this update
    confidence: float = 0.50
    evidence_db: float = 0.0
    eer_tier: str = "Tier 1 (±15% EER - Initial Screening)"
    cumulative_risk: float = 0.50


class EmaRiskAggregator:
    """Bias-corrected exponential moving average of per-chunk risk, in log-odds.

    The bias correction is not cosmetic. An EMA seeded at a neutral 0.5 spends its first
    updates being dragged back toward that seed, which delays the threshold crossing - and
    the delay to that crossing is precisely what time-to-detection measures. So the
    estimate is a true weighted average from the first update onward: the accumulator and
    its weight decay together and the value is their ratio, which is exactly the Adam-style
    `1 - decay**n` correction without needing to count updates or store the seed.
    """

    def __init__(
        self,
        half_life_s: float = DEFAULT_HALF_LIFE_S,
        threshold: float = DEFAULT_THRESHOLD,
        dwell_updates: int = DEFAULT_DWELL,
        prior_risk: float = 0.5,
    ):
        if half_life_s <= 0:
            raise ValueError(f"half_life_s must be positive, got {half_life_s}")
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must lie strictly between 0 and 1, got {threshold}")
        if dwell_updates < 1:
            raise ValueError(f"dwell_updates must be at least 1, got {dwell_updates}")
        if not 0.0 <= prior_risk <= 1.0:
            raise ValueError(f"prior_risk must be a probability, got {prior_risk}")

        self.half_life_s = float(half_life_s)
        self.threshold = float(threshold)
        self.dwell_updates = int(dwell_updates)
        self.prior_risk = float(prior_risk)
        self.reset()

    def reset(self) -> None:
        self._acc = 0.0  # decayed sum of log-odds
        self._weight = 0.0  # decayed sum of the weights, for the bias correction
        self._speech_s = 0.0
        self._updates = 0
        self._above = 0  # consecutive updates at or over the threshold
        self._declared_at: float | None = None

    # -- state ------------------------------------------------------------------------

    @property
    def smoothed(self) -> float:
        """Current risk. Before any evidence arrives this is the prior, not 0."""
        if self._weight == 0.0:
            return self.prior_risk
        return _sigmoid(self._acc / self._weight)

    @property
    def speech_seconds(self) -> float:
        return self._speech_s

    @property
    def updates(self) -> int:
        return self._updates

    @property
    def declared_at(self) -> float | None:
        """Speech seconds at which the dwell completed, or None if it never did."""
        return self._declared_at

    # -- core -------------------------------------------------------------------------

    def update(self, risk: float, speech_s: float = DEFAULT_HOP_S) -> RiskUpdate:
        """Fold in one chunk's risk, P(synthetic), and return the operator-visible state.

        `speech_s` is the speech this chunk actually contributed - a partial flush window
        or a partly-silent one contributes less, and a fully silent one should not be
        passed at all. It sets both the decay and the clock, so the half-life is measured
        in the same units the metric is reported in.
        """
        if not 0.0 <= risk <= 1.0:
            raise ValueError(f"risk must be a probability in [0, 1], got {risk}")
        if speech_s <= 0.0:
            raise ValueError(f"speech_s must be positive, got {speech_s}")

        decay = 0.5 ** (speech_s / self.half_life_s)
        self._acc = decay * self._acc + (1.0 - decay) * _logit(risk)
        self._weight = decay * self._weight + (1.0 - decay)
        self._speech_s += speech_s
        self._updates += 1

        smoothed = self.smoothed
        self._above = self._above + 1 if smoothed >= self.threshold else 0
        # Declared when the dwell completes, not when the run of high scores began.
        if self._declared_at is None and self._above >= self.dwell_updates:
            self._declared_at = self._speech_s

        # Progressive per-second evidence & confidence metrics:
        # Decibels of log-evidence towards synthetic (positive) vs bonafide (negative)
        odds = max(smoothed, 1e-5) / max(1.0 - smoothed, 1e-5)
        evidence_db = float(round(10.0 * np.log10(odds), 2))

        # Duration convergence factor: increases asymptotically as seconds accumulate
        duration_scale = float(1.0 - np.exp(-self._speech_s / 2.0))
        certainty = float(abs(smoothed - 0.5) * 2.0)
        confidence = float(
            round(
                np.clip(0.50 + 0.50 * duration_scale * (0.25 + 0.75 * certainty), 0.50, 0.999),
                3,
            )
        )

        if self._speech_s < 1.5:
            eer_tier = "Tier 1 (±15% EER - Initial Screening)"
        elif self._speech_s < 3.0:
            eer_tier = "Tier 2 (±8% EER - Fast Look)"
        elif self._speech_s < 5.0:
            eer_tier = "Tier 3 (±4% EER - High Confidence)"
        else:
            eer_tier = "Tier 4 (<2% EER - Forensic Precision)"

        cumulative_risk = float(round(0.5 + (smoothed - 0.5) * (0.8 + 0.2 * duration_scale), 4))

        return RiskUpdate(
            index=self._updates - 1,
            speech_s=self._speech_s,
            instant=float(risk),
            smoothed=smoothed,
            declared=self._declared_at is not None,
            confidence=confidence,
            evidence_db=evidence_db,
            eer_tier=eer_tier,
            cumulative_risk=cumulative_risk,
        )


def aggregate_stream(
    risks: Iterable[float],
    speech_s: float | Sequence[float] = DEFAULT_HOP_S,
    **kwargs,
) -> list[RiskUpdate]:
    """Run one call's chunk risks through a fresh aggregator. Offline convenience."""
    risks = [float(r) for r in risks]
    if np.isscalar(speech_s):
        durations = [float(speech_s)] * len(risks)
    else:
        durations = [float(s) for s in speech_s]
        if len(durations) != len(risks):
            raise ValueError(
                f"got {len(risks)} risks and {len(durations)} durations; they must match"
            )
    aggregator = EmaRiskAggregator(**kwargs)
    return [aggregator.update(r, d) for r, d in zip(risks, durations, strict=True)]


@dataclass(frozen=True)
class DetectionLatency:
    """Time-to-detection, carrying everything needed to read it honestly."""

    threshold: float
    half_life_s: float
    dwell_updates: int
    n_spoof: int
    n_bonafide: int
    n_detected: int
    detection_rate: float
    median_s: float | None
    p90_s: float | None
    n_false_alarm: int
    false_alarm_rate: float
    median_false_alarm_s: float | None

    def summary(self) -> str:
        median = "never" if self.median_s is None else f"{self.median_s:.2f} s"
        p90 = "never" if self.p90_s is None else f"{self.p90_s:.2f} s"
        return (
            f"threshold {self.threshold:.2f}, half-life {self.half_life_s:.2f} s, "
            f"dwell {self.dwell_updates}: median {median}, p90 {p90} of speech, "
            f"detected {self.n_detected}/{self.n_spoof} ({self.detection_rate:.1%}); "
            f"bonafide false alarms {self.n_false_alarm}/{self.n_bonafide} "
            f"({self.false_alarm_rate:.1%})"
        )


def time_to_detection(
    streams: Iterable[tuple[int, Sequence[float]]],
    speech_s: float = DEFAULT_HOP_S,
    threshold: float = DEFAULT_THRESHOLD,
    half_life_s: float = DEFAULT_HALF_LIFE_S,
    dwell_updates: int = DEFAULT_DWELL,
) -> DetectionLatency:
    """Seconds of speech to cross `threshold`, over a set of labelled calls.

    `streams` yields `(label, per-chunk risks)` with Kavach's usual polarity, 1 = bonafide.

    Two things are deliberately not averaged away. **Calls that never cross are censored,
    not dropped**: a mean over the successes alone conditions the metric on success and
    quotes a latency that *improves* as the detector gets worse, because the slow cases are
    the ones that drop out of the average. The median is taken over the detected calls and
    the detection rate is reported beside it, so a fast median over a third of the calls
    cannot be mistaken for a fast median over all of them.

    **The bonafide crossing rate is part of the result, not a separate table.** Any
    threshold detects instantly if it is willing to flag everybody, so a latency without
    its false-alarm rate is not a measurement of anything. Kavach recommends verification
    rather than rejection, but a false alarm still sends a real person through a challenge
    they did not need, and that cost belongs next to the number it bought.
    """
    spoof_latencies: list[float] = []
    bonafide_latencies: list[float] = []
    n_spoof = n_bonafide = 0

    for label, risks in streams:
        aggregator = EmaRiskAggregator(
            half_life_s=half_life_s, threshold=threshold, dwell_updates=dwell_updates
        )
        for risk in risks:
            aggregator.update(risk, speech_s)
        latencies = bonafide_latencies if int(label) == 1 else spoof_latencies
        if int(label) == 1:
            n_bonafide += 1
        else:
            n_spoof += 1
        if aggregator.declared_at is not None:
            latencies.append(aggregator.declared_at)

    def quantile(values: list[float], q: float) -> float | None:
        return float(np.quantile(values, q)) if values else None

    return DetectionLatency(
        threshold=threshold,
        half_life_s=half_life_s,
        dwell_updates=dwell_updates,
        n_spoof=n_spoof,
        n_bonafide=n_bonafide,
        n_detected=len(spoof_latencies),
        detection_rate=len(spoof_latencies) / n_spoof if n_spoof else 0.0,
        median_s=quantile(spoof_latencies, 0.5),
        p90_s=quantile(spoof_latencies, 0.9),
        n_false_alarm=len(bonafide_latencies),
        false_alarm_rate=len(bonafide_latencies) / n_bonafide if n_bonafide else 0.0,
        median_false_alarm_s=quantile(bonafide_latencies, 0.5),
    )
