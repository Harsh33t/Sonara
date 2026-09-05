"""The streaming session, which is what both the upload endpoint and the microphone use.

Scoring incrementally reintroduces every hazard the offline path already solved, in a
form where nothing raises: a speech clock that double-counts overlapping windows, a
verdict that follows the current value instead of what the call sustained, and a session
that would happily produce numbers with no model behind it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from kavach.audio.io import TARGET_SR
from kavach.serving.engine import StreamingSession


class StubModel(torch.nn.Module):
    """Returns a scripted logit per call, so a trajectory can be driven exactly."""

    def __init__(self, logits):
        super().__init__()
        self.logits = list(logits)
        self.calls = 0
        self._p = torch.nn.Parameter(torch.zeros(1))

    def score(self, features):
        value = self.logits[min(self.calls, len(self.logits) - 1)]
        self.calls += 1
        return torch.tensor([value], dtype=torch.float32)


class StubCalibrator:
    """Maps a logit to P(bonafide) with a plain sigmoid; risk is its complement.

    `prior` is accepted and ignored on purpose. The real `ScoreFusion` shifts its output
    by the log-odds gap between its fitted base rate and the deployment one; this stub
    has no fitted base rate, so there is no gap to apply and the identity is the honest
    answer. That keeps the arithmetic in these tests readable - a logit of -4 is risk
    0.982 here and nowhere else - so what they pin is the engine's chunking, aggregation
    and banding rather than the calibrator's algebra. The prior wiring itself is pinned
    separately in test_the_deployment_prior_reaches_the_calibrator.
    """

    def predict_proba(self, frame: pd.DataFrame, prior: float | None = None) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-frame["artifact"].to_numpy()))


def extractor(waveform):
    return waveform


def session(logits, **kwargs):
    kwargs.setdefault("use_vad", False)
    return StreamingSession(
        StubModel(logits), extractor, StubCalibrator(), sample_rate=TARGET_SR, **kwargs
    )


def speech(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (0.1 * rng.standard_normal(int(seconds * TARGET_SR))).astype(np.float32)


# -- refusing to invent a score --------------------------------------------------------


def test_a_session_without_a_model_refuses_to_exist():
    with pytest.raises(ValueError, match="checkpoint and a fitted calibrator"):
        StreamingSession(None, extractor, StubCalibrator())


def test_a_session_without_a_calibrator_refuses_to_exist():
    with pytest.raises(ValueError, match="checkpoint and a fitted calibrator"):
        StreamingSession(StubModel([0.0]), extractor, None)


# -- the speech clock ------------------------------------------------------------------


def test_the_clock_charges_each_window_only_for_what_it_adds():
    """Windows overlap by window minus hop. Charging each its whole content counted every
    second about four times and inflated the latency the demo reports."""
    s = session([0.0] * 20)
    results = s.push(speech(10))
    assert results, "10s of audio should complete several windows"
    assert results[0].speech_s == pytest.approx(4.0)
    assert all(r.speech_s == pytest.approx(1.0) for r in results[1:])
    assert sum(r.speech_s for r in results) <= 10.0 + 1e-6


def test_the_clock_never_exceeds_the_audio_pushed():
    s = session([0.0] * 40)
    s.push(speech(20))
    assert s.summary().speech_s <= 20.0 + 1e-6


# -- incremental equals whole-file ------------------------------------------------------


def test_streaming_in_bursts_matches_one_big_push():
    """A live socket delivers arbitrary burst sizes; the result must not depend on them."""
    audio = speech(12)
    whole = session([1.0, -1.0, 0.5, -0.5, 2.0] * 8)
    whole.push(audio)

    bursts = session([1.0, -1.0, 0.5, -0.5, 2.0] * 8)
    for start in range(0, audio.size, 1500):
        bursts.push(audio[start : start + 1500])

    a = [(r.index, r.smoothed) for r in whole.history]
    b = [(r.index, r.smoothed) for r in bursts.history]
    assert a == b


# -- the verdict -----------------------------------------------------------------------


def test_a_single_high_window_does_not_earn_a_band():
    """Polarity, since it is easy to invert: a positive logit is P(bonafide) high, so
    +4 is a calm window and -4 is an alarming one."""
    s = session([4.0, 4.0, -4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    s.push(speech(10))
    assert s.summary().band == "NO ACTION"


def test_sustained_high_risk_earns_elevated():
    s = session([-3.0] * 40)  # logit -3 -> P(bonafide) 0.047 -> risk 0.95
    s.push(speech(10))
    assert s.summary().band in {"ELEVATED", "RECOMMEND VERIFICATION"}


def test_a_band_sticks_once_the_evidence_has_happened():
    """A fraudster who says one incriminating sentence then chats benignly must not walk.
    An EMA is recency-weighted, so reading the current value would let exactly that pass.

    The verdict is what must not walk, and the verdict is `summary().band`, which reads
    the peak. The live per-chunk band is a different question - what should the operator
    see *now* - and it is allowed to recover; that is pinned in the test below.
    """
    s = session([-4.0] * 6 + [6.0] * 30)
    s.push(speech(24))
    assert s.summary().band != "NO ACTION", "the earned verdict must survive a benign tail"
    assert s.summary().final < 0.5, "the current value should indeed have fallen"
    assert s.summary().peak > 0.7


def test_the_live_band_recovers_but_only_on_sustained_evidence():
    """The mirror of the test above, and the reason it had to be split in two.

    A high-water mark that could never fall meant one clipped microphone marked a genuine
    caller ELEVATED until they hung up. Escalation stays immediate; the way back down
    costs DE_ESCALATE_UPDATES consecutive updates clear of the floor by DE_ESCALATE_MARGIN.
    """
    s = session([-4.0] * 6 + [6.0] * 30)
    s.push(speech(24))
    bands = [r.band for r in s.history]
    assert "NO ACTION" not in bands[:8], "escalation must be immediate"
    assert bands[-1] == "NO ACTION", "a long benign tail must clear the live band"

    # Too short a calm patch must not clear it: three quiet windows, then alarming again.
    brief = session([-4.0] * 6 + [6.0] * 3 + [-4.0] * 10)
    brief.push(speech(16))
    assert all(b != "NO ACTION" for b in brief.history[6:]), "a brief lull must not clear it"


def test_the_deployment_prior_reaches_the_calibrator():
    """The serving path must pass its prior through; for years it silently did not."""
    seen: list[float | None] = []

    class RecordingCalibrator(StubCalibrator):
        def predict_proba(self, frame, prior=None):
            seen.append(prior)
            return super().predict_proba(frame, prior)

    s = StreamingSession(
        StubModel([0.0] * 10),
        extractor,
        RecordingCalibrator(),
        sample_rate=TARGET_SR,
        use_vad=False,
        bonafide_prior=0.9,
    )
    s.push(speech(8))
    assert seen and all(p == 0.9 for p in seen), f"prior did not reach the calibrator: {seen}"


def test_peak_is_monotonic():
    s = session([-4.0] * 5 + [6.0] * 20)
    s.push(speech(18))
    peaks = [r.peak for r in s.history]
    assert peaks == sorted(peaks)


# -- shape of the output ---------------------------------------------------------------


def test_each_chunk_reports_where_it_came_from():
    s = session([0.0] * 20)
    results = s.push(speech(8))
    assert [r.index for r in results] == list(range(len(results)))
    assert all(r.end_s > 0 for r in results)
    assert all(0.0 <= r.smoothed <= 1.0 for r in results)


def test_a_short_burst_completes_no_window():
    s = session([0.0] * 4)
    assert s.push(speech(1.0)) == []
    assert s.summary().windows == 0


def test_flush_scores_the_trailing_remainder():
    s = session([0.0] * 20)
    s.push(speech(6.5))
    before = s.summary().windows
    tail = s.flush()
    assert tail is not None
    assert s.summary().windows == before + 1


# -- warmup chunks must not reach the verdict ------------------------------------------


def test_warmup_chunks_do_not_move_the_verdict():
    """A warmup window is mostly zero padding, and padding reads as bonafide.

    `warmup_emit` exists so the operator's graph moves from the first second rather than
    staying blank for four. But the chunk it emits is real audio padded out to a full
    window, so the model is shown one second of speech and three of digital silence.
    Letting that into the aggregator cost a cloned call 0.859 -> 0.709 and one XTTS clip
    0.806 -> 0.272 when measured at the browser's sample rate, while genuine audio did not
    move at all - the entire effect was missed attacks. Same audio, same scripted logits,
    warmup on and off: the verdict must be identical.
    """
    high = [6.0] * 40  # spoof-side logits, well above the band floors
    with_warmup = session(list(high), window_s=4.0, hop_s=0.5, dwell=2, warmup_emit=True)
    without = session(list(high), window_s=4.0, hop_s=0.5, dwell=2, warmup_emit=False)
    audio = speech(8.0)
    for s in (with_warmup, without):
        s.push(audio)
        s.flush()
    assert with_warmup.summary().peak == pytest.approx(without.summary().peak)
    assert with_warmup.summary().band == without.summary().band


def test_warmup_chunks_are_still_reported():
    """Excluded from the verdict, not from the stream - the graph still has to move."""
    warm = session([6.0] * 40, window_s=4.0, hop_s=0.5, warmup_emit=True)
    cold = session([6.0] * 40, window_s=4.0, hop_s=0.5, warmup_emit=False)
    audio = speech(3.0)  # shorter than one window, so only warmup can emit anything
    warm_results, cold_results = warm.push(audio), cold.push(audio)
    assert len(warm_results) > len(cold_results) == 0


def test_the_final_flush_still_counts():
    """Only warmup is excluded. The flush is padded too, but that padding stands for
    audio that will never arrive, which makes it the last honest look at the call."""
    s = session([6.0] * 10, window_s=4.0, hop_s=0.5, dwell=1, warmup_emit=True)
    s.push(speech(4.5))
    before = s.aggregator.updates
    s.flush()
    assert s.aggregator.updates > before


# -- the served checkpoint must be the one that was actually measured best ---------------


def test_serving_defaults_name_the_best_measured_model():
    """Two people trained models in parallel; the losing one merges without a conflict.

    `app.py` holds DEFAULT_CHECKPOINT and DEFAULT_CALIBRATOR as plain strings, and at least
    one branch sets them to a different pair. Git resolves that silently - same file, no
    overlapping edit, no conflict marker - so `main` can end up serving a different model
    than the one the evaluation chose, with nothing to notice it.

    Measured on In-the-Wild, 31,779 clips, a corpus none of these trained on:

        codec_wideband            15.44%  [15.01-15.82]   <- served
        codec_narrowband_control  24.32%  [23.85-24.79]
        codec_augmented           25.44%  [24.91-25.84]
        codec_all                 27.27%  [26.76-27.70]
        modern_phone              29.79%  [29.29-30.24]

    modern_phone has the *best* in-domain dev EER of all of them, 0.202% against
    codec_wideband's 0.4853%, and the worst cross-dataset EER. Dev EER ranked these models
    close to backwards, so it must not be the thing anyone selects on.

    If a better model is measured, change this test in the same commit that changes the
    default - deliberately, with a number behind it.
    """
    from kavach.serving.app import DEFAULT_CALIBRATOR, DEFAULT_CHECKPOINT

    assert DEFAULT_CHECKPOINT == "models_store/codec_wideband/best.pt", (
        f"serving {DEFAULT_CHECKPOINT}, but codec_wideband measured 15.44% on In-the-Wild "
        "and is the only arm inside CLAUDE.md's 12-25% band"
    )
    assert DEFAULT_CALIBRATOR == "chunk_clean_wideband", (
        f"serving calibrator {DEFAULT_CALIBRATOR}, which was not fitted for this "
        "checkpoint - a mismatched calibrator gives a mis-scaled probability"
    )


def test_the_served_checkpoint_is_in_the_repo():
    """A default naming a file only one machine has starts every clone in an error state."""
    from kavach.serving.app import DEFAULT_CHECKPOINT
    from kavach.utils.paths import project_root

    assert (project_root() / DEFAULT_CHECKPOINT).exists(), (
        f"{DEFAULT_CHECKPOINT} is not present; it must be committed, not left on one laptop"
    )
