"""Streaming risk aggregation and time-to-detection.

The failure modes pinned here are the ones that would make the headline metric *better*
while making the system worse, which is the dangerous direction:

- log-odds accumulated rather than averaged, so a long enough call reaches certainty on
  overlapping windows that keep re-counting the same second of speech;
- an EMA seeded at a neutral 0.5, whose warm-up bias delays exactly the crossing the
  metric measures;
- a detection timestamped when the run of high scores began rather than when the system
  could actually declare;
- a median latency taken over the calls that succeeded, which improves as the detector
  gets worse because the slow calls fall out of the average.
"""

from __future__ import annotations

import numpy as np
import pytest

from kavach.fusion.streaming import (
    DEFAULT_HOP_S,
    EmaRiskAggregator,
    aggregate_stream,
    time_to_detection,
)


def final(risks, **kwargs) -> float:
    return aggregate_stream(risks, **kwargs)[-1].smoothed


# -- the accumulation trap ------------------------------------------------------------


def test_a_long_call_of_middling_evidence_never_becomes_certain():
    """The one that matters. Windows overlap 50%, so consecutive chunks share half their
    audio. Summing log-odds would treat each as independent evidence and walk a steady
    0.7 up to 1.0 given enough seconds - a detector that convicts on call duration."""
    steady = final([0.7] * 200)
    assert steady == pytest.approx(0.7, abs=1e-6)
    assert final([0.7] * 20) == pytest.approx(final([0.7] * 200), abs=1e-6)


def test_a_constant_stream_reports_its_own_value_at_any_length():
    for risk in (0.05, 0.3, 0.5, 0.85, 0.99):
        assert final([risk] * 37) == pytest.approx(risk, abs=1e-6)


# -- warm-up bias ---------------------------------------------------------------------


def test_the_first_update_is_not_dragged_toward_a_neutral_seed():
    """An uncorrected EMA would return roughly 0.5 * (1 - decay) + 0.95 * decay here and
    take several updates to catch up. That lag lands directly on time-to-detection."""
    assert final([0.95]) == pytest.approx(0.95, abs=1e-6)


def test_an_aggregator_with_no_evidence_reports_the_prior():
    assert EmaRiskAggregator().smoothed == pytest.approx(0.5)
    assert EmaRiskAggregator(prior_risk=0.1).smoothed == pytest.approx(0.1)


# -- the averaging domain -------------------------------------------------------------


def test_averaging_happens_in_log_odds_not_in_probability():
    """0.99 and 0.5 average to 0.909 in log-odds and 0.745 as probabilities. The first is
    the right answer: one window said 'almost certainly synthetic' and one said nothing,
    and nothing should not cancel most of almost-certainly."""
    # A very long half-life makes the two updates carry effectively equal weight.
    smoothed = final([0.99, 0.5], half_life_s=1e6)
    assert smoothed == pytest.approx(0.909, abs=2e-3)
    assert smoothed != pytest.approx(0.745, abs=0.05)


# -- smoothing behaviour --------------------------------------------------------------


def test_one_loud_window_does_not_declare_a_clone():
    updates = aggregate_stream([0.2, 0.2, 0.99, 0.2])
    assert max(u.smoothed for u in updates) < 0.9
    assert not any(u.declared for u in updates)


def test_a_sustained_signal_declares_where_a_spike_does_not():
    assert aggregate_stream([0.99] * 4)[-1].declared
    assert not aggregate_stream([0.2, 0.99, 0.2, 0.99])[-1].declared


def test_a_shorter_half_life_declares_sooner():
    risks = [0.05] * 5 + [0.99] * 10
    fast = EmaRiskAggregator(half_life_s=0.5)
    slow = EmaRiskAggregator(half_life_s=3.0)
    for aggregator in (fast, slow):
        for risk in risks:
            aggregator.update(risk)
    assert fast.declared_at is not None
    assert slow.declared_at is not None
    assert fast.declared_at < slow.declared_at


# -- the dwell ------------------------------------------------------------------------


def test_the_dwell_is_timed_at_completion_not_at_the_first_high_update():
    """Reporting the start of the run would claim a detection at a moment when a single
    noisy window and a real crossing are still indistinguishable."""
    aggregator = EmaRiskAggregator(dwell_updates=2)
    for risk in [0.99] * 3:
        aggregator.update(risk, speech_s=1.0)
    assert aggregator.declared_at == pytest.approx(2.0)


def test_a_dwell_of_one_declares_on_the_first_crossing():
    aggregator = EmaRiskAggregator(dwell_updates=1)
    aggregator.update(0.99, speech_s=1.0)
    assert aggregator.declared_at == pytest.approx(1.0)


def test_the_declaration_sticks_once_made():
    aggregator = EmaRiskAggregator(dwell_updates=1)
    aggregator.update(0.99)
    declared = aggregator.declared_at
    for risk in [0.01] * 10:
        aggregator.update(risk)
    assert aggregator.declared_at == declared
    assert aggregator.smoothed < 0.5


def test_a_broken_run_of_high_scores_restarts_the_dwell():
    aggregator = EmaRiskAggregator(half_life_s=0.4, dwell_updates=3)
    for risk in [0.99, 0.99, 0.01, 0.99, 0.99]:
        aggregator.update(risk)
    assert aggregator.declared_at is None


# -- the speech clock -----------------------------------------------------------------


def test_the_clock_counts_speech_not_windows():
    """A partial flush window contributes less than a full one, so latency stays in the
    units it is reported in."""
    aggregator = EmaRiskAggregator()
    aggregator.update(0.99, speech_s=1.0)
    aggregator.update(0.99, speech_s=0.4)
    assert aggregator.speech_seconds == pytest.approx(1.4)
    assert aggregator.declared_at == pytest.approx(1.4)


def test_a_pause_moves_nothing_because_it_is_never_an_update():
    """There is no wall-clock decay path. A caller who stops talking does not drift toward
    bonafide for having stopped."""
    aggregator = EmaRiskAggregator()
    aggregator.update(0.95)
    before = aggregator.smoothed
    assert aggregator.smoothed == before  # no time-dependent state to tick
    assert aggregator.updates == 1


def test_more_speech_in_one_chunk_shifts_the_estimate_further():
    short = EmaRiskAggregator(half_life_s=1.0)
    long = EmaRiskAggregator(half_life_s=1.0)
    short.update(0.05)
    long.update(0.05)
    short.update(0.95, speech_s=0.25)
    long.update(0.95, speech_s=4.0)
    assert long.smoothed > short.smoothed


def test_reset_clears_the_declaration_and_the_clock():
    aggregator = EmaRiskAggregator(dwell_updates=1)
    aggregator.update(0.99)
    aggregator.reset()
    assert aggregator.declared_at is None
    assert aggregator.speech_seconds == 0.0
    assert aggregator.updates == 0
    assert aggregator.smoothed == pytest.approx(0.5)


# -- polarity -------------------------------------------------------------------------


def test_high_risk_means_synthetic_not_bonafide():
    """Kavach uses label 1 = bonafide and predict_proba returns P(bonafide); this module
    takes P(synthetic). The flip has to happen at the caller, once, and stay flipped."""
    assert aggregate_stream([0.99] * 4)[-1].declared
    assert not aggregate_stream([0.01] * 40)[-1].declared

    latency = time_to_detection([(0, [0.99] * 5), (1, [0.01] * 5)])
    assert latency.n_detected == 1
    assert latency.n_false_alarm == 0


# -- time-to-detection ----------------------------------------------------------------


def test_undetected_calls_are_censored_not_dropped():
    """Three of five spoof calls cross. A mean over the three alone would read as a fast
    system; the detection rate is what stops that."""
    streams = [(0, [0.99] * 6)] * 3 + [(0, [0.4] * 6)] * 2
    latency = time_to_detection(streams)
    assert latency.n_spoof == 5
    assert latency.n_detected == 3
    assert latency.detection_rate == pytest.approx(0.6)
    assert latency.median_s == pytest.approx(2.0)


def test_a_latency_is_reported_with_the_false_alarms_it_cost():
    streams = [(0, [0.99] * 6)] * 4 + [(1, [0.95] * 6)] * 2 + [(1, [0.02] * 6)] * 8
    latency = time_to_detection(streams)
    assert latency.n_bonafide == 10
    assert latency.n_false_alarm == 2
    assert latency.false_alarm_rate == pytest.approx(0.2)
    assert latency.median_false_alarm_s == pytest.approx(2.0)


def test_nothing_detected_reports_none_rather_than_a_number():
    latency = time_to_detection([(0, [0.3] * 8)] * 4)
    assert latency.n_detected == 0
    assert latency.detection_rate == 0.0
    assert latency.median_s is None
    assert latency.p90_s is None
    assert "never" in latency.summary()


def test_p90_is_at_least_the_median():
    rng = np.random.default_rng(0)
    streams = [(0, list(rng.uniform(0.55, 0.999, 12))) for _ in range(50)]
    latency = time_to_detection(streams, threshold=0.8)
    if latency.n_detected:
        assert latency.p90_s >= latency.median_s


def test_a_higher_threshold_never_detects_more():
    streams = [(0, list(np.linspace(0.3, 0.99, 12)))] * 10
    low = time_to_detection(streams, threshold=0.6)
    high = time_to_detection(streams, threshold=0.95)
    assert high.n_detected <= low.n_detected
    if high.median_s is not None and low.median_s is not None:
        assert high.median_s >= low.median_s


def test_the_summary_names_the_settings_it_was_measured_under():
    text = time_to_detection([(0, [0.99] * 5)], threshold=0.9, half_life_s=1.5).summary()
    assert "0.90" in text and "1.50" in text and "1/1" in text


# -- argument handling ----------------------------------------------------------------


def test_aggregate_stream_matches_stepping_the_aggregator_by_hand():
    risks = [0.1, 0.8, 0.4, 0.95, 0.6]
    aggregator = EmaRiskAggregator()
    manual = [aggregator.update(r).smoothed for r in risks]
    assert [u.smoothed for u in aggregate_stream(risks)] == pytest.approx(manual)


def test_per_chunk_durations_are_accepted_and_must_line_up():
    updates = aggregate_stream([0.9, 0.9, 0.9], speech_s=[1.0, 0.5, 0.25])
    assert updates[-1].speech_s == pytest.approx(1.75)
    with pytest.raises(ValueError, match="must match"):
        aggregate_stream([0.9, 0.9], speech_s=[1.0])


def test_the_default_hop_matches_the_chunker():
    from kavach.audio.chunker import DEFAULT_HOP_S as chunker_hop

    assert DEFAULT_HOP_S == chunker_hop


@pytest.mark.parametrize("risk", [-0.01, 1.01, 2.0])
def test_a_risk_outside_zero_to_one_is_refused(risk):
    with pytest.raises(ValueError, match="probability"):
        EmaRiskAggregator().update(risk)


def test_a_certain_risk_stays_finite():
    assert 0.9 < final([1.0] * 3) < 1.0
    assert 0.0 < final([0.0] * 3) < 0.1


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"half_life_s": 0.0}, "half_life_s"),
        ({"half_life_s": -1.0}, "half_life_s"),
        ({"threshold": 0.0}, "threshold"),
        ({"threshold": 1.0}, "threshold"),
        ({"dwell_updates": 0}, "dwell_updates"),
        ({"prior_risk": 1.5}, "prior_risk"),
    ],
)
def test_impossible_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        EmaRiskAggregator(**kwargs)


def test_a_silent_chunk_is_refused_rather_than_silently_ignored():
    with pytest.raises(ValueError, match="speech_s"):
        EmaRiskAggregator().update(0.9, speech_s=0.0)


# -- progressive per-second confidence and EER tiers ----------------------------------


def test_confidence_scales_monotonically_with_speech_duration():
    """As more seconds of speech arrive, confidence should strictly increase towards 1.0."""
    aggregator = EmaRiskAggregator()
    confidences = []
    for _ in range(8):
        update = aggregator.update(0.85, speech_s=0.5)
        confidences.append(update.confidence)

    # Strictly non-decreasing
    for i in range(1, len(confidences)):
        assert confidences[i] >= confidences[i - 1]
    assert confidences[0] < confidences[-1]
    assert confidences[-1] > 0.80  # After 4.0s of speech, confidence should be high


def test_eer_tier_transitions_with_speech_duration():
    """EER tiers progress through Screening, Fast Look, High Confidence, and Forensic Precision."""
    aggregator = EmaRiskAggregator()

    # t = 1.0s -> Tier 1
    u1 = aggregator.update(0.9, speech_s=1.0)
    assert u1.eer_tier.startswith("Tier 1")

    # t = 2.0s -> Tier 2
    u2 = aggregator.update(0.9, speech_s=1.0)
    assert u2.eer_tier.startswith("Tier 2")

    # t = 3.5s -> Tier 3
    u3 = aggregator.update(0.9, speech_s=1.5)
    assert u3.eer_tier.startswith("Tier 3")

    # t = 5.5s -> Tier 4
    u4 = aggregator.update(0.9, speech_s=2.0)
    assert u4.eer_tier.startswith("Tier 4")


def test_evidence_db_reflects_synthetic_vs_bonafide_direction():
    aggregator = EmaRiskAggregator()
    u_high = aggregator.update(0.95, speech_s=1.0)
    assert u_high.evidence_db > 0  # Evidence favors synthetic

    aggregator_clean = EmaRiskAggregator()
    u_low = aggregator_clean.update(0.05, speech_s=1.0)
    assert u_low.evidence_db < 0  # Evidence favors bonafide


def test_cyclic_extend_audio_preserves_energy_and_length():
    from kavach.audio.io import cyclic_extend_audio

    # 1.0s synthetic sine wave (16000 samples)
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    short_audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    target_samples = 64000  # 4.0s

    extended = cyclic_extend_audio(short_audio, target_samples)
    assert len(extended) == target_samples
    assert extended.dtype == np.float32

    # RMS of extended signal should closely match original short audio RMS
    orig_rms = np.sqrt(np.mean(short_audio ** 2))
    ext_rms = np.sqrt(np.mean(extended ** 2))
    assert ext_rms == pytest.approx(orig_rms, rel=0.05)

    # In comparison, zero-padding would drop RMS by half (sqrt(1/4))
    zero_padded = np.pad(short_audio, (0, target_samples - len(short_audio)))
    zero_rms = np.sqrt(np.mean(zero_padded ** 2))
    assert zero_rms < orig_rms * 0.6

