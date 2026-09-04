"""Secondary signals: the missing-score contract, and the features themselves.

The contract carries most of the weight here. Phase 4 fuses several weak scorers, and a
sub-scorer that invents a neutral value when it cannot answer would feed the fusion layer
a confident lie that is indistinguishable from a real measurement. CLAUDE.md requires
null-not-fabricated for ECAPA specifically; base.py enforces it for every signal.
"""

from __future__ import annotations

import numpy as np
import pytest

from kavach.signals.base import (
    INSUFFICIENT_AUDIO,
    MODEL_NOT_TRAINED,
    NO_ENROLLMENT,
    OK,
    SignalScore,
)
from kavach.signals.prosody import (
    PROSODY_FEATURES,
    extract_energy_features,
    extract_f0_features,
    extract_pause_features,
    extract_prosody,
)
from kavach.signals.silence import (
    MIN_SILENCE_SAMPLES,
    SILENCE_FEATURES,
    extract_silence_features,
)

SR = 16000


def synthetic_voice(
    f0=140.0, seconds=2.0, jitter=0.0, vibrato_hz=0.0, vibrato_depth=0.0, sr=SR, seed=0
):
    """A harmonic-rich tone with a controllable fundamental.

    Two independent perturbations, because the two live at different timescales and the
    frame-based measures can only see one of them:

    - `jitter` perturbs the period sample by sample (cycle-scale)
    - `vibrato_hz` / `vibrato_depth` modulate F0 slowly (frame-scale)
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    contour = np.full(n, f0, dtype=np.float64)
    if vibrato_hz and vibrato_depth:
        contour *= 1.0 + vibrato_depth * np.sin(2 * np.pi * vibrato_hz * t)
    if jitter:
        contour *= 1.0 + jitter * rng.standard_normal(n)
    phase = np.cumsum(contour / sr)
    signal = sum(np.sin(2 * np.pi * k * phase) / k for k in (1, 2, 3, 4, 5))
    return (signal / np.max(np.abs(signal))).astype(np.float32) * 0.5


# -- the missing-score contract -------------------------------------------------------


def test_ok_requires_a_score():
    with pytest.raises(ValueError, match="requires a score"):
        SignalScore(name="prosody", score=None, status=OK)


@pytest.mark.parametrize("status", [MODEL_NOT_TRAINED, NO_ENROLLMENT, INSUFFICIENT_AUDIO])
def test_a_non_ok_status_may_not_carry_a_score(status):
    """A placeholder score is indistinguishable from a real one once it reaches fusion."""
    with pytest.raises(ValueError, match="must carry score None"):
        SignalScore(name="speaker", score=0.5, status=status)


def test_no_enrollment_yields_null_not_a_number():
    """CLAUDE.md, verbatim: ECAPA must return null, never a fabricated score."""
    result = SignalScore.unavailable("speaker", NO_ENROLLMENT, "no enrolled speaker")
    assert result.score is None
    assert result.is_available is False
    assert result.as_dict()["score"] is None


def test_score_outside_probability_range_is_refused():
    with pytest.raises(ValueError, match="outside"):
        SignalScore(name="prosody", score=1.4, status=OK)


def test_unknown_status_is_refused():
    with pytest.raises(ValueError, match="unknown status"):
        SignalScore(name="prosody", score=None, status="probably_fine")


def test_unavailable_cannot_claim_ok():
    with pytest.raises(ValueError, match="cannot carry status 'ok'"):
        SignalScore.unavailable("prosody", OK)


def test_available_score_round_trips():
    result = SignalScore(name="prosody", score=0.73, status=OK, features={"f0_mean": 120.0})
    assert result.is_available
    assert result.as_dict()["score"] == pytest.approx(0.73)


# -- prosody --------------------------------------------------------------------------


def test_prosody_returns_every_feature_in_a_fixed_order():
    """Stable columns matter: a feature matrix is built by stacking these dicts."""
    features = extract_prosody(synthetic_voice(), SR)
    assert list(features) == list(PROSODY_FEATURES)
    assert all(isinstance(v, float) for v in features.values())


def test_prosody_survives_silence_and_very_short_input():
    for audio in (np.zeros(SR, dtype=np.float32), np.zeros(64, dtype=np.float32)):
        features = extract_prosody(audio, SR)
        assert list(features) == list(PROSODY_FEATURES)
        assert all(np.isfinite(list(features.values())))


def test_f0_tracks_a_known_fundamental():
    features, voiced = extract_f0_features(synthetic_voice(f0=140.0, seconds=1.5), SR)
    assert voiced.any()
    assert features["f0_mean"] == pytest.approx(140.0, rel=0.1)


@pytest.mark.parametrize("method", ["yin", "pyin"])
def test_frame_scale_pitch_variation_raises_jitter(method):
    """The measure has to move in the right direction, or it is decoration."""
    steady, _ = extract_f0_features(synthetic_voice(seed=1), SR, method)
    wavering, _ = extract_f0_features(
        synthetic_voice(vibrato_hz=6.0, vibrato_depth=0.03, seed=1), SR, method
    )
    # yin has an estimator noise floor of about 0.001 on a perfectly steady tone; pyin's
    # Viterbi-smoothed contour reads exactly zero. Both must rank the two apart.
    assert steady["jitter_local_frame"] < 0.002
    assert wavering["jitter_local_frame"] > 2 * steady["jitter_local_frame"]
    assert wavering["f0_cv"] > steady["f0_cv"]


def test_both_f0_backends_agree_on_the_fundamental():
    """yin is the corpus-scale default; it must measure the same thing pyin does."""
    audio = synthetic_voice(f0=140.0, seconds=1.5)
    fast, _ = extract_f0_features(audio, SR, "yin")
    accurate, _ = extract_f0_features(audio, SR, "pyin")
    assert fast["f0_mean"] == pytest.approx(accurate["f0_mean"], rel=0.02)


def test_unknown_f0_backend_is_refused():
    with pytest.raises(ValueError, match="unknown f0 method"):
        extract_f0_features(synthetic_voice(seconds=0.5), SR, "crepe")


def test_cycle_scale_jitter_is_invisible_to_a_frame_based_measure():
    """Pins the limitation the module docstring claims, so nobody reports these as Praat.

    Perturbation applied per cycle averages out inside a 1024-sample analysis frame, so
    `jitter_local_frame` cannot see it. Measuring true jitter would need pitch-synchronous
    period marking, which this module deliberately does not do.
    """
    steady, _ = extract_f0_features(synthetic_voice(jitter=0.0, seed=1), SR, "pyin")
    shaky, _ = extract_f0_features(synthetic_voice(jitter=0.02, seed=1), SR, "pyin")
    assert shaky["f0_mean"] == pytest.approx(steady["f0_mean"], rel=0.02)
    assert shaky["jitter_local_frame"] == pytest.approx(steady["jitter_local_frame"], abs=1e-3)


def test_energy_features_ignore_unvoiced_frames_when_told_which():
    audio = synthetic_voice(seconds=1.0)
    voiced = np.ones(1 + len(audio) // 160, dtype=bool)
    voiced[len(voiced) // 2 :] = False
    restricted = extract_energy_features(audio, voiced, SR)
    everything = extract_energy_features(audio, None, SR)
    assert restricted["rms_mean"] > 0
    assert restricted != everything


def test_pause_features_are_zero_without_a_vad_result():
    features = extract_pause_features(None)
    assert set(features.values()) == {0.0}


# -- silence forensics ----------------------------------------------------------------


def test_silence_features_have_a_fixed_key_set():
    from kavach.signals.silence import SILENCE_DIAGNOSTICS

    noise = (np.random.default_rng(0).standard_normal(SR) * 1e-3).astype(np.float32)
    features = extract_silence_features(noise, SR)
    assert list(features) == list(SILENCE_FEATURES) + list(SILENCE_DIAGNOSTICS)


def test_too_little_non_speech_reports_zero_frames_rather_than_guessing():
    """Statistics from three frames are noise; the caller must be able to see that."""
    features = extract_silence_features(np.zeros(MIN_SILENCE_SAMPLES - 1, np.float32), SR)
    assert features["silence_frames"] == 0.0


def test_digital_zero_is_detected():
    """Exact zero is a generator or codec artefact; a real mic chain always dithers."""
    silent = extract_silence_features(np.zeros(SR, dtype=np.float32), SR)
    rng = np.random.default_rng(0)
    noisy = extract_silence_features((rng.standard_normal(SR) * 1e-3).astype(np.float32), SR)
    assert silent["silence_digital_zero_ratio"] == pytest.approx(1.0)
    assert noisy["silence_digital_zero_ratio"] == pytest.approx(0.0)


def test_white_noise_is_flatter_than_a_tone():
    rng = np.random.default_rng(0)
    white = extract_silence_features((rng.standard_normal(SR) * 1e-3).astype(np.float32), SR)
    tone = np.sin(2 * np.pi * 50 * np.arange(SR) / SR).astype(np.float32) * 1e-3
    hum = extract_silence_features(tone, SR)
    assert white["silence_flatness_mean"] > hum["silence_flatness_mean"]


def test_a_steady_floor_reads_as_more_stationary_than_a_lurching_one():
    rng = np.random.default_rng(0)
    steady = (rng.standard_normal(SR) * 1e-3).astype(np.float32)
    envelope = np.repeat(rng.random(20) * 1e-2, SR // 20)[:SR]
    lurching = (rng.standard_normal(SR) * envelope).astype(np.float32)
    assert (
        extract_silence_features(steady, SR)["silence_level_db_std"]
        < extract_silence_features(lurching, SR)["silence_level_db_std"]
    )


def test_low_frequency_hum_lands_in_the_lf_band():
    hum = np.sin(2 * np.pi * 50 * np.arange(SR) / SR).astype(np.float32) * 1e-3
    features = extract_silence_features(hum, SR)
    assert features["silence_lf_ratio"] > 0.9
    assert features["silence_centroid_hz"] < 300


def test_silence_features_never_contain_a_duration_or_proportion():
    """The ASVspoof silence artefact lives in *how much* silence there is, at AUC 0.88.

    Keeping any such feature here would let a scorer relearn the corpus rather than the
    voice, so the only count exposed is silence_frames, which reports availability.
    """
    banned = (
        "ratio_of_file",
        "duration",
        "speech_ratio",
        "pause",
        "frames",
        "count",
        "seconds",
        "length",
    )
    assert not [f for f in SILENCE_FEATURES if any(b in f for b in banned)]


def test_the_frame_count_is_a_diagnostic_and_not_a_feature():
    """It is duration under another name and it separated ASVspoof at AUC 0.662.

    Stronger than any genuine noise-floor measure, for the same reason every other
    silence-shaped quantity is: bonafide files in that corpus simply contain more of it.
    The earlier version of the test above banned "duration" and "pause" by name, and a
    frame count walked straight past.
    """
    from kavach.signals.silence import SILENCE_DIAGNOSTICS

    assert "silence_frames" in SILENCE_DIAGNOSTICS
    assert "silence_frames" not in SILENCE_FEATURES
    assert not set(SILENCE_FEATURES) & set(SILENCE_DIAGNOSTICS)


# -- the trained scorer ---------------------------------------------------------------


def _separable_table(n=400, seed=0):
    import pandas as pd

    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "signal": np.r_[rng.normal(1.0, 1.0, n), rng.normal(-1.0, 1.0, n)],
            "noise": rng.normal(0.0, 1.0, 2 * n),
            "label": np.r_[np.ones(n, int), np.zeros(n, int)],
        }
    )


def test_an_untrained_scorer_refuses_rather_than_guessing():
    """CLAUDE.md: an untrained model returns model_not_trained, never a placeholder."""
    from kavach.signals.scorer import SignalScorer

    result = SignalScorer.untrained("prosody").score_features({"signal": 1.0})
    assert result.score is None
    assert result.status == MODEL_NOT_TRAINED


def test_an_untrained_scorer_raises_on_the_batch_path():
    from kavach.signals.scorer import SignalScorer

    with pytest.raises(RuntimeError, match="not trained"):
        SignalScorer.untrained("prosody").predict_proba(_separable_table())


def test_a_trained_scorer_ranks_the_classes_apart():
    from kavach.signals.scorer import SignalScorer

    table = _separable_table()
    scorer = SignalScorer("prosody").fit(table, ["signal", "noise"])
    probabilities = scorer.predict_proba(table)
    bonafide = table["label"] == 1
    assert probabilities[bonafide].mean() > probabilities[~bonafide].mean() + 0.2


def test_scoring_with_missing_features_is_reported_not_imputed():
    """Silently substituting zero would feed fusion a measurement that never happened."""
    from kavach.signals.scorer import SignalScorer

    scorer = SignalScorer("prosody").fit(_separable_table(), ["signal", "noise"])
    result = scorer.score_features({"signal": 1.0})
    assert result.score is None
    assert result.status == "extraction_failed"
    assert "noise" in result.detail


def test_a_feature_table_missing_columns_is_refused():
    from kavach.signals.scorer import SignalScorer

    table = _separable_table()
    scorer = SignalScorer("prosody").fit(table, ["signal", "noise"])
    with pytest.raises(ValueError, match="missing"):
        scorer.predict_proba(table.drop(columns=["noise"]))


def test_save_and_load_preserve_predictions_exactly(tmp_path):
    from kavach.signals.scorer import SignalScorer

    table = _separable_table()
    scorer = SignalScorer("prosody").fit(table, ["signal", "noise"])
    path = scorer.save(tmp_path / "prosody.joblib")
    reloaded = SignalScorer.load(path)
    assert reloaded.features == scorer.features
    assert np.allclose(reloaded.predict_proba(table), scorer.predict_proba(table))


def test_the_scorer_survives_a_class_imbalance_without_collapsing():
    """ASVspoof train is ~9:1 spoof; unweighted, always-spoof scores 90% and means nothing."""
    import pandas as pd

    from kavach.signals.scorer import SignalScorer

    rng = np.random.default_rng(1)
    table = pd.DataFrame(
        {
            "signal": np.r_[rng.normal(1.2, 1.0, 100), rng.normal(-1.2, 1.0, 900)],
            "label": np.r_[np.ones(100, int), np.zeros(900, int)],
        }
    )
    scorer = SignalScorer("prosody").fit(table, ["signal"])
    probabilities = scorer.predict_proba(table)
    assert probabilities[table["label"] == 1].mean() > probabilities[table["label"] == 0].mean()
    assert probabilities.std() > 0.05, "a collapsed scorer outputs one constant value"


def test_availability_is_not_a_silence_feature():
    """On ASVspoof, whether an utterance *has* silence separates the classes at AUC 0.78.

    Bonafide files there contain non-speech essentially always; spoof files do so 45% of
    the time. That is corpus assembly, not voice production - on In-the-Wild the same
    quantity sits at 0.55, near chance. So availability gates which rows the scorer is
    evaluated on, and must never be a column it can fit.
    """
    assert "silence_available" not in SILENCE_FEATURES
    assert "non_speech_seconds" not in SILENCE_FEATURES
    assert not [f for f in SILENCE_FEATURES if "available" in f]
