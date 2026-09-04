"""Calibrated fusion: missing signals, honest weights, and probabilities that mean something.

Three failure modes are pinned here because each would silently corrupt every number the
system reports, and none of them would raise:

- a missing sub-score treated as a neutral 0.5, which tells the model a measurement
  happened when none did;
- fusion weights fitted on the set they are reported on, which is how the earlier
  9.91% rank-mean figure became an upper bound rather than a result;
- a well-ranking but badly calibrated output, which matters because an operator sees a
  probability about a real caller, not a ranking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kavach.eval.metrics import compute_eer
from kavach.fusion.calibrate import (
    ScoreFusion,
    expected_calibration_error,
    to_logit,
)


def two_signal_frame(n=4000, missing_rate=0.0, weak=0.10, strong=0.25, seed=0):
    """Two sub-scores of different strengths, optionally with one partly absent."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    artifact = np.clip(0.5 + strong * (2 * labels - 1) + rng.normal(0, 0.18, n), 1e-4, 1 - 1e-4)
    speaker = np.clip(0.5 + weak * (2 * labels - 1) + rng.normal(0, 0.25, n), 1e-4, 1 - 1e-4)
    if missing_rate:
        speaker[rng.random(n) < missing_rate] = np.nan
    return pd.DataFrame({"artifact": artifact, "speaker": speaker, "label": labels})


def eer_of(scores, labels):
    return compute_eer(scores[labels == 1], scores[labels == 0])[0]


# -- missing sub-scores ---------------------------------------------------------------


def test_a_missing_sub_score_is_not_treated_as_a_measurement_of_half():
    """The rule ECAPA forces: absent is a state, not a value."""
    fusion = ScoreFusion(["artifact", "speaker"]).fit(two_signal_frame(missing_rate=0.3))
    frame = pd.DataFrame({"artifact": [0.9, 0.9], "speaker": [np.nan, 0.5], "label": [1, 1]})
    absent, present = fusion.design_matrix(frame)

    # The absent row contributes nothing on the value column and is flagged as absent;
    # the observed row carries a real standardised value and is flagged as present.
    assert absent[2] == 0.0
    assert absent[3] == 0.0
    assert present[3] == 1.0


def test_presence_rates_are_recorded():
    frame = two_signal_frame(missing_rate=0.4, seed=1)
    fusion = ScoreFusion(["artifact", "speaker"]).fit(frame)
    assert fusion.metadata.presence_rates["artifact"] == pytest.approx(1.0)
    assert fusion.metadata.presence_rates["speaker"] == pytest.approx(0.6, abs=0.05)


def test_fusion_still_works_when_a_signal_is_entirely_absent():
    """No enrolled speakers at all is the normal case for an unknown caller."""
    frame = two_signal_frame(seed=2)
    frame["speaker"] = np.nan
    fusion = ScoreFusion(["artifact", "speaker"]).fit(frame.iloc[:2000])
    probabilities = fusion.predict_proba(frame.iloc[2000:])
    labels = frame.label.to_numpy()[2000:]
    assert np.isfinite(probabilities).all()
    assert eer_of(probabilities, labels) < 0.35


def test_a_fully_absent_signal_does_not_destroy_the_other_one():
    frame = two_signal_frame(seed=3)
    held = frame.iloc[2000:]
    labels = held.label.to_numpy()

    alone = eer_of(held.artifact.to_numpy(), labels)
    blanked = frame.copy()
    blanked["speaker"] = np.nan
    fused = ScoreFusion(["artifact", "speaker"]).fit(blanked.iloc[:2000]).predict_proba(
        blanked.iloc[2000:]
    )
    assert eer_of(fused, labels) == pytest.approx(alone, abs=0.02)


# -- honest weight fitting ------------------------------------------------------------


def test_weights_come_from_the_fitting_split_only():
    """Fitting and reporting on one split is what made the earlier 9.91% an upper bound."""
    frame = two_signal_frame(seed=4)
    fit, held = frame.iloc[:2000], frame.iloc[2000:]
    fusion = ScoreFusion(["artifact", "speaker"]).fit(fit)
    assert fusion.metadata.n_fit == len(fit)

    refitted = ScoreFusion(["artifact", "speaker"]).fit(held)
    assert fusion.metadata.coefficients != refitted.metadata.coefficients


def test_the_stronger_signal_earns_the_larger_coefficient():
    frame = two_signal_frame(weak=0.02, strong=0.30, seed=5)
    fusion = ScoreFusion(["artifact", "speaker"]).fit(frame)
    assert (
        fusion.metadata.coefficients["artifact"] > fusion.metadata.coefficients["speaker"]
    )


def test_fusion_beats_the_best_single_signal_on_held_out_data():
    """Decorrelated errors should help; if they never do, fusion is not worth shipping."""
    frame = two_signal_frame(n=6000, weak=0.16, strong=0.22, seed=6)
    fit, held = frame.iloc[:3000], frame.iloc[3000:]
    labels = held.label.to_numpy()
    fused = ScoreFusion(["artifact", "speaker"]).fit(fit).predict_proba(held)
    best_single = min(eer_of(held.artifact.to_numpy(), labels),
                      eer_of(held.speaker.to_numpy(), labels))
    assert eer_of(fused, labels) < best_single


def test_an_unfitted_fusion_refuses_to_predict():
    with pytest.raises(RuntimeError, match="not fitted"):
        ScoreFusion(["artifact"]).predict_proba(two_signal_frame())


def test_a_missing_column_is_reported_clearly():
    fusion = ScoreFusion(["artifact", "speaker"]).fit(two_signal_frame())
    with pytest.raises(ValueError, match="speaker"):
        fusion.design_matrix(pd.DataFrame({"artifact": [0.5], "label": [1]}))


# -- calibration ----------------------------------------------------------------------


def test_the_output_is_calibrated_on_held_out_data():
    frame = two_signal_frame(n=8000, seed=7)
    fit, held = frame.iloc[:4000], frame.iloc[4000:]
    probabilities = ScoreFusion(["artifact", "speaker"]).fit(fit).predict_proba(held)
    assert expected_calibration_error(probabilities, held.label.to_numpy()) < 0.05


def test_calibration_error_catches_a_confidently_wrong_predictor():
    labels = np.r_[np.ones(500, int), np.zeros(500, int)]
    honest = np.r_[np.full(500, 0.9), np.full(500, 0.1)]
    overconfident = np.r_[np.full(500, 0.99), np.full(500, 0.99)]
    assert expected_calibration_error(honest, labels) < 0.15
    assert expected_calibration_error(overconfident, labels) > 0.4


def test_logit_is_finite_at_the_boundaries():
    """Sub-scores really do arrive as exactly 0.0 and 1.0; log-odds must not blow up."""
    values = to_logit(np.array([0.0, 0.5, 1.0]))
    assert np.isfinite(values).all()
    assert values[1] == pytest.approx(0.0)
    assert values[0] < 0 < values[2]


def test_save_and_load_preserve_predictions(tmp_path):
    frame = two_signal_frame(missing_rate=0.3, seed=8)
    fusion = ScoreFusion(["artifact", "speaker"]).fit(frame)
    path = fusion.save(tmp_path / "fusion.joblib")
    assert np.allclose(
        ScoreFusion.load(path).predict_proba(frame), fusion.predict_proba(frame)
    )


# -- score scale ----------------------------------------------------------------------
#
# Sub-scores arrive on incompatible scales: the artifact model emits raw logits measured
# between -45.8 and +12.2, prosody a probability, ECAPA a shifted cosine. An earlier
# version assumed probabilities and logit-transformed everything, clipping 99.6% of the
# artifact scores to a boundary and making fused EER *worse* than the artifact model alone
# - 23.75% against 12.12% in-domain, inverted to 84.87% cross-dataset. These pin the fix.


def test_fusing_one_signal_leaves_its_ranking_untouched():
    """A single-signal fusion is Platt scaling: monotone, so EER must not move at all."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 4000)
    logits = -15.0 + 8.0 * (2 * labels - 1) + rng.normal(0, 6.0, 4000)
    frame = pd.DataFrame({"artifact": logits, "label": labels})

    fused = ScoreFusion(["artifact"]).fit(frame).predict_proba(frame)
    assert eer_of(fused, labels) == pytest.approx(eer_of(logits, labels), abs=1e-9)


def test_raw_logit_scores_survive_fusion():
    """The exact regression: scores far outside [0, 1] must not be clipped away."""
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 5000)
    artifact = -15.0 + 7.0 * (2 * labels - 1) + rng.normal(0, 6.0, 5000)
    prosody = np.clip(0.5 + 0.08 * (2 * labels - 1) + rng.normal(0, 0.25, 5000), 1e-4, 1 - 1e-4)
    frame = pd.DataFrame({"artifact": artifact, "prosody": prosody, "label": labels})

    fit, held = frame.iloc[:2500], frame.iloc[2500:]
    held_labels = held.label.to_numpy()
    fused = ScoreFusion(["artifact", "prosody"]).fit(fit).predict_proba(held)
    assert eer_of(fused, held_labels) <= eer_of(held.artifact.to_numpy(), held_labels) + 0.01


def test_standardisation_comes_from_the_fitting_split_only():
    """Rescaling on the evaluation split would leak it into the model."""
    rng = np.random.default_rng(2)
    fit = pd.DataFrame({"artifact": rng.normal(-15, 6, 2000), "label": rng.integers(0, 2, 2000)})
    fusion = ScoreFusion(["artifact"]).fit(fit)
    centre, spread = fusion.standardisation["artifact"]
    assert centre == pytest.approx(fit.artifact.mean(), abs=1e-9)

    shifted = pd.DataFrame({"artifact": fit.artifact + 1000.0, "label": fit.label})
    fusion.predict_proba(shifted)
    assert fusion.standardisation["artifact"] == (centre, spread)


def test_design_matrix_refuses_before_fitting():
    with pytest.raises(RuntimeError, match="standardisation"):
        ScoreFusion(["artifact"]).design_matrix(
            pd.DataFrame({"artifact": [1.0], "label": [1]})
        )


def test_saved_standardisation_round_trips(tmp_path):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"artifact": rng.normal(-15, 6, 1500),
                          "label": rng.integers(0, 2, 1500)})
    fusion = ScoreFusion(["artifact"]).fit(frame)
    reloaded = ScoreFusion.load(fusion.save(tmp_path / "f.joblib"))
    assert reloaded.standardisation == fusion.standardisation
    assert np.allclose(reloaded.predict_proba(frame), fusion.predict_proba(frame))


# -- deployment prior -----------------------------------------------------------------
#
# A probability only means something against a base rate, and ours differ by a factor of
# six between corpora: ASVspoof eval is 10.3% bonafide, In-the-Wild 62.8%. Calibrating for
# one makes the other badly wrong, while leaving the ranking untouched.


def fitted_fusion(prior=0.15, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < prior).astype(int)
    artifact = -12.0 + 7.0 * labels + rng.normal(0, 5.0, n)
    return ScoreFusion(["artifact"]).fit(
        pd.DataFrame({"artifact": artifact, "label": labels})
    ), pd.DataFrame({"artifact": artifact, "label": labels})


def test_a_prior_shift_never_changes_the_ranking():
    """It is a monotone offset in log-odds, so EER must be identical."""
    fusion, frame = fitted_fusion()
    labels = frame.label.to_numpy()
    base = fusion.predict_proba(frame)
    shifted = fusion.predict_proba(frame, prior=0.9)
    assert eer_of(shifted, labels) == pytest.approx(eer_of(base, labels), abs=1e-12)


def test_supplying_the_true_prior_improves_calibration():
    fusion, frame = fitted_fusion(prior=0.15)
    labels = frame.label.to_numpy()
    true_prior = float(labels.mean())
    assert expected_calibration_error(
        fusion.predict_proba(frame, prior=true_prior), labels
    ) < expected_calibration_error(fusion.predict_proba(frame), labels)


def test_a_higher_prior_raises_every_probability():
    fusion, frame = fitted_fusion()
    low = fusion.predict_proba(frame, prior=0.05)
    high = fusion.predict_proba(frame, prior=0.80)
    assert (high > low).all()


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.5])
def test_an_impossible_prior_is_refused(bad):
    fusion, frame = fitted_fusion()
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        fusion.predict_proba(frame, prior=bad)


def test_balanced_weighting_records_an_even_fitted_prior():
    """class_weight='balanced' expresses probabilities against 0.5, not the split's rate."""
    fusion, _ = fitted_fusion(prior=0.1)
    assert fusion.fitted_prior == 0.5


def test_fitted_prior_survives_a_save_and_load(tmp_path):
    fusion, frame = fitted_fusion()
    reloaded = ScoreFusion.load(fusion.save(tmp_path / "f.joblib"))
    assert reloaded.fitted_prior == fusion.fitted_prior
    assert np.allclose(
        reloaded.predict_proba(frame, prior=0.3), fusion.predict_proba(frame, prior=0.3)
    )


# -- presence channels that leak ------------------------------------------------------


def test_a_signal_can_be_denied_a_presence_indicator():
    """Absence is usually informative; sometimes it is only corpus bookkeeping.

    On ASVspoof, whether an utterance has analysable silence separates the classes at
    AUC 0.78. Measured on the real fused scores, that channel carried the silence signal's
    entire apparent contribution: destroying the silence scores while keeping presence left
    EER at 5.04% against 5.00%, while keeping the scores and neutralising presence gave
    7.79%. The fusion layer had rediscovered the corpus artefact through the missing-value
    design meant to handle honest absence.
    """
    frame = two_signal_frame(missing_rate=0.4, seed=11)
    with_presence = ScoreFusion(["artifact", "speaker"])
    without = ScoreFusion(["artifact", "speaker"], presence_signals=["artifact"])
    with_presence.fit(frame)
    without.fit(frame)

    assert "speaker_present" in with_presence.metadata.coefficients
    assert "speaker_present" not in without.metadata.coefficients
    assert "speaker" in without.metadata.coefficients
    assert without.design_matrix(frame).shape[1] == with_presence.design_matrix(frame).shape[1] - 1


def test_withholding_presence_removes_the_label_hint_absence_carried():
    """Build a signal that is absent exactly when the label is 0, and confirm it is ignored."""
    rng = np.random.default_rng(12)
    labels = rng.integers(0, 2, 4000)
    artifact = -12.0 + 5.0 * (2 * labels - 1) + rng.normal(0, 6.0, 4000)
    # Pure leak: the score is noise, but its presence perfectly encodes the label.
    leaky = np.where(labels == 1, rng.normal(0, 1, 4000), np.nan)
    frame = pd.DataFrame({"artifact": artifact, "leaky": leaky, "label": labels})
    fit, held = frame.iloc[:2000], frame.iloc[2000:]
    held_labels = held.label.to_numpy()

    exploited = ScoreFusion(["artifact", "leaky"]).fit(fit).predict_proba(held)
    withheld = ScoreFusion(
        ["artifact", "leaky"], presence_signals=["artifact"]
    ).fit(fit).predict_proba(held)

    assert eer_of(exploited, held_labels) < 0.02, "the leak should be exploitable"
    assert eer_of(withheld, held_labels) > 0.10, "withholding presence must close it"


def test_presence_signals_survive_a_save_and_load(tmp_path):
    frame = two_signal_frame(missing_rate=0.3, seed=13)
    fusion = ScoreFusion(["artifact", "speaker"], presence_signals=["artifact"]).fit(frame)
    reloaded = ScoreFusion.load(fusion.save(tmp_path / "f.joblib"))
    assert reloaded.presence_signals == ["artifact"]
    assert np.allclose(reloaded.predict_proba(frame), fusion.predict_proba(frame))
