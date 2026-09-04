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
    frame = pd.DataFrame({"artifact": [0.9, 0.9], "speaker": [np.nan, 0.5], "label": [1, 1]})
    matrix = ScoreFusion(["artifact", "speaker"]).design_matrix(frame)
    absent, neutral = matrix[0], matrix[1]
    # Same log-odds contribution of zero, but the presence flag distinguishes them.
    assert absent[2] == 0.0 and neutral[2] == pytest.approx(0.0)
    assert absent[3] == 0.0
    assert neutral[3] == 1.0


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
    fusion = ScoreFusion(["artifact", "speaker"])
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
