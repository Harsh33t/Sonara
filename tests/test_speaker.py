"""ECAPA speaker consistency: the enrollment contract and the scoring geometry.

The rule CLAUDE.md states for this signal specifically - no enrollment means null, never
a fabricated score - is the one most likely to be quietly broken under pressure, because
a missing sub-score is inconvenient for a fusion layer and 0.5 is right there. These tests
make that impossible rather than discouraged.

Nothing here loads the pretrained encoder. The geometry, the enrollment bookkeeping and
the refusal paths are all testable without it, and a test suite that downloads an 80 MB
model to assert a cosine is a test suite nobody runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from kavach.signals.base import INSUFFICIENT_AUDIO, NO_ENROLLMENT, OK
from kavach.signals.speaker import (
    EMBEDDING_DIM,
    MIN_AUDIO_SAMPLES,
    Enrollment,
    SpeakerConsistency,
    _l2_normalise,
)


def scorer_without_model() -> SpeakerConsistency:
    """A SpeakerConsistency that never touches the pretrained encoder."""
    instance = SpeakerConsistency.__new__(SpeakerConsistency)
    instance.enrollments = {}
    instance.embedder = None
    return instance


def direction(seed: int, dim: int = EMBEDDING_DIM) -> np.ndarray:
    return _l2_normalise(np.random.default_rng(seed).standard_normal((1, dim)))[0]


# -- the no-enrollment contract -------------------------------------------------------


def test_scoring_without_any_enrollment_returns_null():
    """CLAUDE.md, verbatim: must return null, never a fabricated score."""
    result = scorer_without_model().score(np.zeros(MIN_AUDIO_SAMPLES, np.float32))
    assert result.score is None
    assert result.status == NO_ENROLLMENT


def test_scoring_an_embedding_without_enrollment_returns_null():
    result = scorer_without_model().score_embedding(direction(0))
    assert result.score is None
    assert result.status == NO_ENROLLMENT


def test_an_unknown_speaker_is_not_silently_scored_against_someone_else():
    """Falling back to another enrollment would answer a question nobody asked."""
    scorer = scorer_without_model()
    scorer.enroll_embeddings("alice", direction(1)[None, :])
    result = scorer.score_embedding(direction(2), "bob")
    assert result.score is None
    assert result.status == NO_ENROLLMENT
    assert "bob" in result.detail


def test_too_little_audio_is_refused_rather_than_scored():
    scorer = scorer_without_model()
    scorer.enroll_embeddings("alice", direction(1)[None, :])
    result = scorer.score(np.zeros(MIN_AUDIO_SAMPLES // 2, np.float32), "alice")
    assert result.score is None
    assert result.status == INSUFFICIENT_AUDIO


def test_is_enrolled_reflects_reality():
    scorer = scorer_without_model()
    assert scorer.is_enrolled is False
    scorer.enroll_embeddings("alice", direction(1)[None, :])
    assert scorer.is_enrolled is True


# -- scoring geometry -----------------------------------------------------------------


def test_the_same_voice_scores_higher_than_a_different_one():
    scorer = scorer_without_model()
    alice = direction(1)
    scorer.enroll_embeddings("alice", alice[None, :])

    same = scorer.score_embedding(alice, "alice")
    other = scorer.score_embedding(direction(99), "alice")
    assert same.status == OK
    assert same.score > other.score
    assert same.features["cosine_similarity"] == pytest.approx(1.0, abs=1e-6)


def test_the_score_is_a_monotone_map_of_cosine_into_the_unit_range():
    """SignalScore requires [0, 1]; the mapping must not reorder anything."""
    scorer = scorer_without_model()
    scorer.enroll_embeddings("alice", direction(1)[None, :])

    results = [scorer.score_embedding(direction(s), "alice") for s in range(2, 12)]
    cosines = [r.features["cosine_similarity"] for r in results]
    scores = [r.score for r in results]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert np.argsort(cosines).tolist() == np.argsort(scores).tolist()


def test_an_opposed_embedding_lands_at_the_bottom_of_the_range():
    scorer = scorer_without_model()
    alice = direction(1)
    scorer.enroll_embeddings("alice", alice[None, :])
    result = scorer.score_embedding(-alice, "alice")
    assert result.score == pytest.approx(0.0, abs=1e-6)


def test_a_centroid_is_the_normalised_mean_of_its_clips():
    scorer = scorer_without_model()
    clips = np.vstack([direction(1), direction(2), direction(3)])
    enrollment = scorer.enroll_embeddings("alice", clips)
    expected = _l2_normalise(_l2_normalise(clips).mean(axis=0, keepdims=True))
    assert np.allclose(enrollment.centroid, expected)
    assert enrollment.n_utterances == 3
    assert np.isclose(np.linalg.norm(enrollment.centroid), 1.0)


def test_enrolling_more_clips_of_one_voice_tightens_towards_it():
    """Averaging should converge on the speaker, not drift away from them."""
    truth = direction(7)
    rng = np.random.default_rng(0)
    noisy = _l2_normalise(truth[None, :] + 0.3 * rng.standard_normal((20, EMBEDDING_DIM)))

    scorer = scorer_without_model()
    few = scorer.enroll_embeddings("a", noisy[:2]).similarity(truth)
    many = scorer.enroll_embeddings("a", noisy).similarity(truth)
    assert many > few


def test_scoring_without_a_claimed_identity_picks_the_closest_enrollment():
    scorer = scorer_without_model()
    scorer.enroll_embeddings("alice", direction(1)[None, :])
    scorer.enroll_embeddings("bob", direction(2)[None, :])
    result = scorer.score_embedding(direction(2))
    assert result.status == OK
    assert "bob" in result.detail


def test_enrollment_records_which_utterances_built_it():
    """The evaluation asserts these never reappear as trials; it needs them recorded."""
    scorer = scorer_without_model()
    enrollment = scorer.enroll_embeddings(
        "alice", np.vstack([direction(1), direction(2)]), utt_ids=("u1", "u2")
    )
    assert enrollment.utt_ids == ("u1", "u2")


def test_similarity_is_scale_invariant():
    """Cosine must not depend on embedding magnitude, or averaging would skew it."""
    alice = direction(1)
    enrollment = Enrollment("alice", alice[None, :], 1)
    assert enrollment.similarity(alice) == pytest.approx(
        enrollment.similarity(alice * 17.0), abs=1e-9
    )
