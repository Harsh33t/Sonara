"""Phase 2 metric tests.

EER is the number the whole project is judged on, so it gets tested against cases whose
answer is known analytically rather than against a golden file.
"""

from __future__ import annotations

import numpy as np
import pytest

from kavach.eval.metrics import (
    ASV_LA_EVAL_DEFAULTS,
    bootstrap_eer_ci,
    compute_det_curve,
    compute_eer,
    compute_min_tdcf,
    summarise,
)


def test_perfect_separation_gives_zero_eer():
    bonafide = np.linspace(5.0, 10.0, 500)
    spoof = np.linspace(-10.0, -5.0, 500)
    eer, _ = compute_eer(bonafide, spoof)
    assert eer == pytest.approx(0.0, abs=1e-9)


def test_identical_distributions_give_chance_eer():
    rng = np.random.default_rng(0)
    bonafide = rng.standard_normal(20_000)
    spoof = rng.standard_normal(20_000)
    eer, _ = compute_eer(bonafide, spoof)
    assert eer == pytest.approx(0.5, abs=0.02)


def test_inverted_scores_give_worse_than_chance():
    """Sanity that score polarity is not silently forgiving."""
    bonafide = np.linspace(-10.0, -5.0, 500)
    spoof = np.linspace(5.0, 10.0, 500)
    eer, _ = compute_eer(bonafide, spoof)
    assert eer == pytest.approx(1.0, abs=1e-9)


def test_known_overlap_gives_expected_eer():
    """Two unit gaussians separated by 2 sigma: EER = Phi(-d/2) with d = 2."""
    from scipy.stats import norm

    rng = np.random.default_rng(7)
    bonafide = rng.standard_normal(200_000) + 1.0
    spoof = rng.standard_normal(200_000) - 1.0
    eer, _ = compute_eer(bonafide, spoof)
    assert eer == pytest.approx(float(norm.cdf(-1.0)), abs=0.005)


def test_det_curve_endpoints_are_well_formed():
    rng = np.random.default_rng(1)
    frr, far, thresholds = compute_det_curve(rng.standard_normal(500) + 2, rng.standard_normal(500))
    assert frr[0] == pytest.approx(0.0)
    assert far[0] == pytest.approx(1.0)
    assert frr[-1] == pytest.approx(1.0)
    assert far[-1] == pytest.approx(0.0)
    assert np.all(np.diff(frr) >= -1e-12), "miss rate must be non-decreasing"
    assert np.all(np.diff(far) <= 1e-12), "false-alarm rate must be non-increasing"
    assert thresholds.size == frr.size


def test_det_curve_rejects_single_class_input():
    with pytest.raises(ValueError):
        compute_det_curve(np.array([1.0, 2.0]), np.array([]))


def test_min_tdcf_is_zero_for_a_perfect_system():
    tdcf, _ = compute_min_tdcf(np.linspace(5, 10, 500), np.linspace(-10, -5, 500))
    assert tdcf == pytest.approx(0.0, abs=1e-9)


def test_min_tdcf_is_bounded_and_worse_for_a_worse_system():
    rng = np.random.default_rng(3)
    good_bona = rng.standard_normal(5000) + 3.0
    weak_bona = rng.standard_normal(5000) + 0.5
    spoof = rng.standard_normal(5000)

    good, _ = compute_min_tdcf(good_bona, spoof)
    weak, _ = compute_min_tdcf(weak_bona, spoof)
    assert 0.0 <= good <= 1.0
    assert 0.0 <= weak <= 1.0
    assert good < weak


def test_summarise_reports_counts_and_flags_unofficial_tdcf():
    rng = np.random.default_rng(5)
    scores = np.concatenate([rng.standard_normal(300) + 2, rng.standard_normal(700)])
    labels = np.concatenate([np.ones(300), np.zeros(700)])
    report = summarise(scores, labels)
    assert report.n_bonafide == 300
    assert report.n_spoof == 700
    assert 0.0 <= report.eer <= 1.0
    assert report.tdcf_is_official is False, "must not claim the official t-DCF"
    assert "EER" in report.as_row()


def test_summarise_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        summarise(np.zeros(10), np.zeros(9))


def test_asv_operating_point_produces_valid_costs():
    """A bad ASV operating point should raise rather than silently produce nonsense."""
    rng = np.random.default_rng(2)
    bona, spoof = rng.standard_normal(500) + 2, rng.standard_normal(500)
    tdcf, _ = compute_min_tdcf(bona, spoof, asv=ASV_LA_EVAL_DEFAULTS)
    assert np.isfinite(tdcf)


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(11)
    scores = np.concatenate([rng.standard_normal(800) + 1.5, rng.standard_normal(800)])
    labels = np.concatenate([np.ones(800), np.zeros(800)])
    point, _ = compute_eer(scores[labels == 1], scores[labels == 0])
    lo, hi = bootstrap_eer_ci(scores, labels, n_resamples=200, seed=0)
    assert lo <= point <= hi
    assert hi - lo < 0.15


def test_bootstrap_ci_is_reproducible():
    rng = np.random.default_rng(12)
    scores = np.concatenate([rng.standard_normal(400) + 1.0, rng.standard_normal(400)])
    labels = np.concatenate([np.ones(400), np.zeros(400)])
    a = bootstrap_eer_ci(scores, labels, n_resamples=100, seed=42)
    b = bootstrap_eer_ci(scores, labels, n_resamples=100, seed=42)
    assert a == b


# --- held-out codec conditions -------------------------------------------------------
#
# The headline codec EER is measured on the same 8 telephony paths the model trained on.
# These tests guard the machinery that produces an honest held-out number instead: that a
# held-out condition really is differently seeded, that it never shares a cache directory
# with the training pool, and that the report says which figure to quote.


def _cell(model, condition, eer, pool_seed=None):
    from kavach.eval.matrix import CellResult

    return CellResult(
        model=model,
        condition=condition,
        eer=eer,
        eer_ci=(eer - 0.002, eer + 0.002),
        min_tdcf=0.1,
        n_bonafide=100,
        n_spoof=900,
        pool_seed=pool_seed,
    )


def test_held_out_conditions_use_a_pool_the_training_run_never_saw():
    from kavach.data.dataset import build_augmentation_pool, pool_fingerprint
    from kavach.eval.matrix import CONDITIONS, TRAINING_POOL_SEED

    trained = build_augmentation_pool(8, TRAINING_POOL_SEED)
    trained_paths = {c.fingerprint() for c in trained}

    held_out = [c for c in CONDITIONS.values() if c.is_held_out]
    assert held_out, "at least one held-out codec condition must exist"
    for condition in held_out:
        pool = build_augmentation_pool(8, condition.pool_seed)
        assert pool_fingerprint(pool) != pool_fingerprint(trained)
        assert not ({c.fingerprint() for c in pool} & trained_paths), (
            f"{condition.name} reuses a telephony path from the training pool"
        )


def test_matched_codec_condition_is_not_labelled_held_out():
    from kavach.eval.matrix import CONDITIONS, TRAINING_POOL_SEED

    assert CONDITIONS["codec"].pool_seed == TRAINING_POOL_SEED
    assert CONDITIONS["codec"].is_held_out is False
    assert CONDITIONS["clean"].is_held_out is False


def test_held_out_codec_rejects_the_training_seed():
    from kavach.eval.matrix import TRAINING_POOL_SEED, held_out_codec

    with pytest.raises(ValueError, match="training pool seed"):
        held_out_codec("bogus", TRAINING_POOL_SEED)


def test_every_pool_gets_its_own_cache_directory():
    """Cache entries are keyed by variant index only, so two pools must never share one."""
    from pathlib import Path

    from kavach.eval.matrix import CONDITIONS, condition_cache_dir

    root = Path("cache_root")
    dirs = {}
    for name, condition in CONDITIONS.items():
        path = condition_cache_dir(condition, root)
        if path is None:
            assert not condition.augment, f"{name} needs a cache but was given none"
            continue
        assert dirs.setdefault(path, condition.pool_seed) == condition.pool_seed, (
            f"{name} shares cache {path} with a differently seeded pool"
        )


def test_score_model_cannot_be_pointed_at_the_wrong_pools_cache():
    """The condition, not the caller, decides the seed - so they cannot disagree."""
    import inspect

    from kavach.eval.matrix import score_model

    params = inspect.signature(score_model).parameters
    assert "seed" not in params
    assert "cache_root" in params


def test_matrix_orders_columns_deterministically():
    from kavach.eval.matrix import render_matrix

    cells = [
        _cell("clean", "codec_unseen", 0.30, 20260827),
        _cell("clean", "clean", 0.04),
        _cell("clean", "codec", 0.32, 1234),
        _cell("codec_augmented", "codec", 0.05, 1234),
        _cell("codec_augmented", "clean", 0.06),
        _cell("codec_augmented", "codec_unseen", 0.09, 20260827),
    ]
    header = render_matrix(cells).splitlines()[0]
    assert header.index("clean") < header.index("**codec**") < header.index("codec_unseen")


def test_matrix_reports_the_generalisation_gap_and_says_which_number_to_quote():
    from kavach.eval.matrix import render_matrix

    cells = [
        _cell("clean", "codec", 0.3206, 1234),
        _cell("codec_augmented", "codec", 0.0488, 1234),
        _cell("clean", "codec_unseen", 0.3500, 20260827),
        _cell("codec_augmented", "codec_unseen", 0.0910, 20260827),
    ]
    text = render_matrix(cells)
    assert "+4.22 pts" in text, "the matched-to-held-out gap must be stated"
    assert "9.10% EER" in text and "not 4.88%" in text
    assert "difficulty control" in text, "the clean-trained control column must be shown"


def test_matrix_does_not_claim_a_gap_when_no_held_out_pool_was_scored():
    from kavach.eval.matrix import render_matrix

    text = render_matrix(
        [_cell("clean", "codec", 0.32, 1234), _cell("codec_augmented", "codec", 0.05, 1234)]
    )
    assert "Codec generalisation" not in text
    assert "84% relative reduction" in text
