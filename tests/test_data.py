"""Data-layer tests: label polarity, leakage detection, and cache correctness.

The label-polarity test is the highest-value test in the repo. The parquet mirror encodes
bonafide as 0 and Kavach encodes it as 1; a silent flip there would invert every EER in
the project and still look plausible.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kavach.data.asvspoof import (
    KNOWN_ATTACKS,
    MANIFEST_COLUMNS,
    UNSEEN_ATTACKS,
    Manifest,
    check_integrity,
)
from kavach.data.dataset import (
    CACHE_MARKER,
    DatasetConfig,
    SpoofDataset,
    build_augmentation_pool,
    collate,
    pad_to_length,
    pool_fingerprint,
    verify_cache_pool,
)
from kavach.utils.paths import data_dir

MANIFEST_PATH = data_dir() / "processed" / "asvspoof2019" / "manifest.csv"
needs_data = pytest.mark.skipif(
    not MANIFEST_PATH.exists(), reason="ASVspoof not prepared; run scripts/prepare_asvspoof.py"
)


def _row(utt, spk, sysid, label, split, path="x.flac", dur=3.0):
    return dict(zip(MANIFEST_COLUMNS, [utt, spk, sysid, label, split, path, dur]))


# -- manifest / integrity ----------------------------------------------------------


def test_manifest_requires_its_columns():
    with pytest.raises(ValueError):
        Manifest(pd.DataFrame({"utt_id": ["a"]}))


def test_integrity_flags_speaker_leakage():
    frame = pd.DataFrame(
        [
            _row("u1", "spk_shared", "-", 1, "train"),
            _row("u2", "spk_shared", "A01", 0, "train"),
            _row("u3", "spk_dev", "-", 1, "validation"),
            _row("u4", "spk_shared", "-", 1, "test"),
            _row("u5", "spk_eval", "A07", 0, "test"),
        ]
    )
    report = check_integrity(Manifest(frame), strict_counts=False)
    assert not report.ok
    assert any("SPEAKER LEAKAGE" in p for p in report.problems)


def test_integrity_flags_attack_leakage():
    frame = pd.DataFrame(
        [
            _row("u1", "spk_a", "A07", 0, "train"),
            _row("u2", "spk_b", "A07", 0, "test"),
        ]
    )
    report = check_integrity(Manifest(frame), strict_counts=False)
    assert not report.ok
    assert any("ATTACK LEAKAGE" in p for p in report.problems)


def test_integrity_flags_truncated_split():
    frame = pd.DataFrame([_row("u1", "spk_a", "-", 1, "train")])
    report = check_integrity(Manifest(frame), strict_counts=True)
    assert not report.ok
    assert any("expected 25380" in p for p in report.problems)


def test_attack_sets_are_disjoint_by_construction():
    assert not (KNOWN_ATTACKS & UNSEEN_ATTACKS)
    assert len(KNOWN_ATTACKS) == 6 and len(UNSEEN_ATTACKS) == 13


# -- against the real prepared dataset ---------------------------------------------


@pytest.fixture(scope="module")
def manifest() -> Manifest:
    return Manifest.load(MANIFEST_PATH)


@needs_data
def test_real_manifest_passes_integrity(manifest):
    report = check_integrity(manifest)
    assert report.ok, report.render()


@needs_data
def test_bonafide_label_polarity(manifest):
    """label 1 must mean bonafide, and bonafide rows must carry system_id '-'."""
    frame = manifest.frame
    bonafide = frame[frame["label"] == 1]
    spoof = frame[frame["label"] == 0]
    assert set(bonafide["system_id"]) == {"-"}
    assert "-" not in set(spoof["system_id"])
    # Bonafide is the minority class in ASVspoof LA; if this inverts, the mapping flipped.
    assert len(bonafide) < len(spoof)


@needs_data
def test_split_sizes_match_the_official_corpus(manifest):
    assert len(manifest.for_split("train")) == 25_380
    assert len(manifest.for_split("validation")) == 24_844
    assert len(manifest.for_split("test")) == 71_237


@needs_data
def test_dev_alias_resolves(manifest):
    assert len(manifest.for_split("dev")) == len(manifest.for_split("validation"))


@needs_data
def test_dataset_returns_fixed_length_crops(manifest):
    dataset = SpoofDataset(manifest.for_split("train"), DatasetConfig(crop_seconds=4.0))
    item = dataset[0]
    assert item["waveform"].shape == (64_000,)
    assert item["label"] in (0, 1)


@needs_data
def test_eval_mode_is_deterministic(manifest):
    """Two models must be comparable, which requires identical eval waveforms."""
    config = DatasetConfig(random_crop=False, augment=False)
    a = SpoofDataset(manifest.for_split("validation"), config)
    b = SpoofDataset(manifest.for_split("validation"), config)
    for i in (0, 17, 123):
        assert np.array_equal(a[i]["waveform"].numpy(), b[i]["waveform"].numpy())


@needs_data
def test_augmented_eval_mode_is_deterministic(manifest):
    config = DatasetConfig(random_crop=False, augment=True, augment_prob=1.0)
    a = SpoofDataset(manifest.for_split("validation"), config)
    b = SpoofDataset(manifest.for_split("validation"), config)
    for i in (0, 5):
        assert np.array_equal(a[i]["waveform"].numpy(), b[i]["waveform"].numpy())


@needs_data
def test_training_mode_actually_varies(manifest):
    dataset = SpoofDataset(manifest.for_split("train"), DatasetConfig(random_crop=True))
    first = dataset[0]["waveform"].numpy()
    assert any(not np.array_equal(first, dataset[0]["waveform"].numpy()) for _ in range(10)), (
        "random cropping produced identical crops ten times"
    )


@needs_data
def test_disk_cache_is_bit_identical_to_recomputing(manifest, tmp_path):
    """The cache is a speed optimisation only. If it changes a waveform, results shift."""
    utt = manifest.for_split("validation")[0]
    from kavach.audio.io import load_audio

    audio, sr = load_audio(utt.path)

    uncached = SpoofDataset(manifest, DatasetConfig(augment=True, cache_dir=None))
    cached = SpoofDataset(manifest, DatasetConfig(augment=True, cache_dir=tmp_path))

    direct, _ = uncached.degrade(utt.utt_id, 3, audio, sr)
    built, _ = cached.degrade(utt.utt_id, 3, audio, sr)  # writes the cache
    reread, _ = cached.degrade(utt.utt_id, 3, audio, sr)  # reads it back

    assert cached.variant_path(utt.utt_id, 3).exists()
    assert np.allclose(direct, built, atol=1e-4)
    assert np.allclose(built, reread, atol=1e-4)


@needs_data
def test_collate_preserves_metadata(manifest):
    dataset = SpoofDataset(manifest.for_split("train"), DatasetConfig())
    batch = collate([dataset[i] for i in range(4)])
    assert batch["waveform"].shape == (4, 64_000)
    assert batch["label"].shape == (4,)
    assert len(batch["system_id"]) == 4


# -- pure helpers ------------------------------------------------------------------


def test_pad_tiles_rather_than_zero_filling():
    """Zero padding would leak utterance-length statistics into the label."""
    short = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    padded = pad_to_length(short, 8)
    assert padded.size == 8
    assert np.count_nonzero(padded) == 8
    assert np.array_equal(padded[:3], short)


def test_pad_truncates_when_already_long_enough():
    assert pad_to_length(np.arange(10, dtype=np.float32), 4).size == 4


def test_augmentation_pool_is_reproducible():
    a = build_augmentation_pool(8, seed=1234)
    b = build_augmentation_pool(8, seed=1234)
    c = build_augmentation_pool(8, seed=99)
    assert [x.fingerprint() for x in a] == [x.fingerprint() for x in b]
    assert [x.fingerprint() for x in a] != [x.fingerprint() for x in c]


def test_augmentation_pool_covers_multiple_codecs():
    pool = build_augmentation_pool(8, seed=1234)
    assert len({cfg.codec for cfg in pool}) >= 3, "augmentation pool lacks codec diversity"


@needs_data
def test_short_utterances_still_vary_in_training_mode(manifest):
    """Utterances shorter than the crop are tiled; the tiling phase must still move."""
    frame = manifest.for_split("train").frame
    short = frame[frame["duration_s"] < 3.0]
    if short.empty:
        pytest.skip("no utterances shorter than the crop length")
    dataset = SpoofDataset(Manifest(short), DatasetConfig(random_crop=True))
    first = dataset[0]["waveform"].numpy()
    assert any(not np.array_equal(first, dataset[0]["waveform"].numpy()) for _ in range(10))


@needs_data
def test_short_utterances_are_deterministic_in_eval_mode(manifest):
    frame = manifest.for_split("validation").frame
    short = frame[frame["duration_s"] < 3.0]
    if short.empty:
        pytest.skip("no utterances shorter than the crop length")
    dataset = SpoofDataset(Manifest(short), DatasetConfig(random_crop=False))
    assert np.array_equal(dataset[0]["waveform"].numpy(), dataset[0]["waveform"].numpy())


@needs_data
def test_planned_variant_matches_what_getitem_actually_uses(manifest):
    """The cache warmer predicts variants; if that prediction drifts from the loader,
    it would warm the wrong entries and every eval would silently recompute."""
    config = DatasetConfig(augment=True, augment_prob=1.0, random_crop=False)
    dataset = SpoofDataset(manifest.for_split("validation"), config)
    for i in range(6):
        utt = dataset.manifest[i]
        assert dataset.planned_variant(utt.utt_id) == dataset[i]["variant"]


@needs_data
def test_planned_variant_refuses_in_training_mode(manifest):
    dataset = SpoofDataset(manifest.for_split("train"), DatasetConfig(augment=True))
    with pytest.raises(ValueError):
        dataset.planned_variant("LA_T_1000137")


@needs_data
def test_no_augmentation_means_no_variant(manifest):
    dataset = SpoofDataset(
        manifest.for_split("validation"), DatasetConfig(augment=False, random_crop=False)
    )
    assert dataset[0]["variant"] == -1
    assert dataset.planned_variant(dataset.manifest[0].utt_id) == -1


# -- degradation-cache pool guard --------------------------------------------------
#
# The cache is keyed by (variant index, utt_id) and carries no record of which pool
# that index belonged to. Sharing one directory between two pools would serve the
# wrong audio under a right-looking filename, which is exactly the failure a
# held-out-codec evaluation would otherwise walk into.


def test_pool_fingerprint_distinguishes_differently_seeded_pools():
    a = build_augmentation_pool(8, 1234)
    assert pool_fingerprint(a) == pool_fingerprint(build_augmentation_pool(8, 1234))
    assert pool_fingerprint(a) != pool_fingerprint(build_augmentation_pool(8, 9999))


def test_verify_cache_pool_stamps_then_accepts_the_same_pool(tmp_path):
    pool = build_augmentation_pool(8, 1234)
    verify_cache_pool(tmp_path, pool, 1234)

    marker = tmp_path / CACHE_MARKER
    assert marker.exists(), "first use must stamp the cache directory"

    before = marker.read_bytes()
    verify_cache_pool(tmp_path, pool, 1234)
    assert marker.read_bytes() == before, "reuse must not rewrite the marker"


def test_verify_cache_pool_rejects_a_different_pool(tmp_path):
    verify_cache_pool(tmp_path, build_augmentation_pool(8, 1234), 1234)
    with pytest.raises(ValueError, match="different augmentation"):
        verify_cache_pool(tmp_path, build_augmentation_pool(8, 9999), 9999)


def test_verify_cache_pool_rejects_a_different_pool_size(tmp_path):
    verify_cache_pool(tmp_path, build_augmentation_pool(8, 1234), 1234)
    with pytest.raises(ValueError, match="different augmentation"):
        verify_cache_pool(tmp_path, build_augmentation_pool(4, 1234), 1234)


def test_spoof_dataset_raises_when_cache_pool_disagrees(tmp_path):
    """The guard must fire through the normal SpoofDataset construction path."""
    manifest = Manifest(pd.DataFrame([_row("u1", "spk_a", "-", 1, "train")]))
    cache = tmp_path / "degraded"

    SpoofDataset(manifest, DatasetConfig(augment=True, cache_dir=cache, seed=1234))
    with pytest.raises(ValueError, match="different augmentation"):
        SpoofDataset(manifest, DatasetConfig(augment=True, cache_dir=cache, seed=4321))


def test_clean_dataset_does_not_stamp_a_cache(tmp_path):
    """A non-augmenting dataset has no pool, so it must not claim the directory."""
    manifest = Manifest(pd.DataFrame([_row("u1", "spk_a", "-", 1, "train")]))
    cache = tmp_path / "degraded"
    SpoofDataset(manifest, DatasetConfig(augment=False, cache_dir=cache))
    assert not (cache / CACHE_MARKER).exists()


# -- locally generated training material ---------------------------------------------


def test_locally_generated_training_systems_are_noted_not_flagged(tmp_path):
    """Adding XTTS clones to training is deliberate, not a corpus fault.

    The check hardcoded "training attacks are exactly A01-A06", which was right while the
    corpus was pure ASVspoof and wrong once modern attacks were added on purpose. The
    invariant that still matters for them - never appearing in eval - is the leakage check,
    which is untouched.
    """
    real = tmp_path / "a.flac"
    real.write_bytes(b"")
    frame = pd.DataFrame(
        [
            _row("t1", "S1", "A01", 0, "train", str(real)),
            _row("t2", "S1", "XTTS_v2", 0, "train", str(real)),
            _row("t3", "S1", "-", 1, "train", str(real)),
            _row("d1", "S2", "A02", 0, "validation", str(real)),
            _row("d2", "S2", "-", 1, "validation", str(real)),
            _row("e1", "S3", "A07", 0, "test", str(real)),
            _row("e2", "S3", "-", 1, "test", str(real)),
        ]
    )
    report = check_integrity(Manifest(frame), strict_counts=False)
    assert report.ok, report.render()
    assert any("locally generated training systems" in n for n in report.notes)


def test_an_out_of_range_asvspoof_code_in_training_is_still_a_problem(tmp_path):
    """A stray A-code means the split boundary moved - a corpus fault, not a choice."""
    real = tmp_path / "a.flac"
    real.write_bytes(b"")
    frame = pd.DataFrame(
        [
            _row("t1", "S1", "A11", 0, "train", str(real)),
            _row("t2", "S1", "-", 1, "train", str(real)),
            _row("e1", "S3", "A07", 0, "test", str(real)),
            _row("e2", "S3", "-", 1, "test", str(real)),
        ]
    )
    report = check_integrity(Manifest(frame), strict_counts=False)
    assert not report.ok
    assert any("unexpected ASVspoof training attacks" in p for p in report.problems)


def test_a_generated_system_appearing_in_eval_is_still_leakage(tmp_path):
    """Relaxing the A-code rule must not relax the rule that matters."""
    real = tmp_path / "a.flac"
    real.write_bytes(b"")
    frame = pd.DataFrame(
        [
            _row("t1", "S1", "XTTS_v2", 0, "train", str(real)),
            _row("t2", "S1", "-", 1, "train", str(real)),
            _row("e1", "S3", "XTTS_v2", 0, "test", str(real)),
            _row("e2", "S3", "-", 1, "test", str(real)),
        ]
    )
    report = check_integrity(Manifest(frame), strict_counts=False)
    assert not report.ok
    assert any("ATTACK LEAKAGE" in p for p in report.problems)


def test_default_pool_family_is_narrowband_only():
    """The default draws no wideband path, which is why live WebRTC audio is off-domain.

    Every checkpoint in `models_store` was trained on this default. Recording it as a test
    keeps the fact visible: `opus_wb` and `amr_wb` exist as presets but a training run
    reaches them only if a config asks for a family that includes them. A large draw is used
    because the claim is about the sampler's support, not about one unlucky seed.
    """
    codecs = {cfg.codec for cfg in build_augmentation_pool(200, seed=1234)}
    assert not codecs & {"opus_wb", "amr_wb"}


def test_wideband_families_reach_wideband():
    for family in ("wideband", "all"):
        codecs = {c.codec for c in build_augmentation_pool(60, seed=1234, preset_family=family)}
        assert codecs & {"opus_wb", "amr_wb"}, f"preset_family={family!r} must reach wideband"


def test_wideband_family_excludes_consumer_codecs():
    """`wideband` changes one variable against `narrowband`, which is the whole point.

    ALL_PRESETS also carries MP3, AAC and Ogg. Drawing the wideband experiment from `all`
    would change two things at once and make the comparison against codec_augmented
    uninterpretable.
    """
    codecs = {c.codec for c in build_augmentation_pool(200, seed=1234, preset_family="wideband")}
    assert not codecs & {"mp3_low", "mp3_standard", "aac_voice", "ogg_vorbis"}


def test_train_wideband_config_actually_draws_wideband():
    """Pin the real experiment, not the abstraction.

    A pool of 8 drawn from 10 presets is not guaranteed to contain any particular one -
    seed 20260827 on this family happens to yield none. What matters is that the pool
    `configs/train_wideband.yaml` will actually build contains wideband, so this reads the
    config rather than restating its values.
    """
    import yaml

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "train_wideband.yaml").read_text())
    pool = build_augmentation_pool(cfg["pool_size"], cfg["seed"], cfg["preset_family"])
    assert {c.codec for c in pool} & {"opus_wb", "amr_wb"}, (
        "train_wideband.yaml would train without a single wideband path"
    )


def test_preset_family_default_matches_explicit_narrowband():
    """Adding the argument must not move an existing pool, or every cache is invalidated."""
    for seed in (1234, 20260827, 4242):
        assert pool_fingerprint(build_augmentation_pool(8, seed)) == pool_fingerprint(
            build_augmentation_pool(8, seed, preset_family="narrowband")
        )
