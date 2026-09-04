"""Guards on the locally generated modern-spoof sets.

The generation pipeline is where a leak would be cheapest to introduce and most expensive
to notice: it mints thousands of new labelled utterances, and a mistake about *which
split* a cloned speaker belongs to invalidates every eval number downstream rather than
raising. So the split-membership check is tested harder than anything else here.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load("kavach_augmented_builder", "build_augmented_manifest.py")


@pytest.fixture(scope="module")
def generator():
    return _load("kavach_spoof_generator", "generate_spoofs.py")


def base_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"speaker_id": "LA_0001", "split": "train"},
            {"speaker_id": "LA_0002", "split": "train"},
            {"speaker_id": "LA_0050", "split": "validation"},
            {"speaker_id": "LA_0090", "split": "test"},
        ]
    )


def clone_rows(*speakers: str) -> pd.DataFrame:
    return pd.DataFrame({"speaker_id": list(speakers)})


# -- the leakage guard ----------------------------------------------------------------


def test_clones_of_train_speakers_may_join_train(builder):
    builder.check_split_membership(clone_rows("LA_0001", "LA_0002"), base_manifest(), "train")


def test_a_test_speaker_clone_cannot_enter_training(builder):
    """The failure that would invalidate every eval number without raising."""
    with pytest.raises(SystemExit, match="leak speakers across splits"):
        builder.check_split_membership(clone_rows("LA_0001", "LA_0090"), base_manifest(), "train")


def test_a_validation_speaker_clone_cannot_enter_training(builder):
    with pytest.raises(SystemExit, match="LA_0050"):
        builder.check_split_membership(clone_rows("LA_0050"), base_manifest(), "train")


def test_a_train_speaker_clone_cannot_enter_validation(builder):
    """Model selection on a voice the model was fitted on is not selection."""
    with pytest.raises(SystemExit, match="leak speakers"):
        builder.check_split_membership(clone_rows("LA_0001"), base_manifest(), "validation")


def test_an_unknown_speaker_is_refused(builder):
    with pytest.raises(SystemExit, match="LA_9999"):
        builder.check_split_membership(clone_rows("LA_9999"), base_manifest(), "train")


def test_the_guard_names_the_offending_speakers(builder):
    """A build log says which speaker, or the failure is a puzzle rather than a report."""
    with pytest.raises(SystemExit) as raised:
        builder.check_split_membership(clone_rows("LA_0090"), base_manifest(), "train")
    assert "LA_0090" in str(raised.value)


# -- generator selection rules --------------------------------------------------------


def manifest_rows() -> list[dict]:
    return [
        {"speaker_id": "LA_0001", "label": "1", "path": "a.flac", "duration_s": "4.0"},
        {"speaker_id": "LA_0001", "label": "1", "path": "b.flac", "duration_s": "5.0"},
        {"speaker_id": "LA_0001", "label": "1", "path": "c.flac", "duration_s": "6.0"},
        {"speaker_id": "LA_0001", "label": "0", "path": "spoof.flac", "duration_s": "9.0"},
        {"speaker_id": "LA_0002", "label": "1", "path": "d.flac", "duration_s": "2.0"},
    ]


def test_references_accumulate_until_the_duration_is_met(generator):
    clips = generator.reference_clips(manifest_rows(), "LA_0001", minimum_seconds=8.0)
    assert clips == ["a.flac", "b.flac"]


def test_references_never_include_spoof_audio(generator):
    """Conditioning a clone on a spoof would clone the attack, not the speaker."""
    clips = generator.reference_clips(manifest_rows(), "LA_0001", minimum_seconds=14.0)
    assert "spoof.flac" not in clips


def test_a_speaker_without_enough_audio_yields_no_references(generator):
    """Better to skip the speaker than to condition on two seconds and call it a clone."""
    assert generator.reference_clips(manifest_rows(), "LA_0002", minimum_seconds=12.0) == []


def test_reference_selection_is_deterministic(generator):
    """The manifest builder reconstructs this rule when references.csv is absent."""
    first = generator.reference_clips(manifest_rows(), "LA_0001", 8.0)
    second = generator.reference_clips(manifest_rows(), "LA_0001", 8.0)
    assert first == second


# -- resampling -----------------------------------------------------------------------


def test_resampling_preserves_duration(generator):
    import numpy as np

    audio = np.sin(2 * np.pi * 220 * np.arange(24000) / 24000).astype(np.float32)
    out = generator.resample_to(audio, 24000, 16000)
    assert abs(len(out) / 16000 - len(audio) / 24000) < 0.01


def test_resampling_to_the_same_rate_is_a_no_op(generator):
    import numpy as np

    audio = np.arange(100, dtype=np.float32)
    assert np.array_equal(generator.resample_to(audio, 16000, 16000), audio)


@pytest.fixture(scope="module")
def eval_builder():
    return _load("kavach_spoof_manifest", "build_spoof_manifest.py")


@pytest.fixture(scope="module")
def f5_generator():
    return _load("kavach_f5_generator", "generate_spoofs_f5.py")


def test_generated_system_ids_are_never_asvspoof_attack_codes(eval_builder, f5_generator):
    """per_attack_eer keys on A07-A19; a fabricated code would corrupt that table.

    Checked on the modules that actually declare the names, rather than on one that does
    not - an earlier version of this test read a missing attribute through a default and
    passed no matter what.
    """
    from kavach.data.asvspoof import UNSEEN_ATTACKS

    declared = {eval_builder.SPOOF_SYSTEM, f5_generator.SPOOF_SYSTEM}
    assert declared == {"XTTS_v2", "F5_TTS"}
    for name in declared:
        assert name not in UNSEEN_ATTACKS
        assert not (name.startswith("A") and name[1:].isdigit())


def test_the_two_generators_are_distinguishable_in_the_manifest(eval_builder, f5_generator):
    """Training on one and testing on the other requires telling them apart."""
    assert eval_builder.SPOOF_SYSTEM != f5_generator.SPOOF_SYSTEM


def test_the_manifest_takes_the_generator_name_from_the_metadata(eval_builder):
    """The builder used to stamp its own constant on every row.

    Run against the F5-TTS output that would have relabelled every F5 clone `XTTS_v2` -
    merging the two generators in the one comparison built to keep them apart, with
    nothing raising and only the per-attack table quietly wrong. The constants differing
    is not enough; the builder has to *use* what the generator recorded.
    """
    f5 = pd.DataFrame(
        {
            "utt_id": ["F5_LA_0054_0000", "F5_LA_0054_0001"],
            "speaker_id": ["LA_0054"] * 2,
            "label": [0, 0],
            "system_id": ["F5_TTS", "F5_TTS"],
        }
    )
    assert eval_builder.spoof_system(f5) == "F5_TTS"

    xtts = f5.assign(system_id="XTTS_v2")
    assert eval_builder.spoof_system(xtts) == "XTTS_v2"


def test_the_bonafide_controls_do_not_name_the_generator(eval_builder):
    """generate_spoofs.py writes resampled genuine controls with system_id '-'."""
    frame = pd.DataFrame(
        {
            "speaker_id": ["LA_0054"] * 3,
            "label": [0, 1, 1],
            "system_id": ["F5_TTS", "-", "-"],
        }
    )
    assert eval_builder.spoof_system(frame) == "F5_TTS"


def test_a_generated_file_without_a_system_column_falls_back(eval_builder):
    frame = pd.DataFrame({"speaker_id": ["LA_0054"], "label": [0]})
    assert eval_builder.spoof_system(frame) == eval_builder.SPOOF_SYSTEM


def test_a_file_mixing_two_generators_is_refused_rather_than_guessed(eval_builder):
    frame = pd.DataFrame(
        {
            "speaker_id": ["LA_0054"] * 2,
            "label": [0, 0],
            "system_id": ["XTTS_v2", "F5_TTS"],
        }
    )
    with pytest.raises(SystemExit, match="mixes generators"):
        eval_builder.spoof_system(frame)
