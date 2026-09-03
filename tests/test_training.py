"""Resume safety for the training loop.

Two failures cost real time on this build and both are guarded here. A checkpoint written
before resume support carries weights only, so "continuing" from it restarts AdamW cold
and re-enters the cosine schedule at the wrong learning rate while still calling itself
epoch N. And History.best_val_eer starts at infinity, so epoch 0 of a *fresh* run
unconditionally overwrites best.pt - which is how a measured checkpoint was destroyed
once already.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import pytest

from kavach.training.loop import RESUME_CRITICAL, TrainConfig, validate_resume_payload

_TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train.py"


@pytest.fixture(scope="module")
def train_cli():
    """scripts/train.py loaded as a module - it is a script, not an installed package."""
    spec = importlib.util.spec_from_file_location("kavach_train_cli", _TRAIN_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resumable_payload(config: TrainConfig, epoch: int = 3) -> dict:
    """The shape save_checkpoint writes, without needing a GPU to write one."""
    return {
        "model": {},
        "train_config": asdict(config),
        "epoch": epoch,
        "val_eer": 0.0033,
        "optimizer": {"state": {}},
        "scheduler": {"last_epoch": epoch},
        "scaler": {"scale": 65536.0},
        "bad_epochs": 1,
        "history": {"best_epoch": 2, "best_val_eer": 0.0033, "records": []},
    }


# -- checkpoint completeness ----------------------------------------------------------


def test_accepts_a_complete_checkpoint_from_the_same_config():
    config = TrainConfig(name="codec_augmented", augment=True)
    validate_resume_payload(resumable_payload(config), config, "last.pt")


@pytest.mark.parametrize("dropped", ["optimizer", "scheduler", "scaler", "history"])
def test_rejects_a_checkpoint_missing_any_resume_state(dropped):
    config = TrainConfig()
    payload = resumable_payload(config)
    del payload[dropped]
    with pytest.raises(ValueError, match="predates resume support"):
        validate_resume_payload(payload, config, "best.pt")


def test_weights_only_checkpoint_is_refused_rather_than_silently_cold_started():
    """Exactly the shape the Phase 2 checkpoints have. It must not look resumable."""
    config = TrainConfig()
    legacy = {
        "model": {},
        "aasist_config": {},
        "train_config": asdict(config),
        "epoch": 9,
        "val_eer": 0.0033,
        "ssl_model": config.ssl_model,
        "ssl_layer": config.ssl_layer,
        "ssl_hidden": 1024,
    }
    with pytest.raises(ValueError, match="optimiser cold"):
        validate_resume_payload(legacy, config, "models_store/codec_augmented/best.pt")


# -- config drift ---------------------------------------------------------------------


def test_refuses_to_resume_a_clean_run_as_a_codec_run():
    """The exact mistake that would splice two arms of the 2x2 into one history."""
    checkpoint_config = TrainConfig(name="clean", augment=False)
    resumed_as = TrainConfig(name="codec_augmented", augment=True)
    with pytest.raises(ValueError, match="augment"):
        validate_resume_payload(
            resumable_payload(checkpoint_config), resumed_as, "clean/last.pt"
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("augment_prob", 0.5),
        ("pool_size", 4),
        ("crop_seconds", 2.0),
        ("seed", 999),
        ("ssl_model", "facebook/wav2vec2-base"),
    ],
)
def test_refuses_to_resume_across_a_change_in_the_data_definition(field, value):
    config = TrainConfig()
    payload = resumable_payload(config)
    payload["train_config"][field] = value
    with pytest.raises(ValueError, match=field):
        validate_resume_payload(payload, config, "last.pt")


def test_allows_resuming_with_a_changed_schedule_or_budget():
    """epochs, lr and patience are operator decisions, not data definitions."""
    config = TrainConfig(epochs=40, lr=1e-4, patience=7)
    payload = resumable_payload(config)
    payload["train_config"].update({"epochs": 60, "lr": 5e-5, "patience": 10})
    validate_resume_payload(payload, config, "last.pt")


def test_tuple_and_list_class_weights_are_not_treated_as_drift():
    """asdict/torch.save round trips can hand a tuple field back as a list."""
    config = TrainConfig(class_weights=(0.1, 0.9))
    payload = resumable_payload(config)
    payload["train_config"]["class_weights"] = [0.1, 0.9]
    validate_resume_payload(payload, config, "last.pt")


def test_every_data_defining_field_is_actually_guarded():
    """A new TrainConfig field that changes the data must be added to RESUME_CRITICAL."""
    for field in ("augment", "augment_prob", "pool_size", "crop_seconds", "seed"):
        assert field in RESUME_CRITICAL


# -- the CLI guards -------------------------------------------------------------------


def test_resume_auto_points_at_last_not_best(train_cli, tmp_path):
    """best.pt is the best epoch; last.pt is where the run actually stopped."""
    (tmp_path / "last.pt").write_bytes(b"x")
    (tmp_path / "best.pt").write_bytes(b"x")
    assert train_cli.resolve_resume("auto", tmp_path) == tmp_path / "last.pt"


def test_resume_accepts_an_explicit_path(train_cli, tmp_path):
    target = tmp_path / "epoch7.pt"
    target.write_bytes(b"x")
    assert train_cli.resolve_resume(str(target), tmp_path) == target


def test_resume_on_a_missing_checkpoint_stops_instead_of_training_from_scratch(
    train_cli, tmp_path
):
    with pytest.raises(SystemExit, match="does not exist"):
        train_cli.resolve_resume("auto", tmp_path)


def test_no_resume_flag_means_a_fresh_run(train_cli, tmp_path):
    assert train_cli.resolve_resume(None, tmp_path) is None


def test_a_fresh_run_refuses_to_overwrite_an_existing_best(train_cli, tmp_path):
    (tmp_path / "best.pt").write_bytes(b"x")
    with pytest.raises(SystemExit, match="already exists"):
        train_cli.guard_existing_best(tmp_path, force=False)


def test_force_allows_overwriting_on_purpose(train_cli, tmp_path):
    (tmp_path / "best.pt").write_bytes(b"x")
    train_cli.guard_existing_best(tmp_path, force=True)


def test_an_empty_output_directory_needs_no_permission(train_cli, tmp_path):
    train_cli.guard_existing_best(tmp_path, force=False)


# -- the cosine schedule across a resume ----------------------------------------------
#
# T_max and the base learning rate live inside the restored scheduler state, so a resumed
# run would accept --epochs and --lr, print them, and then ignore them. These pin the
# closed form that re-anchors the schedule instead.


def test_cosine_starts_at_base_lr_and_ends_at_eta_min():
    from kavach.training.loop import cosine_lr

    assert cosine_lr(1e-4, 1e-6, epoch=0, t_max=40) == pytest.approx(1e-4)
    assert cosine_lr(1e-4, 1e-6, epoch=40, t_max=40) == pytest.approx(1e-6)


def test_cosine_is_halfway_at_the_midpoint():
    from kavach.training.loop import cosine_lr

    assert cosine_lr(1e-4, 0.0, epoch=20, t_max=40) == pytest.approx(5e-5)


def test_cosine_decreases_monotonically():
    from kavach.training.loop import cosine_lr

    values = [cosine_lr(1e-4, 1e-6, epoch=e, t_max=40) for e in range(41)]
    assert all(a > b for a, b in pairwise(values))


def test_extending_a_finished_schedule_lifts_the_rate_off_eta_min():
    """The RUN 3 failure: epochs=1 finished the cosine, so epoch 1 trained at eta_min."""
    from kavach.training.loop import cosine_lr

    stuck = cosine_lr(1e-4, 1e-6, epoch=1, t_max=1)
    reanchored = cosine_lr(1e-4, 1e-6, epoch=1, t_max=2)
    assert stuck == pytest.approx(1e-6)
    assert reanchored > stuck * 10


def test_cosine_never_runs_past_its_horizon():
    """Asked for an epoch beyond T_max, clamp rather than curve back upward."""
    from kavach.training.loop import cosine_lr

    assert cosine_lr(1e-4, 1e-6, epoch=99, t_max=40) == pytest.approx(1e-6)
    assert cosine_lr(1e-4, 1e-6, epoch=-3, t_max=40) == pytest.approx(1e-4)


def test_cosine_handles_a_degenerate_horizon():
    from kavach.training.loop import cosine_lr

    assert cosine_lr(1e-4, 1e-6, epoch=0, t_max=0) == pytest.approx(1e-6)
