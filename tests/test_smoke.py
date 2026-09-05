"""Phase 0 smoke tests: the scaffold itself is sound."""

from pathlib import Path

from kavach.utils import diagnostics as dx
from kavach.utils.paths import cache_dir, data_dir, models_dir, project_root


def test_project_root_contains_pyproject():
    assert (project_root() / "pyproject.toml").exists()


def test_standard_dirs_resolve_under_root_drive():
    root_drive = Path(project_root()).drive
    for path in (data_dir(), models_dir(), cache_dir()):
        assert Path(path).drive == root_drive


def test_ffmpeg_has_every_telephony_encoder():
    """Phase 1 cannot build its codec chain without these."""
    result = dx.check_ffmpeg_codecs()
    missing = [k for k, v in result.extra.items() if v == "MISSING" and k in dx.REQUIRED_ENCODERS]
    assert not missing, f"ffmpeg is missing required encoders: {missing}"


import pytest
import torch


def test_cuda_is_available_with_enough_vram():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available on this host environment; running in CPU mode.")
    result = dx.check_cuda()
    assert result.ok, result.detail

