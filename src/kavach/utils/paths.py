"""Project path resolution.

Every path in Kavach resolves through here so that caches and datasets stay on the
project drive. C: has ~24 GB free, which is not enough for ASVspoof LA plus the
torch/HuggingFace caches, so nothing is allowed to default into a user home directory.
"""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Repo root, from KAVACH_ROOT if set, else inferred from this file's location."""
    env = os.environ.get("KAVACH_ROOT")
    if env:
        return Path(env).resolve()
    # src/kavach/utils/paths.py -> up 4 levels
    return Path(__file__).resolve().parents[3]


def _sub(env_var: str, default_rel: str) -> Path:
    env = os.environ.get(env_var)
    return Path(env).resolve() if env else (project_root() / default_rel)


def data_dir() -> Path:
    return _sub("KAVACH_DATA_DIR", "data")


def models_dir() -> Path:
    return _sub("KAVACH_MODELS_DIR", "models_store")


def cache_dir() -> Path:
    return _sub("KAVACH_CACHE_DIR", "data/cache")


def raw_dir() -> Path:
    return data_dir() / "raw"


def samples_dir() -> Path:
    return data_dir() / "samples"


def ensure_dirs() -> list[Path]:
    """Create the standard directory set. Returns the paths that now exist."""
    paths = [data_dir(), models_dir(), cache_dir(), raw_dir(), samples_dir()]
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
    return paths


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Minimal .env loader. No dependency, no surprises. Does not overwrite real env vars."""
    env_path = path or (project_root() / ".env")
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if not value:
            continue
        loaded[key] = value
        os.environ.setdefault(key, value)
    return loaded


def resolve_device(requested: str | None = None) -> str:
    """The best device actually present, so the same code runs on the 4070 and on a Mac.

    Training happens on CUDA and every default in this repo said so literally, which meant
    a checkpoint could not even be *loaded* on a machine without an NVIDIA card:
    `torch.load(map_location="cuda")` raises before anything else gets a chance. The head
    is 430k parameters and the frozen front-end runs fine on CPU, so there is no reason
    inference should require the training hardware.

    Order is cuda, then Apple's mps, then cpu. `KAVACH_DEVICE` overrides, and an explicit
    argument overrides that - asking for something unavailable is answered with the best
    present device rather than an exception, because a slower answer beats no answer.
    """
    import os

    import torch

    # "auto" is the *absence* of a request, not a request. Treating it as one meant a
    # dataclass whose field defaults to "auto" silently outranked KAVACH_DEVICE.
    asked = requested if requested and requested.lower() != "auto" else None
    choice = (asked or os.environ.get("KAVACH_DEVICE") or "auto").lower()
    if choice != "auto":
        if choice.startswith("cuda") and torch.cuda.is_available():
            return choice
        if choice == "mps" and torch.backends.mps.is_available():
            return choice
        if choice == "cpu":
            return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
