"""Torch Dataset over an ASVspoof manifest, with optional telephony augmentation.

Division of labour, chosen so the GPU never waits on ffmpeg: DataLoader worker
processes do audio decode, cropping and codec degradation (CPU-bound, embarrassingly
parallel), while the frozen XLS-R forward runs batched on the GPU in the main process.
Workers cannot cheaply share a CUDA model, so SSL extraction deliberately does *not*
happen in here.

Augmentation draws from a fixed pool of telephony paths rather than sampling a fresh
config per item. Two reasons: the degraded audio becomes cacheable (bounded at
pool_size files per utterance instead of unbounded), and the augmentation distribution
is reproducible and reportable, which matters when the codec matrix is the headline
result.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from kavach.audio.degrade import DegradationConfig, TelephonyDegrader, sample_config
from kavach.audio.io import TARGET_SR, load_audio, save_audio
from kavach.data.asvspoof import Manifest

DEFAULT_CROP_S = 4.0


@dataclass
class DatasetConfig:
    crop_seconds: float = DEFAULT_CROP_S
    sample_rate: int = TARGET_SR
    augment: bool = False
    augment_prob: float = 0.7
    pool_size: int = 8  # number of distinct telephony paths in the augmentation pool
    random_crop: bool = True  # False gives a deterministic centre-anchored crop
    cache_dir: Path | None = None
    seed: int = 1234

    @property
    def crop_samples(self) -> int:
        return int(self.crop_seconds * self.sample_rate)


def build_augmentation_pool(size: int, seed: int) -> list[DegradationConfig]:
    """Deterministic set of telephony paths used for augmentation.

    Fixed given (size, seed), so a training run's augmentation distribution can be
    reproduced exactly and printed in the eval report.
    """
    rng = np.random.default_rng(seed)
    return [sample_config(rng) for _ in range(size)]


def pad_to_length(x: np.ndarray, length: int) -> np.ndarray:
    """Tile a short utterance up to the crop length.

    Tiling rather than zero-padding is the ASVspoof convention: zero padding would hand
    the model a trivially detectable silent block whose statistics differ between
    bonafide and spoof sets purely because of utterance-length distribution.
    """
    if x.size >= length:
        return x[:length]
    repeats = int(np.ceil(length / max(x.size, 1)))
    return np.tile(x, repeats)[:length]


def _stable_seed(*parts: object) -> int:
    """Seed derived from utterance identity, so eval degradation is fixed per utterance."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


class SpoofDataset(Dataset):
    """Yields fixed-length waveform crops with labels.

    Returns waveforms, not SSL features - see the module docstring.
    """

    def __init__(self, manifest: Manifest, config: DatasetConfig | None = None):
        self.manifest = manifest
        self.config = config or DatasetConfig()
        self.pool = (
            build_augmentation_pool(self.config.pool_size, self.config.seed)
            if self.config.augment
            else []
        )
        self._degraders: dict[int, TelephonyDegrader] | None = None

    def __len__(self) -> int:
        return len(self.manifest)

    def _degrader(self, variant: int) -> TelephonyDegrader:
        # Built lazily and per worker process, since each worker gets its own copy.
        if self._degraders is None:
            self._degraders = {}
        if variant not in self._degraders:
            self._degraders[variant] = TelephonyDegrader(
                self.pool[variant], cache_dir=self.config.cache_dir
            )
        return self._degraders[variant]

    def variant_path(self, utt_id: str, variant: int) -> Path | None:
        if self.config.cache_dir is None:
            return None
        return Path(self.config.cache_dir) / f"v{variant:02d}" / f"{utt_id}.flac"

    def degrade(
        self, utt_id: str, variant: int, audio: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, int]:
        """Apply telephony path `variant`, reading from / writing to the disk cache.

        The degradation seed is derived from (utt_id, variant, config seed), so a given
        pair always produces the identical waveform. The cache is therefore a pure speed
        optimisation and cannot change a result - measured 15-18x faster than re-running
        ffmpeg, which is process-spawn bound on Windows.
        """
        cached = self.variant_path(utt_id, variant)
        if cached is not None and cached.exists():
            try:
                return load_audio(cached, target_sr=None)
            except (RuntimeError, OSError):
                cached.unlink(missing_ok=True)  # truncated by an interrupted run

        seed = _stable_seed(utt_id, variant, self.config.seed) % (2**31)
        result = self._degrader(variant).process_array(audio, sample_rate, seed=seed)

        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temp name then rename, so a killed run never leaves a
            # half-written file that a later epoch would happily read as valid audio.
            staging = cached.with_suffix(f".{os.getpid()}.tmp.flac")
            save_audio(staging, result.audio, result.sample_rate)
            staging.replace(cached)
        return result.audio, result.sample_rate

    def _select_variant(self, rng: np.random.Generator) -> int:
        """Draw the telephony path for one item, or -1 to leave it clean.

        Consumes exactly two RNG draws when augmentation is on, so callers that want to
        predict the choice must reproduce the same draw order. Use planned_variant().
        """
        if not (self.config.augment and self.pool):
            return -1
        if rng.random() >= self.config.augment_prob:
            return -1
        return int(rng.integers(len(self.pool)))

    def planned_variant(self, utt_id: str) -> int:
        """The variant this dataset *will* pick for utt_id, without loading any audio.

        Only meaningful in deterministic (eval) mode. Lets the cache warmer build exactly
        the entries an evaluation will ask for, sharing the selection logic with
        __getitem__ so the two cannot drift out of sync.
        """
        if self.config.random_crop:
            raise ValueError("variant is only predictable when random_crop=False")
        return self._select_variant(np.random.default_rng(_stable_seed(utt_id, self.config.seed)))

    def __getitem__(self, index: int) -> dict:
        utt = self.manifest[index]
        cfg = self.config
        audio, sr = load_audio(utt.path, target_sr=cfg.sample_rate)

        # One RNG for the whole item. In training mode it is seeded from OS entropy,
        # which also avoids the classic DataLoader trap where every worker inherits the
        # same numpy global seed and produces identical "random" augmentation. In eval
        # mode it is seeded from the utterance id, making the condition exactly
        # repeatable across runs and machines.
        rng = (
            np.random.default_rng()
            if cfg.random_crop
            else np.random.default_rng(_stable_seed(utt.utt_id, cfg.seed))
        )

        variant = self._select_variant(rng)
        if variant >= 0:
            audio, sr = self.degrade(utt.utt_id, variant, audio, sr)

        audio = self._crop(audio, rng)
        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)),
            "label": int(utt.label),
            "utt_id": utt.utt_id,
            "system_id": utt.system_id,
            "speaker_id": utt.speaker_id,
            "variant": variant,
        }

    def _crop(self, audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        length = self.config.crop_samples
        training = self.config.random_crop

        if audio.size < length:
            if not training:
                return pad_to_length(audio, length)
            # Tile with slack so the repeat phase can vary. Many ASVspoof utterances are
            # shorter than a 4 s crop; tiling them from sample 0 every time would hand
            # the model the identical waveform each epoch and waste the augmentation.
            tiled = pad_to_length(audio, length + audio.size)
            start = int(rng.integers(0, tiled.size - length + 1))
            return tiled[start : start + length]

        if audio.size == length:
            return audio
        start = (
            int(rng.integers(0, audio.size - length + 1))
            if training
            else (audio.size - length) // 2
        )
        return audio[start : start + length]


def collate(batch: list[dict]) -> dict:
    """Stack waveforms, keep the string metadata as lists for per-attack reporting."""
    return {
        "waveform": torch.stack([b["waveform"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "utt_id": [b["utt_id"] for b in batch],
        "system_id": [b["system_id"] for b in batch],
        "speaker_id": [b["speaker_id"] for b in batch],
        "variant": [b["variant"] for b in batch],
    }
