#!/usr/bin/env python3
"""Measure the training pipeline's throughput so the caching strategy is a decision, not a guess.

Three questions:
  1. How fast can workers produce clean crops?
  2. How much does on-the-fly ffmpeg codec degradation cost?
  3. How fast is the frozen XLS-R forward on this GPU, and what does it cost in VRAM?

If (1)+(2) exceeds (3), CPU augmentation is free and no audio cache is needed. If it
does not, we must cache degraded audio or precompute embeddings.

    uv run python scripts/benchmark_pipeline.py --batches 30
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.data.asvspoof import Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset, collate
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.utils.paths import data_dir, load_dotenv


def time_loader(dataset: SpoofDataset, batch_size: int, workers: int, batches: int) -> float:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate,
        persistent_workers=workers > 0,
        drop_last=True,
    )
    iterator = iter(loader)
    next(iterator)  # discard the first batch: worker startup, not steady state

    started = time.perf_counter()
    seen = 0
    for _ in range(batches):
        batch = next(iterator)
        seen += batch["waveform"].size(0)
    elapsed = time.perf_counter() - started
    del iterator, loader
    return seen / elapsed


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()

    path = (
        Path(args.manifest)
        if args.manifest
        else (data_dir() / "processed" / "asvspoof2019" / "manifest.csv")
    )
    train = Manifest.load(path).for_split("train")
    print(f"manifest : {path}  ({len(train)} train utterances)")
    print(f"batch    : {args.batch_size}   workers: {args.workers}   batches: {args.batches}\n")

    print("[1] data loading, clean (no codec)")
    clean = time_loader(
        SpoofDataset(train, DatasetConfig(augment=False)),
        args.batch_size,
        args.workers,
        args.batches,
    )
    print(f"    {clean:8.1f} utt/s\n")

    print("[2] data loading, codec augmentation p=0.7 on the fly")
    augmented = time_loader(
        SpoofDataset(train, DatasetConfig(augment=True, augment_prob=0.7)),
        args.batch_size,
        args.workers,
        args.batches,
    )
    print(f"    {augmented:8.1f} utt/s   ({clean / max(augmented, 1e-9):.1f}x slower than clean)\n")

    print("[3] frozen XLS-R forward on GPU")
    torch.cuda.reset_peak_memory_stats()
    extractor = FrozenSslExtractor(SslConfig())
    load_vram = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"    model loaded: hidden={extractor.hidden_size}, layers={extractor.num_layers}, "
        f"{load_vram:.2f} GB VRAM"
    )

    waveform = torch.randn(args.batch_size, 64000)
    for _ in range(3):
        extractor(waveform)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    for _ in range(args.batches):
        features = extractor(waveform)
    torch.cuda.synchronize()
    ssl_rate = (args.batches * args.batch_size) / (time.perf_counter() - started)
    peak_vram = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"    {ssl_rate:8.1f} utt/s   features {tuple(features.shape)}   "
        f"peak {peak_vram:.2f} GB VRAM\n"
    )

    print("=" * 66)
    bottleneck = "CPU data loading" if augmented < ssl_rate else "GPU SSL forward"
    epoch_s = len(train) / min(augmented, ssl_rate)
    print(f"bottleneck        : {bottleneck}")
    print(f"augmented epoch   : {epoch_s:.0f} s ({epoch_s / 60:.1f} min) over {len(train)} utts")
    print(f"headroom          : CPU {augmented:.0f} vs GPU {ssl_rate:.0f} utt/s")
    if augmented >= ssl_rate:
        print("verdict           : on-the-fly codec augmentation is free. No audio cache needed.")
    else:
        print("verdict           : ffmpeg is the bottleneck. Cache degraded audio on disk.")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
