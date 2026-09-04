#!/usr/bin/env python3
"""Pre-compute the degraded-audio cache in parallel.

Codec degradation is ffmpeg-subprocess bound (measured 15-18x slower than clean loading,
and it scales sublinearly with workers because Windows process creation is the cost).
Warming the cache up front turns every later epoch into a plain disk read.

    uv run python scripts/warm_cache.py --split train --limit 200   # measure first
    uv run python scripts/warm_cache.py --split train

Safe to interrupt and resume: existing entries are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.audio.io import TARGET_SR, load_audio
from kavach.data.asvspoof import Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset
from kavach.utils.paths import cache_dir, data_dir, load_dotenv

_WORKER: dict[str, object] = {}


def _init_worker(manifest_path: str, cache_path: str, pool_size: int, seed: int) -> None:
    manifest = Manifest.load(manifest_path)
    config = DatasetConfig(augment=True, pool_size=pool_size, seed=seed, cache_dir=Path(cache_path))
    _WORKER["dataset"] = SpoofDataset(manifest, config)


def _warm_one(job: tuple[str, str, list[int]]) -> tuple[int, int]:
    """Warm every requested variant of one utterance. Returns (built, skipped)."""
    utt_id, path, variants = job
    dataset: SpoofDataset = _WORKER["dataset"]  # type: ignore[assignment]

    pending = [v for v in variants if not (p := dataset.variant_path(utt_id, v)) or not p.exists()]
    if not pending:
        return 0, len(variants)

    audio, sr = load_audio(path, target_sr=TARGET_SR)
    for variant in pending:
        dataset.degrade(utt_id, variant, audio, sr)
    return len(pending), len(variants) - len(pending)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"])
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="only this many utterances")
    parser.add_argument("--variants", type=int, nargs="+", default=None)
    parser.add_argument(
        "--match-eval",
        action="store_true",
        help="build only the single variant the 'codec' eval condition will request per "
        "utterance, instead of the whole pool (8x less work)",
    )
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else (data_dir() / "processed" / "asvspoof2019" / "manifest.csv")
    )
    cache_path = Path(args.cache_dir) if args.cache_dir else cache_dir() / "degraded"
    cache_path.mkdir(parents=True, exist_ok=True)

    split = Manifest.load(manifest_path).for_split(args.split)
    variants = args.variants if args.variants is not None else list(range(args.pool_size))

    # Also the authority on where a cached entry lives, so the size report below cannot
    # drift from the layout the dataset actually writes.
    resolver = SpoofDataset(
        split,
        DatasetConfig(
            augment=True,
            augment_prob=1.0,
            random_crop=False,
            pool_size=args.pool_size,
            seed=args.seed,
            cache_dir=cache_path,
        ),
    )

    if args.match_eval:
        # Ask the eval-mode dataset which single path each utterance will take, so we
        # build exactly what the 'codec' condition needs and nothing more.
        jobs = [(u.utt_id, str(u.path), [resolver.planned_variant(u.utt_id)]) for u in split]
        n_entries = len(jobs)
        spread = sorted({v[0] for _, _, v in jobs})
        label = f"1 eval variant each (pool coverage: {spread})"
    else:
        jobs = [(u.utt_id, str(u.path), variants) for u in split]
        n_entries = len(jobs) * len(variants)
        label = f"{len(variants)} variants each"

    if args.limit:
        jobs = jobs[: args.limit]
        n_entries = sum(len(v) for _, _, v in jobs)

    # Entries actually built per utterance. In --match-eval mode this is 1, not the pool
    # size, and reporting len(variants) there overstated the rate eightfold.
    per_utt = n_entries / max(len(jobs), 1)

    print(f"split    : {args.split}  ({len(jobs)} utterances, {label} = {n_entries} entries)")
    print(f"cache    : {cache_path}")
    print(f"workers  : {args.workers}\n")

    built = skipped = done = 0
    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(manifest_path), str(cache_path), args.pool_size, args.seed),
    ) as pool:
        futures = [pool.submit(_warm_one, job) for job in jobs]
        for future in as_completed(futures):
            b, s = future.result()
            built += b
            skipped += s
            done += 1
            if done % 500 == 0 or done == len(jobs):
                elapsed = time.perf_counter() - started
                rate = done / max(elapsed, 1e-9)
                print(
                    f"  {done:>6}/{len(jobs)} utts  {built:>7} built  {skipped:>7} cached  "
                    f"{rate * per_utt:6.0f} entries/s  "
                    f"eta {(len(jobs) - done) / max(rate, 1e-9):5.0f}s",
                    flush=True,
                )

    elapsed = time.perf_counter() - started
    total_bytes = sum(f.stat().st_size for f in cache_path.rglob("*.flac"))
    print(f"\nbuilt {built} entries in {elapsed:.0f}s ({built / max(elapsed, 1e-9):.0f}/s)")
    print(
        f"cache size: {total_bytes / 1024**3:.2f} GB over "
        f"{sum(1 for _ in cache_path.rglob('*.flac'))} files"
    )
    if args.limit:
        # Measure only the entries this run was responsible for. total_bytes covers the
        # whole directory, so dividing it by a --limit sample would extrapolate an
        # already-warm cache into a wildly wrong figure.
        sampled = [
            path.stat().st_size
            for utt_id, _, variants in jobs
            for variant in variants
            if (path := resolver.variant_path(utt_id, variant)) and path.exists()
        ]
        if sampled:
            per_entry = sum(sampled) / len(sampled)
            full = per_entry * len(split) * per_utt
            print(
                f"[ESTIMATED] full {args.split} split would be {full / 1024**3:.1f} GB "
                f"and take {elapsed / max(len(jobs), 1) * len(split) / 60:.0f} min "
                f"(from {len(sampled)} sampled entries)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
