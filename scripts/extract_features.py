#!/usr/bin/env python3
"""Extract secondary-signal features over a manifest, in parallel, to parquet.

    uv run python scripts/extract_features.py --condition clean --limit 800
    uv run python scripts/extract_features.py --condition codec_unseen --split test

Audio comes through SpoofDataset, so a given condition presents byte-identical waveforms
to the ones the artifact model was scored on - same deterministic 4 s centre crop, same
degradation seeded from the utterance id, same telephony pool. Phase 4 has to fuse these
features with that model's score per utterance, and it can only do that if both were
computed on the same audio.

Cost is dominated by pyin at ~600 ms per utterance; VAD adds ~30 ms. Measured about
45 min for the 71,237-utterance eval split on 16 workers.
"""

from __future__ import annotations

import os

# Before numpy or torch are imported anywhere: both read their thread-pool size at import
# time, and each of 16 worker processes otherwise spawns one thread per core. Setting this
# inside the worker initializer is too late - the libraries are already configured.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.data.asvspoof import Manifest
from kavach.data.dataset import DatasetConfig, SpoofDataset
from kavach.eval.matrix import CONDITIONS, condition_cache_dir
from kavach.signals.prosody import PROSODY_FEATURES, extract_prosody
from kavach.signals.silence import (
    MIN_SILENCE_SAMPLES,
    SILENCE_FEATURES,
    extract_silence_features,
)
from kavach.utils.paths import cache_dir, data_dir, load_dotenv

_WORKER: dict[str, object] = {}


def _init_worker(
    manifest_path: str, condition_name: str, cache_root: str | None, use_vad: bool
) -> None:
    """One dataset and one VAD per worker process. Built here, not per item.

    Thread pinning happens at module import (see the top of this file), which the spawned
    worker re-executes; torch also needs telling at runtime.
    """
    import torch

    torch.set_num_threads(1)

    condition = CONDITIONS[condition_name]
    _WORKER["dataset"] = SpoofDataset(
        Manifest.load(manifest_path),
        DatasetConfig(
            augment=condition.augment,
            augment_prob=condition.augment_prob,
            random_crop=False,
            cache_dir=condition_cache_dir(condition, Path(cache_root) if cache_root else None),
            seed=condition.pool_seed,
        ),
    )
    if use_vad:
        from kavach.audio.vad import SileroVAD

        _WORKER["vad"] = SileroVAD()


def _extract_one(index: int) -> dict | None:
    dataset: SpoofDataset = _WORKER["dataset"]  # type: ignore[assignment]
    try:
        item = dataset[index]
    except (RuntimeError, OSError, ValueError) as exc:  # a single unreadable file
        return {"utt_id": f"__failed_{index}", "error": str(exc)[:200]}

    audio = item["waveform"].numpy()
    sample_rate = dataset.config.sample_rate

    vad_result = None
    if _WORKER.get("vad") is not None:
        vad_result = _WORKER["vad"].segment(audio, sample_rate)  # type: ignore[union-attr]

    features = extract_prosody(audio, sample_rate, vad_result)

    # Silence forensics only where there is silence to analyse. `silence_available` is
    # recorded so the scorer can be evaluated on the subset where it can actually answer -
    # it must never become a model *feature*: on ASVspoof, availability alone separates
    # the classes at AUC 0.78 (bonafide 100% usable, spoof 45%) purely because of how the
    # corpus was assembled. On In-the-Wild the same quantity is 0.55, near chance.
    non_speech = vad_result.non_speech_audio(audio) if vad_result is not None else np.zeros(0)
    available = non_speech.size >= MIN_SILENCE_SAMPLES
    silence = (
        extract_silence_features(non_speech, sample_rate)
        if available
        else dict.fromkeys(SILENCE_FEATURES, float("nan"))
    )

    return {
        "utt_id": item["utt_id"],
        "speaker_id": item["speaker_id"],
        "system_id": item["system_id"],
        "label": int(item["label"]),
        "variant": int(item["variant"]),
        "silence_available": bool(available),
        "non_speech_seconds": float(non_speech.size / sample_rate),
        **features,
        **silence,
    }


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Extract prosody features")
    parser.add_argument("--condition", default="clean", choices=sorted(CONDITIONS))
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--corpus", default="asvspoof2019", help="names the output file")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="stratified subsample")
    parser.add_argument("--no-vad", action="store_true", help="skip pause features")
    args = parser.parse_args()

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else (data_dir() / "processed" / "asvspoof2019" / "manifest.csv")
    )
    manifest = Manifest.load(manifest_path).for_split(args.split)
    if args.limit:
        from kavach.training.loop import stratified_subset

        manifest = stratified_subset(manifest, args.limit, seed=0)

    cache_root = Path(args.cache_root) if args.cache_root else cache_dir()
    out_dir = Path(args.out).parent if args.out else data_dir() / "processed" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = (
        Path(args.out)
        if args.out
        else (out_dir / f"{args.corpus}_{args.split}_{args.condition}_signals.parquet")
    )

    # A subsample must never overwrite the full extraction it was sanity-checking.
    if args.limit and not args.out:
        out_path = out_path.with_name(out_path.stem + f"_limit{args.limit}.parquet")

    condition = CONDITIONS[args.condition]
    print(f"corpus    : {args.corpus}  split {args.split}  ({len(manifest)} utterances)")
    print(
        f"condition : {args.condition}  pool seed {condition.pool_seed}"
        f"{'  [HELD OUT]' if condition.is_held_out else ''}"
    )
    print(f"cache     : {condition_cache_dir(condition, cache_root) or '(none needed)'}")
    print(f"vad       : {'no - pause features will be zero' if args.no_vad else 'yes'}")
    print(f"output    : {out_path}\n")

    # Write the manifest the workers read, so a subsample is reproduced exactly.
    scratch = out_dir / f".{out_path.stem}.manifest.csv"
    manifest.save(scratch)

    rows: list[dict] = []
    failures: list[dict] = []
    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(scratch), args.condition, str(cache_root), not args.no_vad),
    ) as pool:
        futures = [pool.submit(_extract_one, i) for i in range(len(manifest))]
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            if row is None:
                continue
            (failures if "error" in row else rows).append(row)
            if done % 500 == 0 or done == len(futures):
                rate = done / max(time.perf_counter() - started, 1e-9)
                print(
                    f"  {done:>6}/{len(futures)}  {rate:5.1f} utt/s  "
                    f"eta {(len(futures) - done) / max(rate, 1e-9):5.0f}s",
                    flush=True,
                )

    scratch.unlink(missing_ok=True)
    if failures:
        print(f"\n{len(failures)} utterances failed; first: {failures[0]['error']}")

    frame = pd.DataFrame(rows)
    frame.to_parquet(out_path, index=False)
    elapsed = time.perf_counter() - started

    print(f"\n{len(frame)} rows in {elapsed:.0f}s -> {out_path}")
    print(
        f"labels: {int((frame.label == 1).sum())} bonafide / {int((frame.label == 0).sum())} spoof"
    )

    # Constant columns carry no information and would silently waste a model input.
    constant = [c for c in PROSODY_FEATURES if frame[c].nunique() <= 1]
    if constant:
        print(f"constant features (no signal): {constant}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
