#!/usr/bin/env python3
"""Extract the ASVspoof 2019 LA parquet mirror into flac files plus a manifest.

    uv run python scripts/prepare_asvspoof.py --splits validation
    uv run python scripts/prepare_asvspoof.py            # all three splits

The parquet holds the original FLAC bytes, so they are written straight through with no
re-encode. That matters: any lossy round-trip here would stamp its own codec artifacts
onto the data and quietly contaminate every result that follows.

Ends with an integrity report. Read it. Speaker leakage between train and eval is the
usual cause of implausibly good ASVspoof numbers.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd

from kavach.data.asvspoof import (
    EXPECTED_COUNTS,
    MANIFEST_COLUMNS,
    Manifest,
    check_integrity,
)
from kavach.utils.paths import data_dir, load_dotenv

SPLITS = ("train", "validation", "test")


def parquet_path(raw_dir: Path, split: str) -> Path:
    matches = sorted(raw_dir.glob(f"data/{split}-*.parquet"))
    if not matches:
        raise FileNotFoundError(f"no parquet for split {split!r} under {raw_dir / 'data'}")
    return matches[0]


def extract_split(src: Path, out_root: Path, split: str, overwrite: bool) -> list[dict]:
    """Write every utterance of one split to disk and return its manifest rows."""
    audio_dir = out_root / "audio" / split
    audio_dir.mkdir(parents=True, exist_ok=True)

    reader = pq.ParquetFile(src)
    total = reader.metadata.num_rows
    rows: list[dict] = []
    written = skipped = 0
    started = time.time()

    for batch in reader.iter_batches(batch_size=512):
        for record in batch.to_pylist():
            utt_id = str(record["audio_file_name"])
            dest = audio_dir / f"{utt_id}.flac"
            payload = record["audio"]["bytes"]

            if dest.exists() and not overwrite:
                skipped += 1
            else:
                dest.write_bytes(payload)
                written += 1

            info = sf.info(io.BytesIO(payload))
            if info.samplerate != 16000 or info.channels != 1:
                raise ValueError(
                    f"{utt_id}: expected 16 kHz mono, got {info.samplerate} Hz "
                    f"{info.channels}ch - the mirror is not what we think it is"
                )

            # parquet `key`: 0 = bonafide, 1 = spoof. Kavach uses the opposite so that
            # a higher score always means more bonafide. Flip exactly once, here.
            rows.append(
                {
                    "utt_id": utt_id,
                    "speaker_id": str(record["speaker_id"]),
                    "system_id": str(record["system_id"]),
                    "label": 1 if int(record["key"]) == 0 else 0,
                    "split": split,
                    "path": str(dest),
                    "duration_s": round(float(info.duration), 4),
                }
            )

        done = len(rows)
        if done % 5120 == 0 or done == total:
            elapsed = time.time() - started
            rate = done / max(elapsed, 1e-6)
            print(
                f"  {split}: {done:>6}/{total} ({done / total:5.1%})  "
                f"{rate:6.0f} utt/s  eta {(total - done) / max(rate, 1e-6):4.0f}s",
                flush=True,
            )

    print(
        f"  {split}: {len(rows)} utterances  ({written} written, {skipped} already present)"
        f"  in {time.time() - started:.0f}s"
    )
    return rows


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Prepare ASVspoof 2019 LA")
    parser.add_argument("--raw-dir", default=None, help="dir holding data/*.parquet")
    parser.add_argument("--out-dir", default=None, help="output root")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--overwrite", action="store_true", help="rewrite existing flac files")
    parser.add_argument(
        "--no-strict-counts",
        action="store_true",
        help="do not fail when a split has fewer utterances than the official count",
    )
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else data_dir() / "raw" / "asvspoof2019_hf"
    out_root = Path(args.out_dir) if args.out_dir else data_dir() / "processed" / "asvspoof2019"
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"source : {raw_dir}")
    print(f"output : {out_root}")
    print(f"splits : {', '.join(args.splits)}\n")

    all_rows: list[dict] = []
    for split in args.splits:
        src = parquet_path(raw_dir, split)
        all_rows.extend(extract_split(src, out_root, split, args.overwrite))

    manifest_path = out_root / "manifest.csv"
    frame = pd.DataFrame(all_rows, columns=MANIFEST_COLUMNS)

    # Merge with any previously prepared splits so partial runs accumulate.
    if manifest_path.exists() and set(args.splits) != set(SPLITS):
        existing = pd.read_csv(manifest_path)
        existing = existing[~existing["split"].isin(args.splits)]
        frame = pd.concat([existing, frame], ignore_index=True)

    manifest = Manifest(frame)
    manifest.save(manifest_path)
    print(f"\nmanifest: {manifest_path}  ({len(manifest)} rows)\n")

    partial = set(args.splits) != set(SPLITS)
    report = check_integrity(manifest, strict_counts=not (args.no_strict_counts or partial))
    print(report.render())

    if partial:
        pending = [s for s in SPLITS if s not in args.splits]
        print(
            f"\n  (partial run - still to prepare: {', '.join(pending)};"
            f" expected {sum(EXPECTED_COUNTS[s] for s in pending)} more utterances)"
        )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
