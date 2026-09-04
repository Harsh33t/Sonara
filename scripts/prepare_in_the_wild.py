#!/usr/bin/env python3
"""Prepare the In-the-Wild deepfake corpus into a Kavach manifest.

    uv run python scripts/prepare_in_the_wild.py           # download, extract, manifest
    uv run python scripts/prepare_in_the_wild.py --limit 200   # smoke test the pipeline

Why this corpus: everything measured so far is ASVspoof 2019 LA. Same recording setup,
same 19 attack systems, same studio conditions. A detector can look excellent on it and
still be useless on a real call, and no claim about real calls is defensible until a
corpus we never trained on is scored. In-the-Wild is real and messy - 58 celebrities and
politicians, audio scraped from public videos - which is exactly the point.

Two things about it that shape how the result must be read:

1. **The audio is already lossy.** It came off the internet, so it carries whatever
   compression YouTube and friends applied. Unlike ASVspoof this is *not* pristine studio
   audio, and its "clean" condition is not comparable to ASVspoof's clean condition. Our
   telephony degradation is applied on top, which is realistic - a real call is source
   audio then a phone - but do not read the two corpora's clean columns against each
   other.
2. **The spoof system is unknown.** The corpus does not say which synthesiser made each
   fake, so there is no per-attack breakdown. system_id is a flat "itw_spoof" rather than
   a fabricated A-code; A07-A19 mean something specific in ASVspoof and reusing them here
   would corrupt the per-attack table.

Writes its own manifest at data/processed/in_the_wild/manifest.csv. Deliberately NOT
merged into the ASVspoof manifest: both would claim split "test" and every later
for_split("test") would silently score a blend of two corpora.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import zipfile
from pathlib import Path

import soundfile as sf

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd

from kavach.data.asvspoof import BONAFIDE_SYSTEM, MANIFEST_COLUMNS, Manifest
from kavach.utils.paths import data_dir, load_dotenv

HF_REPO = "mueller91/In-The-Wild"
HF_FILE = "release_in_the_wild.zip"

# Published composition (Muller et al. 2022, "Does Audio Deepfake Detection Generalize?").
# Used as a hard completeness check - a truncated archive must not pass silently.
EXPECTED_UTTERANCES = 31_779
EXPECTED_HOURS = 37.9

# The corpus does not identify the synthesiser behind each fake. Flat label, never an
# ASVspoof A-code.
SPOOF_SYSTEM = "itw_spoof"


def download(raw_dir: Path) -> Path:
    """Fetch the release archive, resuming if a previous attempt was interrupted."""
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading {HF_REPO}/{HF_FILE} (~7.6 GB, resumes if interrupted)")
    path = Path(
        hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset", local_dir=str(raw_dir))
    )
    print(f"  archive: {path}  ({path.stat().st_size / 1024**3:.2f} GB)")
    return path


def extract(archive: Path, out_root: Path, overwrite: bool) -> Path:
    """Unpack the archive, flattening whatever top-level directory it carries.

    Audio is copied byte-for-byte. Re-encoding here would stamp our own codec artifacts
    onto a corpus whose entire purpose is measuring codec robustness.
    """
    audio_dir = out_root / "audio"
    meta_path = out_root / "meta.csv"
    if audio_dir.exists() and meta_path.exists() and not overwrite:
        n = sum(1 for _ in audio_dir.glob("*.wav"))
        print(f"  already extracted: {n} wav files in {audio_dir}")
        return meta_path

    audio_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    written = 0
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        for member in members:
            name = Path(member).name
            if name.lower().endswith(".wav"):
                dest = audio_dir / name
            elif name.lower().endswith(".csv"):
                dest = meta_path
            else:
                continue
            with zf.open(member) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
            written += 1
            if written % 2000 == 0:
                print(f"  extracted {written}/{len(members)}", flush=True)
    print(f"  extracted {written} files in {time.time() - started:.0f}s")

    if not meta_path.exists():
        raise SystemExit(f"no metadata csv found inside {archive}")
    return meta_path


def read_metadata(meta_path: Path) -> pd.DataFrame:
    """Load the corpus metadata, tolerating the column names it actually ships with."""
    frame = pd.read_csv(meta_path)
    lowered = {c.lower().strip(): c for c in frame.columns}

    def pick(*candidates: str) -> str:
        for candidate in candidates:
            if candidate in lowered:
                return lowered[candidate]
        raise SystemExit(
            f"{meta_path} has columns {list(frame.columns)}; expected one of {candidates}"
        )

    return frame.rename(
        columns={
            pick("file", "filename", "path"): "file",
            pick("speaker", "speaker_id", "name"): "speaker",
            pick("label", "class", "key"): "label",
        }
    )[["file", "speaker", "label"]]


def to_label(raw: str) -> int:
    """Corpus labels to Kavach's convention: 1 = bonafide, 0 = spoof.

    Kavach's polarity is fixed so that a higher score always means more bonafide, which is
    what the metrics and the AASIST logit ordering assume. Anything unrecognised raises
    rather than defaulting - a silent mislabel would invert the entire result.
    """
    text = str(raw).strip().lower().replace("_", "-").replace(" ", "-")
    if text in {"bona-fide", "bonafide", "real", "genuine"}:
        return 1
    if text in {"spoof", "fake", "deepfake"}:
        return 0
    raise SystemExit(f"unrecognised label {raw!r} - refusing to guess its polarity")


def build_rows(meta: pd.DataFrame, audio_dir: Path, limit: int | None) -> list[dict]:
    rows: list[dict] = []
    rates: dict[int, int] = {}
    channels: dict[int, int] = {}
    missing = 0
    records = meta.itertuples(index=False)
    total = len(meta) if limit is None else min(limit, len(meta))
    started = time.time()

    for record in records:
        if limit is not None and len(rows) >= limit:
            break
        path = audio_dir / Path(str(record.file)).name
        if not path.exists():
            missing += 1
            continue
        info = sf.info(path)
        rates[info.samplerate] = rates.get(info.samplerate, 0) + 1
        channels[info.channels] = channels.get(info.channels, 0) + 1
        rows.append(
            {
                "utt_id": path.stem,
                "speaker_id": str(record.speaker).strip(),
                "label": to_label(record.label),
                "split": "test",  # eval-only corpus; it has no train or dev partition
                "path": str(path),
                "duration_s": round(float(info.duration), 4),
            }
        )
        if len(rows) % 5000 == 0:
            rate = len(rows) / max(time.time() - started, 1e-6)
            print(f"  {len(rows)}/{total}  {rate:.0f} utt/s", flush=True)

    for row in rows:
        row["system_id"] = BONAFIDE_SYSTEM if row["label"] == 1 else SPOOF_SYSTEM

    if missing:
        print(f"  WARNING: {missing} files listed in metadata were not found on disk")
    print(f"  sample rates: {dict(sorted(rates.items()))}")
    print(f"  channels    : {dict(sorted(channels.items()))}")
    return rows


def report(manifest: Manifest, strict: bool) -> list[str]:
    """Integrity report. Checks what could quietly invalidate a cross-dataset claim."""
    problems: list[str] = []
    counts = manifest.label_counts()
    hours = manifest.total_hours()
    print("\n=== In-the-Wild integrity ===")
    print(f"utterances : {len(manifest)}")
    print(f"labels     : {counts['bonafide']} bonafide / {counts['spoof']} spoof")
    print(f"speakers   : {len(manifest.speakers)}")
    print(f"duration   : {hours:.1f} h")
    print(f"systems    : {sorted(manifest.systems)}")

    if counts["bonafide"] == 0 or counts["spoof"] == 0:
        problems.append("one class is empty - EER is undefined")
    if strict and len(manifest) != EXPECTED_UTTERANCES:
        problems.append(
            f"{len(manifest)} utterances, expected {EXPECTED_UTTERANCES} - the archive "
            "may be incomplete"
        )
    if strict and abs(hours - EXPECTED_HOURS) > 2.0:
        problems.append(f"{hours:.1f} h, expected about {EXPECTED_HOURS} h")

    # An ASVspoof A-code here would corrupt the per-attack table, which is keyed on them.
    stray = {s for s in manifest.systems if s.startswith("A") and s[1:].isdigit()}
    if stray:
        problems.append(f"ASVspoof-style system ids {sorted(stray)} must not appear here")

    return problems


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Prepare the In-the-Wild corpus")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--limit", type=int, default=None, help="subsample, for a smoke test")
    parser.add_argument("--overwrite", action="store_true", help="re-extract the archive")
    parser.add_argument("--skip-download", action="store_true", help="archive already present")
    parser.add_argument("--no-strict-counts", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else data_dir() / "raw" / "in_the_wild"
    out_root = Path(args.out_dir) if args.out_dir else data_dir() / "processed" / "in_the_wild"
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"source : {raw_dir}")
    print(f"output : {out_root}\n")

    archive = raw_dir / HF_FILE
    if not args.skip_download and not archive.exists():
        archive = download(raw_dir)
    if not archive.exists():
        raise SystemExit(f"archive not found: {archive}")

    meta_path = extract(archive, out_root, args.overwrite)
    meta = read_metadata(meta_path)
    print(f"  metadata: {len(meta)} rows")

    rows = build_rows(meta, out_root / "audio", args.limit)
    if not rows:
        raise SystemExit("no utterances built - check the archive contents")

    frame = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest = Manifest(frame)
    manifest_path = manifest.save(out_root / "manifest.csv")

    problems = report(manifest, strict=not args.no_strict_counts and args.limit is None)
    print(f"\nmanifest: {manifest_path}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nno problems found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
