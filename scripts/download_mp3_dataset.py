#!/usr/bin/env python3
"""Download and prepare real-world MP3 voices and synthetic MP3 clones for Kavach training.

Usage:
    # 1. Quick download / conversion of MP3 voice dataset for training:
    uv run python scripts/download_mp3_dataset.py --source all --limit 500

    # 2. Convert existing ASVspoof + generated clones into native multi-bitrate MP3s:
    uv run python scripts/download_mp3_dataset.py --source convert_existing --limit 1000

    # 3. Download In-the-Wild MP3/Web dataset:
    uv run python scripts/download_mp3_dataset.py --source in_the_wild --limit 500

Produces:
    data/processed/mp3_consumer/manifest.csv
    data/processed/mp3_consumer/audio/*.mp3
"""

from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.audio.codecs import ffmpeg_binary
from kavach.audio.io import TARGET_SR
from kavach.data.asvspoof import BONAFIDE_SYSTEM, MANIFEST_COLUMNS
from kavach.utils.paths import data_dir, load_dotenv, project_root

MP3_BITRATES = [32000, 48000, 64000, 96000, 128000, 192000, 320000]


def encode_to_mp3(src_path: str | Path, dst_path: str | Path, bitrate: int = 128000) -> None:
    """Encode an audio file to MP3 with ffmpeg at the specified bitrate."""
    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_binary()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-c:a",
        "libmp3lame",
        "-b:a",
        str(bitrate),
        "-ar",
        str(TARGET_SR),
        "-ac",
        "1",
        str(dst_path),
    ]
    subprocess.run(cmd, check=True)


def _convert_worker(task: tuple) -> dict | None:
    r, bitrate, audio_out = task
    mp3_name = f"{r.utt_id}_{bitrate // 1000}k.mp3"
    mp3_path = audio_out / mp3_name

    src_file = Path(r.path)
    if not src_file.is_absolute():
        src_file = project_root() / src_file

    if not mp3_path.exists():
        if not src_file.exists():
            return None
        try:
            encode_to_mp3(src_file, mp3_path, bitrate=bitrate)
        except Exception:  # noqa: BLE001 - ffmpeg fails many ways; skip the clip
            return None

    return {
        "utt_id": Path(mp3_name).stem,
        "speaker_id": r.speaker_id,
        "system_id": r.system_id,
        "label": int(r.label),
        "split": r.split,
        "path": str(mp3_path.resolve()),
        "duration_s": float(r.duration_s),
    }


def prepare_from_existing(
    asv_manifest_path: Path,
    out_dir: Path,
    limit: int | None = None,
    max_workers: int = 8,
) -> list[dict]:
    """Encode existing corpus to native MP3 files across diverse bitrates in parallel."""
    print(f"[*] Reading manifest from {asv_manifest_path}...", flush=True)
    df = pd.read_csv(asv_manifest_path)
    audio_out = out_dir / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    if limit and limit < len(df):
        df = df.sample(n=limit, random_state=1234)

    rng = np.random.default_rng(1234)
    tasks = [(r, int(rng.choice(MP3_BITRATES)), audio_out) for r in df.itertuples()]

    total = len(tasks)
    print(f"[*] Converting {total} recordings to native MP3s ({max_workers} workers)...", flush=True)

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, res in enumerate(executor.map(_convert_worker, tasks), 1):
            if res:
                rows.append(res)
            if idx % 200 == 0 or idx == total:
                print(f"  progress: {idx}/{total} ({len(rows)} successful)", flush=True)

    return rows


def download_in_the_wild_subset(
    out_dir: Path,
    limit: int = 1000,
) -> list[dict]:
    """Download in-the-wild web voice MP3/WAV samples from Hugging Face."""
    print(f"[*] Fetching In-The-Wild web voice samples (limit={limit})...", flush=True)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub not installed; skipping In-The-Wild download.", flush=True)
        return []

    raw_dir = data_dir() / "raw" / "in_the_wild"
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "release_in_the_wild.zip"

    if not archive_path.exists():
        try:
            print("  downloading mueller91/In-The-Wild archive...", flush=True)
            archive_path = Path(
                hf_hub_download(
                    "mueller91/In-The-Wild",
                    "release_in_the_wild.zip",
                    repo_type="dataset",
                    local_dir=str(raw_dir),
                )
            )
        except Exception as e:  # noqa: BLE001 - network or auth; an absent corpus is a state
            print(f"Note: In-The-Wild download skipped or unavailable: {e}", flush=True)
            return []

    import zipfile

    audio_out = out_dir / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(42)

    with zipfile.ZipFile(archive_path) as zf:
        members = [
            m for m in zf.namelist() if m.lower().endswith(".wav") or m.lower().endswith(".mp3")
        ]
        rng.shuffle(members)
        if limit:
            members = members[:limit]

        meta_member = next((m for m in zf.namelist() if m.lower().endswith(".csv")), None)
        meta_dict = {}
        if meta_member:
            with zf.open(meta_member) as mf:
                df = pd.read_csv(mf)
                for _, r in df.iterrows():
                    meta_dict[Path(str(r.get("file", ""))).name] = (
                        r.get("speaker", "unknown"),
                        1 if str(r.get("label", "")).lower().startswith("bona") else 0,
                    )

        for idx, m in enumerate(members, 1):
            name = Path(m).name
            bitrate = int(rng.choice(MP3_BITRATES))
            mp3_name = f"itw_{Path(name).stem}_{bitrate // 1000}k.mp3"
            mp3_path = audio_out / mp3_name

            if not mp3_path.exists():
                temp_src = out_dir / f"tmp_{name}"
                with zf.open(m) as src, temp_src.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                encode_to_mp3(temp_src, mp3_path, bitrate=bitrate)
                if temp_src.exists():
                    temp_src.unlink()

            spk, lbl = meta_dict.get(name, ("itw_speaker", 0 if "spoof" in name.lower() else 1))
            split = rng.choice(["train", "validation", "test"], p=[0.7, 0.15, 0.15])

            try:
                info = sf.info(str(mp3_path))
                dur = round(float(info.duration), 4)
            except Exception:  # noqa: BLE001 - unreadable file; see the estimate below
                # [ESTIMATED] a placeholder duration, not a measurement. Rows carrying
                # it are the ones soundfile could not open, so the manifest states a
                # length nothing verified. Anything selecting crops by duration should
                # treat these rows as suspect.
                dur = 3.5

            rows.append(
                {
                    "utt_id": Path(mp3_name).stem,
                    "speaker_id": spk,
                    "system_id": BONAFIDE_SYSTEM if lbl == 1 else "itw_spoof",
                    "label": lbl,
                    "split": split,
                    "path": str(mp3_path.resolve()),
                    "duration_s": dur,
                }
            )

    return rows


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Prepare MP3 audio datasets for Kavach")
    parser.add_argument(
        "--source",
        choices=["all", "convert_existing", "in_the_wild"],
        default="all",
        help="Data sources to ingest",
    )
    parser.add_argument("--limit", type=int, default=1000, help="Max items per source")
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory for processed MP3 manifest (default: data/processed/mp3_consumer)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else (data_dir() / "processed" / "mp3_consumer")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []

    # 1. Existing base ASVspoof / modern recordings converted to native MP3
    if args.source in ("all", "convert_existing"):
        base_manifest = data_dir() / "processed" / "asvspoof2019" / "manifest.csv"
        if not base_manifest.exists():
            base_manifest = data_dir() / "processed" / "asvspoof2019_modern" / "manifest.csv"
        if base_manifest.exists():
            rows = prepare_from_existing(base_manifest, out_dir, limit=args.limit)
            all_rows.extend(rows)
        else:
            print(f"Note: base manifest {base_manifest} not found; skipping existing conversion.")

    # 2. In-The-Wild real MP3 web samples
    if args.source in ("all", "in_the_wild"):
        itw_rows = download_in_the_wild_subset(out_dir, limit=args.limit)
        all_rows.extend(itw_rows)

    if not all_rows:
        print("Error: No MP3 rows generated. Check your data paths or internet connection.")
        return 1

    df = pd.DataFrame(all_rows, columns=MANIFEST_COLUMNS).drop_duplicates(subset=["utt_id"])
    manifest_csv = out_dir / "manifest.csv"
    df.to_csv(manifest_csv, index=False)

    print("\n" + "=" * 60)
    print(f"SUCCESS: MP3 Manifest created at: {manifest_csv}")
    print(f"Total utterances: {len(df)}")
    print(f"Split distribution:\n{df['split'].value_counts().to_string()}")
    print(
        f"Label distribution:\n{df['label'].value_counts().rename({1: 'bonafide (real)', 0: 'spoof (ai)'}).to_string()}"
    )
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
