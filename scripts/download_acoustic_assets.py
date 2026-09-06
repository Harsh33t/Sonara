#!/usr/bin/env python3
"""Download and prepare Room Impulse Responses (RIRs) and MUSAN environmental noise for Kavach.

Usage:
    # 1. Generate immediate offline acoustic pack (synthetic RIRs + realistic procedural noises):
    uv run python scripts/download_acoustic_assets.py --mode offline-pack

    # 2. Download OpenSLR 28 RIRs & OpenSLR 17 MUSAN noise (requires network):
    uv run python scripts/download_acoustic_assets.py --mode download --assets all

Outputs:
    data/acoustic/rirs/*.wav
    data/acoustic/noise/**/*.wav
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.audio.impairments import generate_procedural_noise, generate_synthetic_rir
from kavach.audio.io import TARGET_SR
from kavach.utils.paths import data_dir, load_dotenv

OPENSLR_RIRS_URL = "https://www.openslr.org/resources/28/rirs_noises.tgz"
OPENSLR_MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"


def generate_offline_pack(target_dir: Path) -> None:
    """Generates an immediate offline suite of calibrated RIRs and environmental noise."""
    rir_dir = target_dir / "rirs"
    noise_dir = target_dir / "noise"
    rir_dir.mkdir(parents=True, exist_ok=True)
    noise_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    # 1. Calibrated Room Impulse Responses
    rirs = {
        "small_office": (0.22, 1.0),
        "cubicle_booth": (0.18, 1.2),
        "meeting_room": (0.38, 0.9),
        "conference_hall": (0.55, 0.8),
        "tiled_hallway": (0.70, 0.7),
        "living_room": (0.32, 1.0),
    }
    print(f"Generating {len(rirs)} offline room impulse responses in {rir_dir}...")
    for name, (rt60, direct_ratio) in rirs.items():
        rir = generate_synthetic_rir(TARGET_SR, rt60_s=rt60, direct_ratio=direct_ratio, rng=rng)
        out_path = rir_dir / f"{name}.wav"
        sf.write(str(out_path), rir, TARGET_SR)
        print(f"  [OK] {out_path.name} (RT60: {rt60}s)")

    # 2. Procedural Environmental Noise Tracks (10 seconds each)
    noise_types = {
        "call_center_babble": ("babble", 10.0),
        "scam_boiler_room": ("babble", 10.0),
        "busy_street_traffic": ("street", 10.0),
        "urban_road": ("street", 10.0),
        "office_hvac_hum": ("office", 10.0),
        "server_room_tone": ("office", 10.0),
    }
    print(f"Generating {len(noise_types)} environmental noise tracks in {noise_dir}...")
    for name, (ntype, duration_s) in noise_types.items():
        n_samples = int(duration_s * TARGET_SR)
        noise = generate_procedural_noise(n_samples, TARGET_SR, noise_type=ntype, rng=rng)
        out_path = noise_dir / f"{name}.wav"
        sf.write(str(out_path), noise, TARGET_SR)
        print(f"  [OK] {out_path.name} ({ntype}, {duration_s}s)")

    print("Offline acoustic asset pack generation complete!\n")


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"Already downloaded: {dest.name}")
        return
    print(f"Downloading {url} -> {dest}...")
    urllib.request.urlretrieve(url, dest)
    print("Done.")


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Download / prepare acoustic assets")
    parser.add_argument(
        "--mode",
        choices=["offline-pack", "download"],
        default="offline-pack",
        help="Generate local procedural pack or download OpenSLR archives",
    )
    parser.add_argument(
        "--assets",
        choices=["all", "rir", "musan"],
        default="all",
        help="Which asset archive to download when mode is 'download'",
    )
    args = parser.parse_args()

    acoustic_root = data_dir() / "acoustic"
    acoustic_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "offline-pack":
        generate_offline_pack(acoustic_root)
        return 0

    if args.assets in ("all", "rir"):
        tar_path = data_dir() / "raw" / "rirs_noises.tgz"
        try:
            download_file(OPENSLR_RIRS_URL, tar_path)
            print(f"Extracting {tar_path} into {acoustic_root / 'rirs'}...")
            with tarfile.open(tar_path, "r:*") as tar:
                tar.extractall(path=acoustic_root)
        except Exception as e:
            print(f"Network download of OpenSLR 28 failed: {e}")
            print("Falling back to offline procedural pack...")
            generate_offline_pack(acoustic_root)

    if args.assets in ("all", "musan"):
        musan_tar = data_dir() / "raw" / "musan.tar.gz"
        try:
            download_file(OPENSLR_MUSAN_URL, musan_tar)
            print(f"Extracting {musan_tar} into {acoustic_root / 'noise'}...")
            with tarfile.open(musan_tar, "r:*") as tar:
                tar.extractall(path=acoustic_root)
        except Exception as e:
            print(f"Network download of OpenSLR 17 failed: {e}")
            print("Falling back to offline procedural pack...")
            generate_offline_pack(acoustic_root)

    return 0


if __name__ == "__main__":
    sys.exit(main())
