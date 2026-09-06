#!/usr/bin/env python3
"""Phase 1 demo: push a wav through every telephony path and show what it did.

    uv run python scripts/demo_degrade.py                     # auto-pick a sample
    uv run python scripts/demo_degrade.py my.wav --all
    uv run python scripts/demo_degrade.py my.wav --preset mobile_amr_poor
    uv run python scripts/demo_degrade.py --fetch-sample      # grab a public speech clip

Writes before/after wavs plus a spectrogram sheet, and prints per-band suppression so
the effect is a measurement and not just a vibe.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.audio.degrade import (
    ALL_PRESETS,
    PRESET_FAMILIES,
    PRESETS,
    TelephonyDegrader,
    get_preset,
)
from kavach.audio.io import (
    TARGET_SR,
    TELEPHONY_CUTOFF_HZ,
    TELEPHONY_PASSBAND_HZ,
    load_audio,
    save_audio,
)
from kavach.utils.paths import load_dotenv, project_root, samples_dir

# A short read-speech clip from the VOiCES corpus (CC BY 4.0), mirrored by PyTorch for
# their tutorials. Used only so this demo has real speech to chew on; it is a stand-in
# until real enrollment recordings land, and it is not part of any train/eval split.
SAMPLE_URL = (
    "https://download.pytorch.org/torchaudio/tutorial-assets/"
    "Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"
)


def fetch_sample() -> Path:
    """Download a real speech clip into data/samples/. Requires network, once."""
    import urllib.request

    dest = samples_dir() / "voices_reference.wav"
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {SAMPLE_URL}")
    with urllib.request.urlopen(SAMPLE_URL, timeout=60) as response:
        dest.write_bytes(response.read())
    return dest


def pick_input(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise SystemExit(f"input not found: {path}")
        return path
    candidates = sorted(samples_dir().rglob("*.wav")) + sorted(samples_dir().rglob("*.flac"))
    if candidates:
        return candidates[0]
    print("no sample found in data/samples - fetching a public speech clip ...")
    return fetch_sample()


def spectrogram_sheet(panels: list[tuple[str, np.ndarray, int]], out_png: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal as sps

    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.1 * n), sharex=True, constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, (label, audio, sr) in zip(axes, panels):
        freqs, times, zxx = sps.stft(audio, fs=sr, nperseg=512, noverlap=384)
        mag_db = 20 * np.log10(np.abs(zxx) + 1e-10)
        ax.pcolormesh(times, freqs, mag_db, vmin=-100, vmax=-10, shading="gouraud", cmap="magma")
        ax.axhline(TELEPHONY_PASSBAND_HZ, color="#00e5ff", lw=0.8, ls="--", alpha=0.9)
        ax.axhline(TELEPHONY_CUTOFF_HZ, color="#ff2d55", lw=1.0, ls="-", alpha=0.9)
        ax.set_ylabel("Hz", fontsize=8)
        ax.set_ylim(0, sr / 2)
        ax.set_title(label, fontsize=9, loc="left")
        ax.tick_params(labelsize=7)

    axes[-1].set_xlabel("seconds", fontsize=8)
    fig.suptitle(
        f"{title}\ncyan dashed = 3.4 kHz passband edge    red = 4 kHz telephony ceiling",
        fontsize=10,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Telephony degradation demo")
    parser.add_argument("input", nargs="?", help="input wav/flac (default: first in data/samples)")
    parser.add_argument("--preset", choices=sorted(ALL_PRESETS), help="single preset to apply")
    parser.add_argument(
        "--family",
        choices=sorted(PRESET_FAMILIES),
        help="apply all presets in a family (e.g. acoustic_noisy, wideband, narrowband, all)",
    )
    parser.add_argument("--all", action="store_true", help="apply every preset in ALL_PRESETS")
    parser.add_argument("--outdir", default=None, help="output directory")
    parser.add_argument("--seed", type=int, default=1234, help="RNG seed (reproducible)")
    parser.add_argument(
        "--fetch-sample", action="store_true", help="download a speech clip and exit"
    )
    args = parser.parse_args()

    if args.fetch_sample:
        print(f"sample at: {fetch_sample()}")
        return 0

    src = pick_input(args.input)
    outdir = Path(args.outdir) if args.outdir else project_root() / "data" / "demo_degrade"
    outdir.mkdir(parents=True, exist_ok=True)

    if args.family:
        names = sorted(PRESET_FAMILIES[args.family])
    elif args.all:
        names = sorted(ALL_PRESETS)
    elif args.preset:
        names = [args.preset]
    else:
        names = sorted(PRESETS)
    audio, sr = load_audio(src, target_sr=TARGET_SR)

    print(f"input   : {src}")
    print(f"         {audio.size / sr:.2f} s @ {sr} Hz")
    print(f"outdir  : {outdir}")
    print()

    original = save_audio(outdir / "00_original.wav", audio, sr)
    panels: list[tuple[str, np.ndarray, int]] = [("original (16 kHz)", audio, sr)]

    header = (
        f"{'preset':<18}{'passband dB':>13}{'3.4-4k dB':>12}{'>4 kHz dB':>12}{'loss':>8}{'dur':>8}"
    )
    print(header)
    print("-" * len(header))

    for name in names:
        cfg = get_preset(name)
        result = TelephonyDegrader(cfg).process_array(audio, sr, seed=args.seed)
        save_audio(outdir / f"{name}.wav", result.audio, result.sample_rate)
        panels.append((f"{name} - {cfg.describe()}", result.audio, result.sample_rate))
        s = result.stats
        print(
            f"{name:<18}"
            f"{s['passband_suppression_db']:>13.1f}"
            f"{s['edge_suppression_db']:>12.1f}"
            f"{s['highband_suppression_db']:>12.1f}"
            f"{s['measured_loss_rate']:>8.1%}"
            f"{result.duration_s:>7.2f}s"
        )

    png = spectrogram_sheet(
        panels, outdir / "spectrograms.png", f"Kavach telephony chain - {src.name}"
    )
    print()
    print("suppression in dB; positive = energy removed. passband should stay near 0.")
    print()
    print(f"original    : {original}")
    print(f"spectrograms: {png}")
    print(f"degraded    : {len(names)} file(s) in {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
