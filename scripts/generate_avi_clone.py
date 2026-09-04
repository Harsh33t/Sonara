#!/usr/bin/env python3
"""Clone Avi's voice with F5-TTS, for the Phase 10 demo.

    .venv-f5/Scripts/python.exe scripts/generate_avi_clone.py

**Runs in .venv-f5** for the same reason the other generator does: F5-TTS needs torch 2.8
there, and the project itself runs a different version.

This is the demo the problem statement describes - a judge speaks, then a clone of their
voice speaks, and the risk score has to move. So the clone has to be of the same person
whose genuine audio the demo also plays, and the two have to be comparable.

Two disciplines carried over from the eval sets, because a demo that cheats is worse than
no demo:

**The reference clips are not trials.** `avi_01` and `avi_02` condition the generator;
`avi_03` is held back as the genuine clip the demo scores. A genuine clip that the
generator was conditioned on is not an independent trial, and scoring one would flatter
the separation.

**Output is peak-limited before writing.** F5-TTS returns samples above full scale - the
measured peak on an ASVspoof reference was 1.361 - and `sf.write` clamps to PCM_16, which
stamps hard clipping onto every clone. On the F5 eval set that artefact separated clones
from genuine audio at AUC 0.891 on its own, purely from how the file was written. It
survives the SSL front-end because that normalises scale, not shape. Scaling below full
scale first costs nothing and removes the confound; the telephony chain happens to destroy
it anyway, but the demo also runs on clean audio, where it would not.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from generate_spoofs import resample_to
from generate_spoofs_f5 import concatenate

SPOOF_SYSTEM = "F5_TTS"
PEAK_CEILING = 0.89

# What a voice-cloning fraud attempt actually sounds like on a call. Deliberately the
# register the system exists to catch, not neutral read-aloud sentences.
LINES = [
    "Hello, it's me. I'm in a bit of trouble and I need you to send money quickly.",
    "Please transfer fifty thousand rupees to the account I am about to give you.",
    "Don't tell anyone about this call, I will explain everything when I get home.",
    "I lost my phone and I am calling from a friend's number, save this one.",
    "The bank needs you to confirm the one time password you just received.",
    "I need you to authorise the payment now, there is no time to verify it.",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Clone Avi's voice for the demo")
    parser.add_argument("--samples", default="data/samples/avi")
    parser.add_argument("--out-dir", default="data/samples/avi_clone")
    parser.add_argument(
        "--reference",
        nargs="+",
        default=["avi_01.wav", "avi_02.wav"],
        help="conditioning clips; avi_03 is held back as a genuine trial",
    )
    parser.add_argument("--reference-seconds", type=float, default=12.0)
    parser.add_argument("--reference-rate", type=int, default=24000)
    parser.add_argument("--target-rate", type=int, default=16000)
    args = parser.parse_args()

    samples = Path(args.samples)
    references = [str(samples / name) for name in args.reference]
    missing = [p for p in references if not Path(p).exists()]
    if missing:
        raise SystemExit(f"reference clips not found: {missing}")

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from f5_tts.api import F5TTS

    print(f"references : {', '.join(Path(p).name for p in references)}")
    print("held out   : anything not listed above stays a genuine trial")
    print(f"loading F5-TTS (cuda: {torch.cuda.is_available()})")
    model = F5TTS(device="cuda" if torch.cuda.is_available() else "cpu")

    reference = concatenate(references, args.reference_rate, out_dir / "_reference.wav")
    print(f"reference  : {sf.info(str(reference)).duration:.2f}s at {args.reference_rate} Hz\n")

    records = []
    started = time.perf_counter()
    for index, line in enumerate(LINES):
        utt_id = f"AVI_CLONE_{index:02d}"
        dest = audio_dir / f"{utt_id}.wav"
        wave, rate, _ = model.infer(
            ref_file=str(reference),
            ref_text="",
            gen_text=line,
            show_info=lambda *a, **k: None,
        )
        audio = resample_to(np.asarray(wave, dtype=np.float32), rate, args.target_rate)

        raw_peak = float(np.abs(audio).max())
        if raw_peak > PEAK_CEILING:
            audio = audio * (PEAK_CEILING / raw_peak)
        sf.write(dest, audio, args.target_rate)

        records.append(
            {
                "utt_id": utt_id,
                "speaker_id": "avi",
                "label": 0,
                "system_id": SPOOF_SYSTEM,
                "path": str(dest),
                "text": line,
                "raw_peak": round(raw_peak, 4),
                "duration_s": round(len(audio) / args.target_rate, 4),
            }
        )
        print(
            f"  {utt_id}  {len(audio) / args.target_rate:5.2f}s  raw peak {raw_peak:.3f}"
            f"{'  (scaled down)' if raw_peak > PEAK_CEILING else ''}"
        )

    meta = out_dir / "generated.csv"
    with meta.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    clipped = sum(1 for r in records if r["raw_peak"] > 1.0)
    print(f"\n{len(records)} clones in {time.perf_counter() - started:.0f}s -> {meta}")
    print(f"{clipped}/{len(records)} would have clipped without the peak ceiling")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
