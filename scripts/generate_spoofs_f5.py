#!/usr/bin/env python3
"""Generate F5-TTS clones of ASVspoof speakers: a second, held-out generator.

    .venv-f5/Scripts/python.exe scripts/generate_spoofs_f5.py --speakers 25 --per-speaker 60

**Runs in .venv-f5**, a third environment. F5-TTS wants torch 2.11, coqui-tts wants 2.8,
and the project itself runs 2.13; none of them can share. Each generator writes wav files
and a metadata csv, and the manifest builder in the main venv reads those.

Why a second generator at all. Training on XTTS clones and testing on XTTS clones is the
matched-condition mistake Task 1b was built to catch, one level up: it would measure
"can we detect this generator" and be read as "can we detect modern cloning". F5-TTS is
architecturally unrelated to XTTS - a flow-matching model rather than an autoregressive
one - so a detector trained on XTTS and evaluated here is being asked the question that
actually matters.

Two differences from the XTTS path, both forced by the API:

F5-TTS conditions on **one** reference file plus its transcript, where XTTS accepts a list
and no text. ASVspoof ships no transcripts, so several genuine clips are concatenated into
a single reference and the transcript is left empty for F5-TTS to fill by ASR.

Its native rate is 24 kHz, same as XTTS, so the same resampling caveat applies and the
same control answers it.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

# Shared with the XTTS generator so the two sets differ only in the model that made them.
from generate_spoofs import SENTENCES, load_manifest, reference_clips, resample_to

SPOOF_SYSTEM = "F5_TTS"


def concatenate(clips: list[str], target_rate: int, out_path: Path) -> Path:
    """One reference wav from several genuine clips, at the model's expected rate."""
    pieces = []
    for clip in clips:
        audio, rate = sf.read(clip, dtype="float32")
        pieces.append(resample_to(audio, rate, target_rate))
    sf.write(out_path, np.concatenate(pieces), target_rate)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Clone ASVspoof speakers with F5-TTS")
    parser.add_argument("--manifest", default="data/processed/asvspoof2019/manifest.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", default="data/processed/modern_spoofs_f5")
    parser.add_argument("--speakers", type=int, default=25)
    parser.add_argument("--per-speaker", type=int, default=60)
    parser.add_argument("--reference-seconds", type=float, default=12.0)
    parser.add_argument("--reference-rate", type=int, default=24000)
    parser.add_argument("--target-rate", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    rows = [r for r in load_manifest(Path(args.manifest)) if r["split"] == args.split]
    speakers = sorted({r["speaker_id"] for r in rows if int(r["label"]) == 1})
    # Same shuffle seed as the XTTS run, so both generators clone the same speakers and
    # the two sets are directly comparable rather than differing in who was cloned.
    random.Random(args.seed).shuffle(speakers)

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from f5_tts.api import F5TTS

    print(f"loading F5-TTS (cuda available: {torch.cuda.is_available()})")
    model = F5TTS(device="cuda" if torch.cuda.is_available() else "cpu")
    print(f"writing {args.target_rate} Hz\n")

    records: list[dict] = []
    used_references: dict[str, list[str]] = {}
    used = 0
    started = time.perf_counter()

    with tempfile.TemporaryDirectory() as scratch:
        for speaker in speakers:
            if used >= args.speakers:
                break
            references = reference_clips(rows, speaker, args.reference_seconds)
            if not references:
                continue
            used += 1
            used_references[speaker] = references
            reference = concatenate(
                references, args.reference_rate, Path(scratch) / f"{speaker}.wav"
            )

            for index in range(args.per_speaker):
                sentence = SENTENCES[(index + used) % len(SENTENCES)]
                utt_id = f"F5_{speaker}_{index:04d}"
                dest = audio_dir / f"{utt_id}.wav"
                if not dest.exists():
                    # Empty ref_text: F5-TTS transcribes the reference itself, since
                    # ASVspoof ships no transcripts.
                    wave, rate, _ = model.infer(
                        ref_file=str(reference),
                        ref_text="",
                        gen_text=sentence,
                        show_info=lambda *a, **k: None,
                    )
                    sf.write(
                        dest,
                        resample_to(np.asarray(wave, dtype=np.float32), rate, args.target_rate),
                        args.target_rate,
                    )
                records.append(
                    {
                        "utt_id": utt_id,
                        "speaker_id": speaker,
                        "label": 0,
                        "system_id": SPOOF_SYSTEM,
                        "path": str(dest),
                        "text": sentence,
                        "n_reference_clips": len(references),
                    }
                )

            done = len(records)
            rate_hz = done / max(time.perf_counter() - started, 1e-9)
            print(
                f"  {used}/{args.speakers} speakers  {done} spoofs  {rate_hz:.2f} utt/s  "
                f"eta {(args.speakers - used) * args.per_speaker / max(rate_hz, 1e-9):.0f}s",
                flush=True,
            )

    with (out_dir / "references.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["speaker_id", "utt_id", "path"])
        writer.writeheader()
        for speaker, paths in used_references.items():
            for path in paths:
                writer.writerow({"speaker_id": speaker, "utt_id": Path(path).stem, "path": path})

    meta = out_dir / "generated.csv"
    with meta.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(
        f"\n{len(records)} spoofs from {used} speakers in "
        f"{time.perf_counter() - started:.0f}s -> {meta}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
