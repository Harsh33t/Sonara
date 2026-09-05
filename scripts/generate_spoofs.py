#!/usr/bin/env python3
"""Generate modern voice clones of ASVspoof speakers with XTTS-v2.

    .venv-tts/Scripts/python.exe scripts/generate_spoofs.py --speakers 20 --per-speaker 50

**Runs in the isolated .venv-tts environment, not the project one.** coqui-tts requires
transformers 4.57 and torch 2.9; installing it alongside the trained pipeline would
downgrade a verified environment for the sake of an offline generation tool. This script
therefore imports nothing from `kavach` - it writes wav files and a metadata csv, and
`scripts/build_spoof_manifest.py` turns those into a Kavach manifest from the main venv.

Why this exists, and why it is a measurement rather than demo dressing. Every signal in
Phase 3 was tuned against ASVspoof's 2019 attacks and every one of them collapses on
In-the-Wild's modern clones - speaker consistency reaches 22.24% on ASVspoof under
held-out telephony and 46.17% on In-the-Wild under the identical condition. The obvious
explanation is that 2019-era TTS often failed to reproduce the target speaker while modern
cloning succeeds, but In-the-Wild differs from ASVspoof in recording conditions, speakers,
and content as well as in attack age, so it cannot isolate the cause.

Cloning ASVspoof's *own* speakers with a 2024-era model controls all of that. Same
speakers, same corpus, same recording chain - only the attack is modern. If the detector
that reaches 12.12% on A07-A19 does markedly worse here, attack age is the cause.

## The confound this set carries, which any result must be read against

XTTS synthesises at 24 kHz and we resample to 16 kHz; ASVspoof bonafide audio is natively
16 kHz. A detector could separate the classes on resampling provenance alone and look like
it had learned something about synthesis. That is exactly the family of shortcut this
project keeps finding, so:

- **Evaluate primarily under the codec conditions.** An 8 kHz telephony path resamples and
  band-limits both sides, which largely erases the provenance difference.
- `--resample-bonafide` writes the reference speaker's genuine audio through the identical
  24 kHz round trip, giving a control set that isolates the effect. Score it before
  quoting any number from the clean condition.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf

# Sentences carry no speaker information and the detector is content-agnostic, but they
# must be varied enough that prosody and duration statistics are not constant across the
# set. ASVspoof ships no transcripts, so re-synthesising the original content would need
# ASR; that is a refinement, not a blocker, and is noted in the manifest builder.
SENTENCES = [
    "The bank will never ask you to move money to a safe account.",
    "I am calling about the transfer you authorised earlier this morning.",
    "Please confirm the last four digits of the account you are using.",
    "There has been unusual activity and we need to verify your identity.",
    "Could you read back the reference number I sent to your phone?",
    "The paperwork went through yesterday and the funds are on their way.",
    "I could not hear that clearly, would you mind saying it again?",
    "We are recording this call for training and monitoring purposes.",
    "It should arrive within three working days at the latest.",
    "Nothing needs to be done today, I am only confirming the details.",
    "The weather has been miserable all week and the roads are flooded.",
    "She left the office around six and took the train home.",
    "There were four of them waiting outside the building in the rain.",
    "I will send the documents over as soon as the meeting finishes.",
    "He said the number twice but I still wrote it down wrong.",
    "Twenty seven, forty two, nineteen, eighty three, sixty five.",
]


def load_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def reference_clips(rows: list[dict], speaker: str, minimum_seconds: float) -> list[str]:
    """Genuine clips of one speaker, enough of them for a usable voice reference.

    XTTS conditions on a few seconds of audio and ASVspoof utterances average about 3.4 s,
    so several are concatenated rather than relying on one.
    """
    clips, total = [], 0.0
    for row in rows:
        if row["speaker_id"] != speaker or int(row["label"]) != 1:
            continue
        clips.append(row["path"])
        total += float(row["duration_s"])
        if total >= minimum_seconds:
            break
    return clips if total >= minimum_seconds else []


def resample_to(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32)
    import math

    gcd = math.gcd(int(source_rate), int(target_rate))
    from scipy.signal import resample_poly

    return resample_poly(audio, target_rate // gcd, source_rate // gcd).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Clone ASVspoof speakers with XTTS-v2")
    parser.add_argument("--manifest", default="data/processed/asvspoof2019/manifest.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", default="data/processed/modern_spoofs")
    parser.add_argument("--speakers", type=int, default=20)
    parser.add_argument("--per-speaker", type=int, default=50)
    parser.add_argument("--reference-seconds", type=float, default=12.0)
    parser.add_argument("--target-rate", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--resample-bonafide",
        action="store_true",
        help="also write genuine clips through the same 24 kHz round trip, as the control "
        "that isolates resampling provenance from synthesis",
    )
    args = parser.parse_args()

    rows = [r for r in load_manifest(Path(args.manifest)) if r["split"] == args.split]
    speakers = sorted({r["speaker_id"] for r in rows if int(r["label"]) == 1})
    rng = random.Random(args.seed)
    rng.shuffle(speakers)

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from TTS.api import TTS

    print(f"loading XTTS-v2 (cuda available: {torch.cuda.is_available()})")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    native_rate = tts.synthesizer.output_sample_rate
    print(f"XTTS output rate {native_rate} Hz -> writing {args.target_rate} Hz\n")

    records: list[dict] = []
    used_references: dict[str, list[str]] = {}
    used = 0
    started = time.perf_counter()

    for speaker in speakers:
        if used >= args.speakers:
            break
        references = reference_clips(rows, speaker, args.reference_seconds)
        if not references:
            continue
        used += 1
        used_references[speaker] = references

        for index in range(args.per_speaker):
            sentence = SENTENCES[(index + used) % len(SENTENCES)]
            utt_id = f"XTTS_{speaker}_{index:04d}"
            dest = audio_dir / f"{utt_id}.wav"
            if not dest.exists():
                wave = np.asarray(
                    tts.tts(text=sentence, speaker_wav=references, language="en"),
                    dtype=np.float32,
                )
                sf.write(dest, resample_to(wave, native_rate, args.target_rate), args.target_rate)
            records.append(
                {
                    "utt_id": utt_id,
                    "speaker_id": speaker,
                    "label": 0,
                    "system_id": "XTTS_v2",
                    "path": str(dest),
                    "text": sentence,
                    "n_reference_clips": len(references),
                }
            )

        if args.resample_bonafide:
            # The control: genuine audio through the same 24 kHz round trip, so a detector
            # keying on resampling provenance scores it like a spoof and gives itself away.
            for reference_index, reference in enumerate(references):
                utt_id = f"RESAMPLED_{speaker}_{reference_index:02d}"
                dest = audio_dir / f"{utt_id}.wav"
                if not dest.exists():
                    audio, rate = sf.read(reference, dtype="float32")
                    upsampled = resample_to(audio, rate, native_rate)
                    sf.write(
                        dest,
                        resample_to(upsampled, native_rate, args.target_rate),
                        args.target_rate,
                    )
                records.append(
                    {
                        "utt_id": utt_id,
                        "speaker_id": speaker,
                        "label": 1,
                        "system_id": "-",
                        "path": str(dest),
                        "text": "",
                        "n_reference_clips": 1,
                    }
                )

        done = sum(1 for r in records if r["label"] == 0)
        rate = done / max(time.perf_counter() - started, 1e-9)
        print(
            f"  {used}/{args.speakers} speakers  {done} spoofs  "
            f"{rate:.2f} utt/s  eta {(args.speakers - used) * args.per_speaker / max(rate, 1e-9):.0f}s",
            flush=True,
        )

    # Which genuine clips conditioned the generator. The manifest builder excludes them
    # from the bonafide side: a clip the model was conditioned on is not an independent
    # trial against it.
    with (out_dir / "references.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["speaker_id", "utt_id", "path"])
        writer.writeheader()
        for speaker, paths in used_references.items():
            for reference in paths:
                writer.writerow(
                    {
                        "speaker_id": speaker,
                        "utt_id": Path(reference).stem,
                        "path": reference,
                    }
                )

    meta = out_dir / "generated.csv"
    with meta.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    spoofs = sum(1 for r in records if r["label"] == 0)
    print(
        f"\n{spoofs} spoofs from {used} speakers in {time.perf_counter() - started:.0f}s -> {meta}"
    )
    if args.resample_bonafide:
        print(f"{len(records) - spoofs} resampled genuine controls written alongside")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
