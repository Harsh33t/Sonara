#!/usr/bin/env python3
"""Fit the calibrator the live path uses, and measure what each signal is worth.

    uv run python scripts/fit_fused_calibrator.py --conditions live

`StreamingSession` passes prosody to the calibrator **only if the calibrator declares a
`prosody` signal**, so with the artifact-only `chunk_clean` calibrator that branch is dead
code. This fits one that declares both - and then reports whether declaring it helped,
which on ASVspoof2019 validation it did not: EER 0.15% either way, prosody weight +0.274
against artifact's +5.203. Prosody is not carrying the live system; keep the measurement
rather than the assumption.

Three corrections to the first version, the first mattering most:

**Fitted and reported on different speakers.** The original fitted the logistic regression
and quoted its EER on the same 1,000 clips. That is the mistake this project has already
made once and recorded: an earlier rank-mean probe scanned its weight over the set it
reported on and produced 9.91%, which stands in the docs as an upper bound rather than a
result. A number from the fitting set says how well the model memorised, and it always
flatters. Speakers are split rather than rows, because rows of one speaker share a voice.

**Slices match the serving window.** Serving scores 4 s windows because every training
config here uses `crop_seconds: 4.0`; fitting on 2 s slices calibrates a distribution the
live path never produces.

**The checkpoint is an argument.** It was hardcoded to `models_store/modern_phone/best.pt`,
which exists on one machine.

Read the per-condition table, not the pooled EER. Pooled numbers on this corpus sit near
zero because the head trained on these same attack systems; the condition breakdown is the
part that says anything about a call.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.audio.degrade import TelephonyDegrader, get_preset
from kavach.audio.impairments import (
    apply_automatic_gain_control,
    apply_handset_acoustic_filter,
    apply_spectral_noise_suppression,
)
from kavach.audio.io import TARGET_SR, load_audio
from kavach.data.asvspoof import Manifest
from kavach.eval.metrics import compute_eer
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.fusion.calibrate import ScoreFusion, expected_calibration_error
from kavach.signals.prosody import extract_prosody
from kavach.signals.scorer import SignalScorer
from kavach.training.loop import load_checkpoint
from kavach.utils.paths import data_dir, models_dir

# What a clip is put through before it is scored. `handset` is the original mix: clean
# audio and DSP-only audio. `live` adds the two wideband-Opus presets, which is what this
# is really for - `sample_config` draws only from the narrowband `PRESETS`, so the served
# checkpoint has never seen wideband Opus, and wideband Opus is exactly what WebRTC sends.
# The calibrator cannot fix a blind spot in the head, but it can stop being miscalibrated
# on a condition it knows exists.
CONDITION_SETS = {
    "handset": ["clean", "dsp"],
    "live": ["clean", "dsp", "smartphone_ans_clean", "whatsapp_opus_mobile"],
}


def apply_condition(audio: np.ndarray, sr: int, condition: str) -> np.ndarray:
    if condition == "clean":
        return audio
    if condition == "dsp":
        audio = apply_handset_acoustic_filter(audio, sr)
        audio = apply_spectral_noise_suppression(audio, sr, suppression_db=12.0)
        return apply_automatic_gain_control(audio, sr)
    degraded = TelephonyDegrader(get_preset(condition)).process_array(audio, sr, seed=0)
    return degraded.audio


def score_clips(
    frame, model, extractor, prosody_scorer, device, slice_s: float, conditions: list[str]
) -> pd.DataFrame:
    records = []
    for i, (_, row) in enumerate(frame.iterrows()):
        audio, sr = load_audio(row["path"], target_sr=TARGET_SR)
        condition = conditions[i % len(conditions)]
        audio = apply_condition(audio, sr, condition)

        want = int(slice_s * sr)
        audio = audio[:want] if len(audio) > want else audio

        waveform = (
            torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
            .unsqueeze(0)
            .to(device)
        )
        with torch.no_grad():
            logit = float(model.score(extractor(waveform).float()).float().cpu().numpy()[0])

        try:
            p_feats = extract_prosody(audio, sr)
            prosody = float(prosody_scorer.predict_proba(pd.DataFrame([p_feats]))[0])
        except Exception:  # noqa: BLE001 - a clip prosody cannot describe is a state
            prosody = np.nan

        records.append({
            "utt_id": row["utt_id"], "speaker_id": row["speaker_id"],
            "condition": condition,
            "artifact": logit, "prosody": prosody, "label": int(row["label"]),
        })
        if (i + 1) % 200 == 0:
            print(f"  scored {i + 1}/{len(frame)}", flush=True)
    return pd.DataFrame(records)


def eer_of(scores: np.ndarray, labels: np.ndarray) -> float:
    return float(compute_eer(scores[labels == 1], scores[labels == 0])[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit the fused live calibrator")
    parser.add_argument("--checkpoint", default="models_store/codec_augmented/best.pt")
    parser.add_argument("--prosody", default="models_store/signals/prosody.joblib")
    parser.add_argument("--clips", type=int, default=1200)
    parser.add_argument("--slice-seconds", type=float, default=4.0,
                        help="must match the serving window, which matches the training crop")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--conditions", choices=sorted(CONDITION_SETS), default="live")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    manifest = Manifest.load(
        data_dir() / "processed" / "asvspoof2019" / "manifest.csv"
    ).for_split("validation")
    frame = manifest.frame[manifest.frame["duration_s"] >= args.slice_seconds]
    frame = frame.sample(n=min(args.clips, len(frame)), random_state=args.seed)

    model, payload = load_checkpoint(Path(args.checkpoint))
    extractor = FrozenSslExtractor(
        SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
    )
    prosody_scorer = SignalScorer.load(args.prosody)
    device = next(model.parameters()).device

    print(f"checkpoint : {Path(args.checkpoint).parent.name}, epoch {payload['epoch']}")
    conditions = CONDITION_SETS[args.conditions]
    print(f"clips      : {len(frame)} validation, {args.slice_seconds}s slices")
    print(f"conditions : {args.conditions} -> {', '.join(conditions)}\n")
    scored = score_clips(
        frame, model, extractor, prosody_scorer, device, args.slice_seconds, conditions
    )

    # Split by speaker, not by row. Rows of one speaker share a voice, so a random row
    # split would leak that voice across the boundary and flatter the held-out number.
    speakers = np.array(sorted(scored["speaker_id"].unique()))
    np.random.default_rng(args.seed).shuffle(speakers)
    fit_speakers = set(speakers[: len(speakers) // 2])
    fit = scored[scored["speaker_id"].isin(fit_speakers)]
    held = scored[~scored["speaker_id"].isin(fit_speakers)]
    print(f"\nfit on {len(fit)} clips / {len(fit_speakers)} speakers, "
          f"reported on {len(held)} clips / {len(speakers) - len(fit_speakers)} speakers")

    fusion = ScoreFusion(["artifact", "prosody"], presence_signals=[]).fit(
        fit[["artifact", "prosody", "label"]]
    )
    labels = held["label"].to_numpy()
    fused = fusion.predict_proba(held[["artifact", "prosody"]])

    # The comparison that decides whether fusion earned its place, on held-out speakers.
    # presence_signals=[] on both sides, or the baseline gets an extra indicator column
    # the fused model was denied and the comparison stops being about prosody.
    artifact_only = ScoreFusion(["artifact"], presence_signals=[]).fit(
        fit[["artifact", "label"]]
    )
    alone = artifact_only.predict_proba(held[["artifact"]])

    print(f"\n  artifact alone : EER {eer_of(alone, labels):.2%}  "
          f"ECE {expected_calibration_error(alone, labels):.4f}")
    print(f"  artifact+prosody: EER {eer_of(fused, labels):.2%}  "
          f"ECE {expected_calibration_error(fused, labels):.4f}")
    # Averaged across conditions, a single EER hides the one condition that fails, and
    # the failing condition is the one the live call runs in.
    print("\n  per condition, held-out (artifact alone -> fused):")
    for condition in conditions:
        mask = (held["condition"] == condition).to_numpy()
        if mask.sum() < 20 or len(set(labels[mask])) < 2:
            continue
        print(f"    {condition:22s} n={int(mask.sum()):4d}  "
              f"{eer_of(alone[mask], labels[mask]):6.2%} -> {eer_of(fused[mask], labels[mask]):6.2%}")

    coefficients = fusion.metadata.coefficients if fusion.metadata else {}
    print("  weights        : "
          + ", ".join(f"{k} {v:+.3f}" for k, v in coefficients.items()))

    out = Path(args.out) if args.out else models_dir() / "calibrators" / "chunk_fused_telephony.joblib"
    fusion.save(out)
    print(f"\nsaved {out}")
    print("Serve with KAVACH_CALIBRATOR=chunk_fused_telephony to make prosody live.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
