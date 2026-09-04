#!/usr/bin/env python3
"""The Phase 10 demo: stream a call past the detector and watch the risk move.

    uv run python scripts/demo_call.py \
        --audio data/samples/avi/avi_03.wav \
        --audio data/samples/avi_clone/audio/AVI_CLONE_00.wav \
        --enroll data/samples/avi/avi_01.wav data/samples/avi/avi_02.wav \
        --condition codec_unseen

The problem statement's scenario, run end to end: a judge speaks, then a clone of their
voice speaks, and the risk score has to separate. Every number printed comes from the
trained model on the actual audio. Nothing here fabricates a score - if a checkpoint or the
calibrator is missing, the run stops rather than inventing one.

**It recommends verification and never rejection.** That is a product decision with a
measured basis: cross-dataset telephony EER is 34.12%, so a confident automatic block would
be wrong often, and being wrong means refusing someone's grandmother because of her accent.
The output is a recommendation to a human, phrased as one.

**The probability is calibrated in-domain and shown with that caveat attached.** ECE is
0.061 on the fitting split and 0.26 on In-the-Wild, so for out-of-domain audio the number
ranks reliably and means less than it appears to. The demo prints this every run rather
than relying on whoever presents it to remember.

**Latency is honest about what it is.** Measured time-to-detection at 90% confidence on
cross-dataset telephony is 15.12 s, and only 1.3% of cloned calls ever reach that bar. A
demo clip that crosses in three seconds is one sample, not a rate; the summary says which
it is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch

from kavach.audio.chunker import DEFAULT_HOP_S, chunk_array
from kavach.audio.degrade import TelephonyDegrader
from kavach.audio.io import TARGET_SR, load_audio
from kavach.audio.vad import SileroVAD
from kavach.data.dataset import DatasetConfig, _stable_seed, build_augmentation_pool
from kavach.eval.matrix import CONDITIONS
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.fusion.calibrate import ScoreFusion
from kavach.fusion.streaming import DEFAULT_HALF_LIFE_S, DEFAULT_THRESHOLD, EmaRiskAggregator
from kavach.training.loop import load_checkpoint
from kavach.utils.paths import load_dotenv, models_dir

# Verification is recommended, never demanded, and rejection is not an option the system
# offers. The bands are advisory labels over one calibrated number, not separate decisions.
BANDS = [
    (0.90, "RECOMMEND VERIFICATION", "sustained high risk - ask the caller to verify"),
    (0.70, "ELEVATED", "consider verification if the request is unusual"),
    (0.00, "NO ACTION", "nothing in the audio suggests synthesis"),
]


def band(smoothed: list[float], dwell: int) -> tuple[str, str, float]:
    """The highest band the call *sustained*, not the band it happens to end in.

    Reading the final value was wrong, and measurably so: on a cloned call the smoothed
    risk peaked at 0.857 and ended at 0.240, ranking below a genuine call sitting flat at
    0.365. An EMA is recency-weighted, so whatever the caller said last dominates - and a
    fraudster who says one incriminating sentence and then chats benignly would walk.

    A band counts only if it was held for `dwell` consecutive updates, the same guard the
    aggregator uses for its own declaration, so one noisy window cannot promote a call.
    """
    for floor, label, advice in BANDS:
        run = 0
        for value in smoothed:
            run = run + 1 if value >= floor else 0
            if run >= dwell:
                return label, advice, floor
    return BANDS[-1][1], BANDS[-1][2], 0.0


def degrade_for_demo(audio: np.ndarray, rate: int, name: str, condition_name: str):
    """Put the clip through the same telephony pool the eval conditions use."""
    condition = CONDITIONS[condition_name]
    if not condition.augment:
        return audio, rate, None
    # Pool size 8 is the project-wide constant, fixed in DatasetConfig; the eval
    # conditions vary only the seed, so matching the seed matches the channel set.
    pool = build_augmentation_pool(DatasetConfig.pool_size, condition.pool_seed)
    variant = int(
        np.random.default_rng(_stable_seed(name, condition.pool_seed)).integers(len(pool))
    )
    seed = _stable_seed(name, variant, condition.pool_seed) % (2**31)
    result = TelephonyDegrader(pool[variant], cache_dir=None).process_array(audio, rate, seed=seed)
    return result.audio, result.sample_rate, variant


def run_one(
    path: Path, model, extractor, calibrator: ScoreFusion, vad: SileroVAD, args, speaker=None
) -> dict:
    import pandas as pd

    audio, rate = load_audio(path, target_sr=TARGET_SR)
    clean_duration = len(audio) / rate
    audio, rate, variant = degrade_for_demo(audio, rate, path.stem, args.condition)

    speech = vad.segment(audio, rate).speech
    spans = np.array([[s.start_s, s.end_s] for s in speech]) if speech else np.zeros((0, 2))
    chunks = chunk_array(audio, rate, args.window, args.hop)
    if not chunks:
        raise SystemExit(f"{path.name}: too short to produce a single {args.window}s window")

    device = next(model.parameters()).device
    waveforms = torch.from_numpy(
        np.ascontiguousarray(np.stack([c.samples for c in chunks]), dtype=np.float32)
    )
    logits = []
    with torch.no_grad():
        for start in range(0, len(chunks), args.batch_size):
            batch = waveforms[start : start + args.batch_size].to(device)
            features = extractor(batch).float()
            with torch.amp.autocast("cuda", enabled=True):
                logits.append(model.score(features).float().cpu().numpy())
    logits = np.concatenate(logits)

    # P(bonafide) from the saved calibrator; risk is its complement, flipped once, here.
    bonafide_p = calibrator.predict_proba(pd.DataFrame({"artifact": logits}))
    risks = 1.0 - bonafide_p

    aggregator = EmaRiskAggregator(
        half_life_s=args.half_life, threshold=args.threshold, dwell_updates=args.dwell
    )
    rows = []
    previous_end = None
    for chunk, risk in zip(chunks, risks, strict=True):
        # Charge each window only for the audio it adds. Windows overlap by window-hop,
        # so charging the full content would count every second four times over and
        # inflate the clock the latency is reported in.
        start = chunk.start_s if previous_end is None else max(chunk.start_s, previous_end)
        previous_end = max(chunk.end_s, previous_end or 0.0)
        if spans.size and chunk.end_s > start:
            overlap = np.minimum(spans[:, 1], chunk.end_s) - np.maximum(spans[:, 0], start)
            speech_s = float(np.clip(overlap, 0.0, None).sum())
        else:
            speech_s = 0.0
        if speech_s <= 0.0:
            rows.append((chunk.end_s, float(risk), aggregator.smoothed, 0.0, True))
            continue
        update = aggregator.update(float(risk), speech_s)
        rows.append((chunk.end_s, float(risk), update.smoothed, speech_s, False))

    # Scored on the degraded audio, because that is what a real caller arrives as. The
    # enrolment stays clean: a caller enrols once, in good conditions, before any call.
    speaker_score = speaker_status = None
    if speaker is not None:
        verdict = speaker.score(audio, sample_rate=rate)
        speaker_status = verdict.status
        speaker_score = None if verdict.score is None else float(verdict.score)

    label, advice, sustained = band([r[2] for r in rows], args.dwell)
    return {
        "file": path.name,
        "duration_s": round(clean_duration, 2),
        "condition": args.condition,
        "pool_variant": variant,
        "windows": len(chunks),
        "speech_s": round(aggregator.speech_seconds, 2),
        "final_risk": round(aggregator.smoothed, 4),
        "peak_risk": round(max(r[2] for r in rows), 4),
        "declared_at_speech_s": (
            round(aggregator.declared_at, 2) if aggregator.declared_at is not None else None
        ),
        "band": label,
        "advice": advice,
        "sustained_band": sustained,
        "rows": rows,
        "speaker_score": speaker_score,
        "speaker_status": speaker_status,
    }


def render(result: dict, args) -> None:
    variant = result["pool_variant"]
    channel = result["condition"] if variant is None else f"{result['condition']} v{variant:02d}"
    print(f"\n=== {result['file']}  ({result['duration_s']}s, {channel}) ===")
    print(f"{'t':>7} {'chunk':>7} {'smoothed':>9}   risk")
    for end_s, instant, smoothed, _speech_s, skipped in result["rows"]:
        bar = "#" * round(smoothed * 40)
        note = "  (no speech)" if skipped else ""
        print(f"{end_s:6.1f}s {instant:7.3f} {smoothed:9.3f}   {bar:<40}{note}")

    print(f"\n  speech analysed : {result['speech_s']}s over {result['windows']} windows")
    print(f"  peak risk       : {result['peak_risk']:.3f}   (current {result['final_risk']:.3f})")
    if result["declared_at_speech_s"] is not None:
        print(f"  crossed {args.threshold:.2f} after {result['declared_at_speech_s']}s of speech")
    else:
        print(f"  never crossed {args.threshold:.2f}")
    if result["speaker_status"] is not None:
        if result["speaker_score"] is None:
            print(f"  speaker signal  : unavailable ({result['speaker_status']})")
        else:
            print(
                f"  speaker signal  : {result['speaker_score']:.3f} P(bonafide) against enrolment"
            )
    print(f"  >> {result['band']} - {result['advice']}")


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Stream a call past the detector")
    parser.add_argument("--audio", action="append", required=True)
    parser.add_argument(
        "--enroll",
        nargs="+",
        default=None,
        help="clips of the genuine speaker, for the ECAPA readout",
    )
    parser.add_argument("--checkpoint", default="models_store/codec_augmented/best.pt")
    parser.add_argument("--calibrator", default=None)
    parser.add_argument("--condition", default="codec_unseen", choices=sorted(CONDITIONS))
    parser.add_argument("--window", type=float, default=4.0)
    parser.add_argument("--hop", type=float, default=DEFAULT_HOP_S)
    parser.add_argument("--half-life", type=float, default=DEFAULT_HALF_LIFE_S)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--dwell", type=int, default=2, help="consecutive updates a band must hold before it counts"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        print(json.dumps({"status": "model_not_trained", "checkpoint": str(checkpoint)}))
        return 1
    calibrator_path = (
        Path(args.calibrator)
        if args.calibrator
        else (models_dir() / "calibrators" / f"chunk_{args.condition}.joblib")
    )
    if not calibrator_path.exists():
        print(
            json.dumps(
                {
                    "status": "calibrator_not_fitted",
                    "path": str(calibrator_path),
                    "fix": "uv run python scripts/fit_chunk_calibrator.py "
                    f"--condition {args.condition}",
                }
            )
        )
        return 1

    model, payload = load_checkpoint(checkpoint)
    extractor = FrozenSslExtractor(
        SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
    )
    calibrator = ScoreFusion.load(calibrator_path)
    vad = SileroVAD()

    print(
        f"checkpoint : {checkpoint.name}  epoch {payload['epoch']}, "
        f"dev EER {payload['val_eer']:.2%}"
    )
    print(f"calibrator : {calibrator_path.name}")
    print(
        f"condition  : {args.condition}   window {args.window}s / hop {args.hop}s   "
        f"half-life {args.half_life}s"
    )

    consistency = None
    if args.enroll:
        from kavach.signals.speaker import SpeakerConsistency

        speaker = SpeakerConsistency()
        clips = [load_audio(Path(p), target_sr=TARGET_SR)[0] for p in args.enroll]
        enrolment = speaker.enroll("demo", clips)
        print(
            f"enrolled   : {enrolment.n_utterances} clips, "
            f"{sum(c.size for c in clips) / TARGET_SR:.1f}s of genuine audio"
        )
        consistency = speaker

    results = []
    for raw in args.audio:
        path = Path(raw)
        if not path.exists():
            raise SystemExit(f"audio not found: {path}")
        result = run_one(path, model, extractor, calibrator, vad, args, speaker=consistency)
        render(result, args)
        results.append(result)

    print("\n" + "-" * 72)
    print("How to read this")
    print("  The probability is calibrated on ASVspoof validation: ECE 0.061 in-domain,")
    print("  0.26 cross-dataset. Off-domain it ranks reliably and means less than it looks.")
    print("  Measured time-to-detection at 90% on cross-dataset telephony is 15.12s, and")
    print("  only 1.3% of cloned calls reach that bar at all. A clip that crosses quickly")
    print("  here is one sample, not a rate.")
    print("  The system recommends verification. It never rejects a caller.")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
