#!/usr/bin/env python3
"""Per-chunk serving latency: the <300 ms p95 target, measured rather than asserted.

    uv run python scripts/benchmark_latency.py --chunks 200 --concurrency 1 4 8

Answers three questions a judge will ask, and one the build rules ask:

1. **How long does one analysis window take, end to end?** Everything the live path does -
   VAD on the added second, XLS-R forward, AASIST head, calibration, aggregation - not
   just the model call, because the operator waits for all of it.
2. **Does it keep up with the call?** A 1 s hop means a chunk must be scored in under 1 s
   or the backlog grows without bound. The real-time factor is latency divided by hop.
3. **How many concurrent calls fit on one GPU** before the server stops keeping up.
   Measured serially, one process, which is how the server serves.

**CUDA is asynchronous, so timing without synchronising measures queue submission and
nothing else.** Every interval here is bracketed by `torch.cuda.synchronize()`. Without it
this script would report figures roughly an order of magnitude too good, which is exactly
the kind of number this project treats as a bug until proven otherwise.

The first chunk is reported separately. It carries CUDA context setup, cuDNN algorithm
selection and lazy kernel loading, and including it in a percentile would describe a
condition that happens once per process rather than once per window.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch

from kavach.audio.chunker import DEFAULT_HOP_S
from kavach.audio.io import TARGET_SR, load_audio
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.fusion.calibrate import ScoreFusion
from kavach.serving.engine import StreamingSession
from kavach.training.loop import load_checkpoint
from kavach.utils.paths import load_dotenv, models_dir, project_root

TARGET_P95_MS = 300.0


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "mean_ms": round(statistics.fmean(ordered), 2),
        "p50_ms": round(ordered[int(0.50 * (len(ordered) - 1))], 2),
        "p95_ms": round(ordered[int(0.95 * (len(ordered) - 1))], 2),
        "p99_ms": round(ordered[int(0.99 * (len(ordered) - 1))], 2),
        "max_ms": round(ordered[-1], 2),
    }


def audio_source(path: Path | None, seconds: float) -> np.ndarray:
    """Real speech if a clip is given, otherwise noise of the same length.

    The model's cost is dominated by tensor shapes rather than content, so noise gives
    the same timings - but a real clip is used by default so the VAD does the work it
    would do on a call instead of trivially rejecting silence.
    """
    if path is not None and path.exists():
        audio, _ = load_audio(path, target_sr=TARGET_SR)
        need = int(seconds * TARGET_SR)
        if audio.size < need:
            audio = np.tile(audio, int(np.ceil(need / audio.size)))
        return audio[:need].astype(np.float32)
    rng = np.random.default_rng(0)
    return (0.05 * rng.standard_normal(int(seconds * TARGET_SR))).astype(np.float32)


def run_sessions(
    make_session, audio: np.ndarray, hop_s: float, n_sessions: int, chunks: int
) -> tuple[list[float], float]:
    """Interleave `n_sessions` calls a hop at a time, serving them one after another.

    This is deliberately *serial*, because that is what the server actually does: one
    process, one CUDA stream, GPU-bound work under the GIL. So it is not a measure of
    parallel contention - it is the honest service model, and the real-time factor is the
    number that matters: N windows of work against one hop of wall clock. Batching the
    windows together would produce a throughput figure no live call path ever sees.
    """
    sessions = [make_session() for _ in range(n_sessions)]
    hop = int(hop_s * TARGET_SR)
    latencies: list[float] = []
    cold: float | None = None

    position = 0
    produced = 0
    while produced < chunks:
        burst = audio[position : position + hop]
        if burst.size == 0:
            position = 0
            continue
        position += hop
        for session in sessions:
            sync()
            started = time.perf_counter()
            results = session.push(burst)
            sync()
            elapsed = (time.perf_counter() - started) * 1000.0
            if results:
                if cold is None:
                    cold = elapsed
                else:
                    latencies.append(elapsed)
                produced += len(results)
    return latencies, (cold if cold is not None else float("nan"))


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Serving latency per analysis window")
    parser.add_argument("--checkpoint", default="models_store/codec_augmented/best.pt")
    parser.add_argument("--calibrator", default="chunk_clean")
    parser.add_argument("--audio", default="data/samples/avi/avi_03.wav")
    parser.add_argument("--chunks", type=int, default=200)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--window", type=float, default=4.0)
    parser.add_argument("--hop", type=float, default=DEFAULT_HOP_S)
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    checkpoint = project_root() / args.checkpoint
    calibrator_path = models_dir() / "calibrators" / f"{args.calibrator}.joblib"
    if not checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    if not calibrator_path.exists():
        raise SystemExit(
            f"calibrator not found: {calibrator_path}. Fit one with scripts/fit_chunk_calibrator.py"
        )

    model, payload = load_checkpoint(checkpoint)
    extractor = FrozenSslExtractor(
        SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
    )
    calibrator = ScoreFusion.load(calibrator_path)
    device = next(model.parameters()).device

    def make_session() -> StreamingSession:
        return StreamingSession(
            model,
            extractor,
            calibrator,
            sample_rate=TARGET_SR,
            window_s=args.window,
            hop_s=args.hop,
            use_vad=not args.no_vad,
        )

    audio = audio_source(Path(args.audio), seconds=60.0)
    print(
        f"device     : {device}"
        f"{' - ' + torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}"
    )
    print(f"checkpoint : {checkpoint.name}, epoch {payload['epoch']}")
    print(f"window     : {args.window}s on a {args.hop}s hop, VAD {'off' if args.no_vad else 'on'}")
    print(f"target     : p95 under {TARGET_P95_MS:.0f} ms\n")

    report = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "window_s": args.window,
        "hop_s": args.hop,
        "vad": not args.no_vad,
        "target_p95_ms": TARGET_P95_MS,
        "levels": [],
    }

    for level in args.concurrency:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        latencies, cold = run_sessions(make_session, audio, args.hop, level, args.chunks)
        if not latencies:
            print(f"concurrency {level}: no windows completed")
            continue
        stats = percentiles(latencies)
        # Per-call service time: at concurrency N the server does N windows per hop, so
        # what matters for keeping up is the whole batch against one hop of wall clock.
        per_hop_ms = stats["mean_ms"] * level
        rtf = per_hop_ms / (args.hop * 1000.0)
        peak_gb = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        # Two independent ways to fail, and p95 alone hides the second: a server can
        # answer every window in 45 ms and still fall irrecoverably behind if it is asked
        # for more windows per second than a second contains.
        if stats["p95_ms"] >= TARGET_P95_MS:
            verdict = "MISS latency"
        elif rtf >= 1.0:
            verdict = "OVERLOADED"
        else:
            verdict = "PASS"

        entry = {
            "concurrency": level,
            **stats,
            "cold_start_ms": round(cold, 2),
            "real_time_factor": round(rtf, 3),
            "peak_vram_gb": round(peak_gb, 3),
            "verdict": verdict,
        }
        report["levels"].append(entry)

        print(
            f"concurrency {level:>2}  "
            f"p50 {stats['p50_ms']:6.1f}   p95 {stats['p95_ms']:6.1f}   "
            f"p99 {stats['p99_ms']:6.1f}   max {stats['max_ms']:6.1f} ms   "
            f"[{verdict}]"
        )
        print(
            f"{'':14}mean {stats['mean_ms']:6.1f} ms over {stats['n']} windows  "
            f"real-time factor {rtf:.2f}  peak VRAM {peak_gb:.2f} GB"
        )

    print(
        f"\ncold start: {report['levels'][0]['cold_start_ms']:.0f} ms on the first window "
        f"(CUDA context, cuDNN selection, lazy kernels) - once per process, not per call"
    )
    print("A real-time factor under 1.0 means the server keeps up with the call.")

    out = Path(args.out) if args.out else models_dir() / "reports" / "latency.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
