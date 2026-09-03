"""Network impairments applied in the PCM domain: packet loss, jitter, noise.

Scope note, stated plainly because it matters for how results are read: loss is
simulated as *frame erasure on decoded PCM*, not as erasure of the codec bitstream.
True bitstream erasure would also corrupt the decoder's internal predictor state,
which for CELP codecs (AMR-NB, GSM) produces a somewhat different artifact signature.
PCM-domain erasure with concealment is the standard approximation and is what the
loss-concealment literature models; it is not the real thing. Do not describe it as
bitstream-level loss in the write-up.

Everything here is pure numpy and deterministic given a seeded Generator, so the
degradation of a given file is exactly reproducible.
"""

from __future__ import annotations

import numpy as np

CONCEALMENT_MODES = ("zero", "repeat", "fade")


def _frame_bounds(n_samples: int, frame_len: int) -> list[tuple[int, int]]:
    return [(s, min(s + frame_len, n_samples)) for s in range(0, n_samples, frame_len)]


def gilbert_elliott_mask(
    n_frames: int,
    loss_rate: float,
    mean_burst_frames: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bursty loss pattern via a two-state Gilbert-Elliott chain.

    Real IP networks lose packets in bursts, not independently, and a burst of three
    lost frames sounds nothing like three isolated losses. Returns a bool array where
    True means "this frame was lost".

    mean_burst_frames = 1 makes the model degenerate to i.i.d. Bernoulli loss.
    """
    if loss_rate <= 0 or n_frames <= 0:
        return np.zeros(max(n_frames, 0), dtype=bool)
    loss_rate = float(np.clip(loss_rate, 0.0, 0.95))
    mean_burst = max(float(mean_burst_frames), 1.0)

    r = 1.0 / mean_burst  # P(bad -> good)
    p = r * loss_rate / max(1.0 - loss_rate, 1e-6)  # P(good -> bad)
    p = float(np.clip(p, 0.0, 1.0))

    mask = np.zeros(n_frames, dtype=bool)
    in_bad = rng.random() < loss_rate
    for i in range(n_frames):
        mask[i] = in_bad
        transition = rng.random()
        in_bad = transition >= r if in_bad else transition < p
    return mask


def _crossfade_edges(segment: np.ndarray, fade_len: int) -> np.ndarray:
    """Raised-cosine ramps so concealment does not introduce click artifacts of its own."""
    if fade_len <= 0 or segment.size == 0:
        return segment
    fade_len = min(fade_len, segment.size)
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade_len, dtype=np.float32)))
    out = segment.copy()
    out[:fade_len] *= ramp
    out[-fade_len:] *= ramp[::-1]
    return out


def apply_packet_loss(
    x: np.ndarray,
    sample_rate: int,
    loss_rate: float,
    frame_ms: float = 20.0,
    mean_burst_frames: float = 2.0,
    concealment: str = "fade",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Erase frames and conceal them. Returns (audio, per-frame loss mask).

    concealment:
      "zero"   - drop to silence. What an endpoint with no PLC does. Most audible.
      "repeat" - repeat the previous frame verbatim. Classic cheap PLC.
      "fade"   - repeat the previous frame attenuated and crossfaded. Closest to
                 what a real handset does, and the default.
    """
    if concealment not in CONCEALMENT_MODES:
        raise ValueError(f"concealment must be one of {CONCEALMENT_MODES}, got {concealment!r}")
    rng = rng if rng is not None else np.random.default_rng()
    out = np.asarray(x, dtype=np.float32).copy()
    frame_len = max(round(sample_rate * frame_ms / 1000.0), 1)
    bounds = _frame_bounds(out.size, frame_len)
    mask = gilbert_elliott_mask(len(bounds), loss_rate, mean_burst_frames, rng)
    fade_len = max(int(0.002 * sample_rate), 1)  # 2 ms

    consecutive = 0
    for idx, (start, end) in enumerate(bounds):
        if not mask[idx]:
            consecutive = 0
            continue
        consecutive += 1
        span = end - start
        if concealment == "zero" or start == 0:
            out[start:end] = 0.0
            continue
        prev = out[max(start - span, 0) : start]
        if prev.size < span:
            prev = np.pad(prev, (span - prev.size, 0))
        if concealment == "repeat":
            out[start:end] = prev[:span]
        else:
            # Real PLC decays fast: consecutive losses attenuate toward silence.
            gain = float(0.6**consecutive)
            out[start:end] = _crossfade_edges(prev[:span].copy(), fade_len) * gain
    return out, mask


def apply_jitter(
    x: np.ndarray,
    sample_rate: int,
    warp_rate: float,
    frame_ms: float = 20.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Jitter-buffer adaptation: occasional frame duplication or deletion.

    A real adaptive jitter buffer does not deliver a perfectly uniform stream; when it
    under- or over-runs it stretches or compresses by whole frames. Those small timing
    discontinuities are the artifact worth modelling. warp_rate is the probability per
    frame of a warp event, so the output length varies slightly around the input length.
    """
    rng = rng if rng is not None else np.random.default_rng()
    if warp_rate <= 0:
        return np.asarray(x, dtype=np.float32)
    frame_len = max(round(sample_rate * frame_ms / 1000.0), 1)
    fade_len = max(int(0.002 * sample_rate), 1)
    pieces: list[np.ndarray] = []
    for start, end in _frame_bounds(x.size, frame_len):
        frame = np.asarray(x[start:end], dtype=np.float32)
        if rng.random() >= warp_rate:
            pieces.append(frame)
            continue
        if rng.random() < 0.5:
            continue  # buffer overrun: frame discarded
        pieces.append(frame)  # buffer underrun: frame played out twice
        pieces.append(_crossfade_edges(frame.copy(), fade_len))
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def _active_rms(x: np.ndarray, percentile: float = 60.0) -> float:
    """RMS over the louder part of the signal, so leading silence does not skew SNR."""
    if x.size == 0:
        return 0.0
    frame = max(x.size // 100, 1)
    usable = (x.size // frame) * frame
    if usable == 0:
        return float(np.sqrt(np.mean(x**2)))
    energies = np.sqrt(np.mean(x[:usable].reshape(-1, frame) ** 2, axis=1))
    threshold = np.percentile(energies, percentile)
    active = energies[energies >= threshold]
    return float(active.mean()) if active.size else float(energies.mean())


def add_line_noise(
    x: np.ndarray,
    sample_rate: int,
    snr_db: float | None,
    hum_db: float | None = None,
    hum_freq: float = 50.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Additive white noise at a target SNR, plus optional mains hum.

    hum_freq defaults to 50 Hz because that is Indian mains frequency; analogue
    last-mile lines pick it up and it survives the codec as a low-frequency tone.
    """
    rng = rng if rng is not None else np.random.default_rng()
    out = np.asarray(x, dtype=np.float32).copy()
    signal_rms = _active_rms(out)
    if signal_rms <= 0:
        return out

    if snr_db is not None:
        noise_rms = signal_rms / (10 ** (snr_db / 20.0))
        out += rng.normal(0.0, noise_rms, size=out.shape).astype(np.float32)

    if hum_db is not None:
        hum_rms = signal_rms / (10 ** (abs(hum_db) / 20.0))
        t = np.arange(out.size, dtype=np.float32) / sample_rate
        phase = float(rng.random() * 2 * np.pi)
        hum = np.sqrt(2.0) * hum_rms * np.sin(2 * np.pi * hum_freq * t + phase)
        out += hum.astype(np.float32)
    return out


def peak_normalise(x: np.ndarray, target_peak: float = 0.97) -> np.ndarray:
    """Guard against clipping after additive stages, without changing dynamics."""
    arr = np.asarray(x, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak <= target_peak or peak == 0.0:
        return arr
    return np.asarray(arr * (target_peak / peak), dtype=np.float32)
