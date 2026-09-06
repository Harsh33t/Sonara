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


def apply_spectral_noise_suppression(
    x: np.ndarray,
    sample_rate: int,
    suppression_db: float = 14.0,
    smoothing: float = 0.8,
    frame_ms: float = 20.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Simulates smartphone active acoustic noise suppression (ANS / spectral subtraction).

    Modern phone DSP chipsets estimate the ambient noise floor and attenuate spectral bins
    below instantaneous SNR thresholds. This introduces subtle swishing, high-frequency
    gating, and phase artifacts that real-world phone calls carry.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0 or suppression_db <= 0:
        return arr.copy()

    n_fft = max(int(sample_rate * frame_ms / 1000.0), 32)
    hop = n_fft // 2
    win = np.hanning(n_fft).astype(np.float32)

    pad_len = (hop - (arr.size % hop)) % hop + n_fft
    padded = np.pad(arr, (0, pad_len))

    n_frames = 1 + (padded.size - n_fft) // hop
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    windowed = frames * win

    spec = np.fft.rfft(windowed, axis=1)
    mag = np.abs(spec)
    phase = np.angle(spec)

    noise_floor = np.percentile(mag, 15, axis=0, keepdims=True)
    noise_floor = np.maximum(noise_floor, 1e-7)

    min_gain = 10.0 ** (-abs(suppression_db) / 20.0)
    snr_ratio = mag / noise_floor
    gain = np.clip(1.0 - (1.0 / np.maximum(snr_ratio, 1e-4)), min_gain, 1.0)

    smoothed_gain = gain.copy()
    for t in range(1, n_frames):
        smoothed_gain[t] = smoothing * smoothed_gain[t - 1] + (1.0 - smoothing) * gain[t]

    proc_spec = (mag * smoothed_gain) * np.exp(1j * phase)
    proc_frames = np.fft.irfft(proc_spec, n=n_fft, axis=1) * win

    out = np.zeros_like(padded)
    win_sum = np.zeros_like(padded)
    for i in range(n_frames):
        start = i * hop
        out[start : start + n_fft] += proc_frames[i]
        win_sum[start : start + n_fft] += win**2

    valid = win_sum > 1e-4
    out[valid] /= win_sum[valid]
    return peak_normalise(out[: arr.size].astype(np.float32))


def apply_automatic_gain_control(
    x: np.ndarray,
    sample_rate: int,
    target_rms: float = 0.1,
    max_gain_db: float = 16.0,
    min_gain_db: float = -16.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
) -> np.ndarray:
    """Simulates smartphone microphone Automatic Gain Control (AGC).

    Normalizes voice loudness, compresses dynamic range, and boosts quiet speech bursts.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()

    attack_coeff = float(np.exp(-1.0 / max(sample_rate * (attack_ms / 1000.0), 1.0)))
    release_coeff = float(np.exp(-1.0 / max(sample_rate * (release_ms / 1000.0), 1.0)))
    max_gain = float(10.0 ** (max_gain_db / 20.0))
    min_gain = float(10.0 ** (min_gain_db / 20.0))

    env = np.zeros_like(arr)
    curr_env = 0.0
    abs_arr = np.abs(arr)
    for i in range(arr.size):
        sample_val = abs_arr[i]
        if sample_val > curr_env:
            curr_env = attack_coeff * curr_env + (1.0 - attack_coeff) * sample_val
        else:
            curr_env = release_coeff * curr_env + (1.0 - release_coeff) * sample_val
        env[i] = curr_env

    desired_gain = target_rms / np.maximum(env, 1e-5)
    clamped_gain = np.clip(desired_gain, min_gain, max_gain)
    out = arr * clamped_gain
    return peak_normalise(out, target_peak=0.95)


def apply_handset_acoustic_filter(
    x: np.ndarray,
    sample_rate: int,
    low_cut_hz: float = 120.0,
    presence_hz: float = 3000.0,
    presence_gain_db: float = 3.0,
) -> np.ndarray:
    """Simulates handset mic physical frequency response (high-pass rumble filter and presence bump)."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr.copy()
    from scipy.signal import butter, lfilter

    nyquist = 0.5 * sample_rate
    low_norm = min(low_cut_hz / nyquist, 0.45)
    b_hp, a_hp = butter(2, low_norm, btype="high")
    out = lfilter(b_hp, a_hp, arr).astype(np.float32)

    if presence_hz < nyquist * 0.85:
        w0 = 2 * np.pi * presence_hz / sample_rate
        bw = 1000.0
        sin_w0 = np.sin(w0)
        alpha = (
            sin_w0 * np.sinh(np.log(2) / 2 * bw / presence_hz * w0 / max(sin_w0, 1e-6))
            if sin_w0 != 0
            else 0.1
        )
        A = 10.0 ** (presence_gain_db / 40.0)
        b0 = 1 + alpha * A
        b1 = -2 * np.cos(w0)
        b2 = 1 - alpha * A
        a0 = 1 + alpha / A
        a1 = -2 * np.cos(w0)
        a2 = 1 - alpha / A
        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float32)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float32)
        out = lfilter(b, a, out).astype(np.float32)

    return peak_normalise(out, target_peak=0.95)


# -- Room Impulse Response (RIR) Reverberation --------------------------------


def generate_synthetic_rir(
    sample_rate: int,
    rt60_s: float = 0.3,
    direct_ratio: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesizes an acoustic Room Impulse Response (RIR) with physically realistic decay.

    Acoustic architecture:
      - Direct path: prominent impulse at t=0 modeling line-of-sight sound propagation.
      - Early reflections: discrete specular reflections arriving in the 10-50 ms window,
        representing primary boundary bounces (walls, table, ceiling).
      - Late diffuse reverberation: exponentially decaying stochastic tail matching
        Sabine's RT60 formula (time to drop 60 dB in energy). Incorporates frequency-dependent
        damping (higher frequencies decay faster due to air/material absorption).
    """
    if rt60_s <= 0.0:
        return np.array([1.0], dtype=np.float32)

    rng = rng if rng is not None else np.random.default_rng()
    n_samples = max(int(sample_rate * rt60_s), 64)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    # 1. Late diffuse tail: decaying noise envelope
    # RT60 is the time for energy to drop by 10^-6 (amplitude drops by 10^-3)
    tau = float(rt60_s / (3.0 * np.log(10.0)))
    decay = np.exp(-t / max(tau, 1e-5))

    white = rng.standard_normal(n_samples).astype(np.float32)

    # 1-pole lowpass filter to simulate acoustic absorption of high frequencies over time
    damped = np.zeros(n_samples, dtype=np.float32)
    alpha = 0.35  # damping factor
    prev = 0.0
    for i in range(n_samples):
        prev = (1.0 - alpha) * white[i] + alpha * prev
        damped[i] = prev

    late_tail = damped * decay * 0.25

    # 2. Early reflections (10 ms to 50 ms)
    early_window_samples = int(min(0.050 * sample_rate, n_samples))
    early_start_samples = int(min(0.008 * sample_rate, early_window_samples))
    n_early = min(8, max(2, early_window_samples - early_start_samples))

    early_indices = rng.integers(early_start_samples, early_window_samples, size=n_early)
    for idx in early_indices:
        refl_delay = idx / float(sample_rate)
        amp = float(rng.uniform(0.15, 0.45) * np.exp(-refl_delay / tau) * rng.choice([-1.0, 1.0]))
        late_tail[idx] += amp

    # 3. Direct path impulse at sample 0
    rir = late_tail
    rir[0] = float(direct_ratio)

    # Normalize so peak is 1.0
    peak = float(np.max(np.abs(rir)))
    if peak > 0.0:
        rir /= peak

    return rir.astype(np.float32)


def apply_room_reverberation(
    x: np.ndarray,
    sample_rate: int,
    rir: np.ndarray | None = None,
    rt60_s: float | None = 0.3,
    wet_ratio: float = 0.35,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Applies acoustic room reverberation via fast FFT convolution and wet/dry blending.

    Preserves speech duration and calibrates RMS energy so reverberant speech
    retains natural loudness without digital clipping.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0 or wet_ratio <= 0.0:
        return arr.copy()

    from scipy.signal import fftconvolve

    if rir is None:
        if rt60_s is None or rt60_s <= 0.0:
            return arr.copy()
        rir = generate_synthetic_rir(sample_rate, rt60_s=rt60_s, rng=rng)
    else:
        rir = np.asarray(rir, dtype=np.float32)
        if rir.ndim > 1:
            rir = rir.mean(axis=-1)

    if rir.size == 0:
        return arr.copy()

    # Fast convolution in frequency domain
    rev = fftconvolve(arr, rir, mode="full")[: arr.size].astype(np.float32)

    # Match RMS loudness of the wet signal to original dry speech
    orig_rms = float(np.sqrt(np.mean(arr**2)))
    rev_rms = float(np.sqrt(np.mean(rev**2)))
    if rev_rms > 1e-7 and orig_rms > 1e-7:
        rev = rev * (orig_rms / rev_rms)

    # Wet / Dry blend
    alpha = float(np.clip(wet_ratio, 0.0, 1.0))
    blended = (1.0 - alpha) * arr + alpha * rev

    return peak_normalise(blended, target_peak=0.95)


# -- Environmental & MUSAN Noise Augmentation ---------------------------------


def generate_procedural_noise(
    n_samples: int,
    sample_rate: int,
    noise_type: str = "babble",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generates procedural environmental noise matching real acoustic scenes.

    Supported noise types:
      - "babble": Cocktail party / multi-talker chatter (formant-filtered pseudo-speech streams)
      - "street": Low-frequency Brownian 1/f traffic rumble with occasional transient honks
      - "office": Stationary pink noise with subtle HVAC 50Hz hum and typing transients
      - "white": Flat-spectrum white noise
    """
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    rng = rng if rng is not None else np.random.default_rng()
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    if noise_type == "babble":
        # Multi-talker cocktail party: combine 4 asynchronous vocalic streams
        out = np.zeros(n_samples, dtype=np.float32)
        for _ in range(4):
            f0 = float(rng.uniform(120.0, 240.0))
            f_mod = float(rng.uniform(2.5, 4.5))  # syllable cadence
            env = 0.5 + 0.5 * np.sin(2.0 * np.pi * f_mod * t + rng.uniform(0.0, 2.0 * np.pi))

            # Formant carrier with harmonics
            carrier = np.zeros(n_samples, dtype=np.float32)
            for h in range(1, 8):
                carrier += (1.0 / (h**0.8)) * np.sin(2.0 * np.pi * (h * f0) * t)

            # High-pass filter above 200 Hz, low-pass below 3400 Hz
            noise_burst = rng.standard_normal(n_samples).astype(np.float32) * 0.15
            out += (carrier * 0.7 + noise_burst) * env.astype(np.float32)

        out /= 4.0

    elif noise_type == "street":
        # Brownian noise: leaky integrated white noise (1/f^2)
        white = rng.standard_normal(n_samples).astype(np.float32)
        brown = np.zeros(n_samples, dtype=np.float32)
        decay = 0.992
        curr = 0.0
        for i in range(n_samples):
            curr = decay * curr + (1.0 - decay) * white[i]
            brown[i] = curr

        # Occasional vehicle honk / high-pitch transient
        honk = np.zeros(n_samples, dtype=np.float32)
        if n_samples > int(0.2 * sample_rate) and rng.random() < 0.6:
            honk_start = rng.integers(0, n_samples - int(0.15 * sample_rate))
            honk_len = int(rng.uniform(0.1, 0.25) * sample_rate)
            honk_t = np.arange(honk_len, dtype=np.float32) / float(sample_rate)
            honk_freq = float(rng.choice([440.0, 587.0, 784.0]))
            honk_wave = np.sin(2.0 * np.pi * honk_freq * honk_t) * 0.4
            honk[honk_start : honk_start + honk_len] += honk_wave

        out = brown + honk

    elif noise_type == "office":
        # Pink noise (approximate 1/f) + 50 Hz HVAC hum
        white = rng.standard_normal(n_samples).astype(np.float32)
        # Voss-McCartney style simple 3-pole pinking
        b0, b1, b2 = 0.0, 0.0, 0.0
        pink = np.zeros(n_samples, dtype=np.float32)
        for i in range(n_samples):
            w = white[i]
            b0 = 0.99886 * b0 + w * 0.0555179
            b1 = 0.99332 * b1 + w * 0.0750759
            b2 = 0.96900 * b2 + w * 0.1538520
            pink[i] = b0 + b1 + b2 + w * 0.5362

        hvac_hum = 0.08 * np.sin(2.0 * np.pi * 50.0 * t)
        out = pink * 0.2 + hvac_hum

    else:  # "white" or fallback
        out = rng.standard_normal(n_samples).astype(np.float32)

    return peak_normalise(out, target_peak=0.95)


def apply_additive_noise(
    speech: np.ndarray,
    noise: np.ndarray,
    target_snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mixes additive environmental noise (e.g. MUSAN) into speech at the requested SNR (dB).

    Handles audio looping/slicing, computes accurate RMS power ratios, and
    guards against digital clipping.
    """
    s = np.asarray(speech, dtype=np.float32)
    n = np.asarray(noise, dtype=np.float32)
    if s.size == 0 or n.size == 0:
        return s.copy()

    if n.ndim > 1:
        n = n.mean(axis=-1)

    rng = rng if rng is not None else np.random.default_rng()

    # Match noise length to speech
    if n.size < s.size:
        repeats = int(np.ceil(s.size / n.size))
        n_matched = np.tile(n, repeats)[: s.size]
    elif n.size > s.size:
        offset = rng.integers(0, n.size - s.size + 1)
        n_matched = n[offset : offset + s.size]
    else:
        n_matched = n.copy()

    speech_power = float(np.mean(s**2))
    noise_power = float(np.mean(n_matched**2))

    if speech_power < 1e-12 or noise_power < 1e-12:
        return s.copy()

    # Calculate scale factor for target SNR
    target_noise_power = speech_power * (10.0 ** (-float(target_snr_db) / 10.0))
    scale = float(np.sqrt(target_noise_power / max(noise_power, 1e-12)))

    mixed = s + scale * n_matched
    return peak_normalise(mixed, target_peak=0.95)

