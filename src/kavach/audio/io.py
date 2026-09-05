"""Audio load/save/resample helpers, plus the spectral measurements used to *verify*
that codec degradation did what it claims.

The band-energy measurements are not decoration. "It sounds like a phone call" is a
subjective acceptance test; highband_ratio gives a number that either moves or does not,
and it is what the Phase 1 test suite asserts on.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO

import numpy as np
import soundfile as sf
import soxr
from scipy import signal as sps

TARGET_SR = 16000
TELEPHONY_SR = 8000
# G.711 and friends pass roughly 300-3400 Hz, then roll off. 4 kHz is the hard ceiling:
# nothing above it survives 8 kHz sampling at all. Measured on a synthetic harmonic
# probe, the chain attenuates the 3.4-4 kHz edge by 3-13 dB but removes everything
# above 4 kHz by 95-105 dB. The band above 4 kHz is therefore the honest "did the codec
# actually happen" metric, and it is where clean-audio spoof detectors find the
# vocoder artifacts they depend on.
TELEPHONY_PASSBAND_HZ = 3400.0
TELEPHONY_CUTOFF_HZ = 4000.0


def load_audio(
    path: str | Path | IO[bytes],
    target_sr: int | None = TARGET_SR,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Read any audio format (WAV, MP3, AAC, OGG, FLAC) as float32. Returns (samples, sample_rate).

    Accepts a path or an open binary stream. Supports soundfile natively with an
    automatic ffmpeg fallback for compressed MP3/AAC/M4A streams.
    """
    source = path if hasattr(path, "read") else str(path)
    try:
        data, sr = sf.read(source, dtype="float32", always_2d=True)
        audio = data.mean(axis=1) if mono else data
    except Exception:
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise
        if hasattr(path, "seek") and hasattr(path, "read"):
            path.seek(0)
            input_bytes = path.read()
            input_arg = ["-i", "pipe:0"]
        elif isinstance(path, (bytes, bytearray)):
            input_bytes = bytes(path)
            input_arg = ["-i", "pipe:0"]
        else:
            input_bytes = None
            input_arg = ["-i", str(path)]

        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-hide_banner",
            *input_arg,
            "-f",
            "f32le",
            "-ac",
            "1" if mono else "2",
            "-ar",
            str(target_sr or TARGET_SR),
            "-",
        ]
        proc = subprocess.run(cmd, input=input_bytes, capture_output=True, check=True)
        audio = np.frombuffer(proc.stdout, dtype=np.float32)
        sr = target_sr or TARGET_SR

    if target_sr is not None and sr != target_sr:
        audio = resample(audio, sr, target_sr)
        sr = target_sr
    return np.ascontiguousarray(audio, dtype=np.float32), sr


def save_audio(path: str | Path, x: np.ndarray, sample_rate: int, subtype: str = "PCM_16") -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), np.asarray(x, dtype=np.float32), sample_rate, subtype=subtype)
    return out


def resample(x: np.ndarray, sr_in: int, sr_out: int, quality: str = "VHQ") -> np.ndarray:
    """Band-limited resampling via soxr. VHQ because a sloppy resampler would add its own
    aliasing artifacts, which the detector would happily learn instead of the real ones."""
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    return np.asarray(soxr.resample(x, sr_in, sr_out, quality=quality), dtype=np.float32)


def duration_s(x: np.ndarray, sample_rate: int) -> float:
    return float(np.size(x) / sample_rate)


def _welch(x: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(1024, max(int(x.size), 1))
    freqs, psd = sps.welch(x, fs=sample_rate, nperseg=nperseg)
    return freqs, psd


def band_energy(x: np.ndarray, sample_rate: int, low: float, high: float) -> float:
    """Power in a frequency band, via Welch PSD."""
    if x.size == 0:
        return 0.0
    freqs, psd = _welch(np.asarray(x, dtype=np.float64), sample_rate)
    band = (freqs >= low) & (freqs < high)
    if not band.any():
        return 0.0
    return float(np.trapezoid(psd[band], freqs[band]))


def highband_ratio(x: np.ndarray, sample_rate: int, cutoff: float = TELEPHONY_CUTOFF_HZ) -> float:
    """Fraction of total power sitting above the telephony ceiling.

    A studio 16 kHz recording of speech puts a few percent up here. After an 8 kHz
    codec it is effectively zero, because the band no longer exists in the transmitted
    signal - only resampler ringing survives.
    """
    total = band_energy(x, sample_rate, 0.0, sample_rate / 2)
    if total <= 0:
        return 0.0
    return float(band_energy(x, sample_rate, cutoff, sample_rate / 2) / total)


def spectral_summary(x: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Compact before/after report for the degradation demo and tests.

    Three bands, because they behave differently and lumping them together hides
    the effect: the passband is preserved, the 3.4-4 kHz edge is rolled off, and
    everything above 4 kHz is destroyed outright.
    """
    arr = np.asarray(x, dtype=np.float32)
    nyquist = sample_rate / 2
    return {
        "duration_s": duration_s(arr, sample_rate),
        "rms": float(np.sqrt(np.mean(arr**2))) if arr.size else 0.0,
        "peak": float(np.max(np.abs(arr))) if arr.size else 0.0,
        "highband_ratio": highband_ratio(arr, sample_rate),
        "energy_passband": band_energy(arr, sample_rate, 300.0, TELEPHONY_PASSBAND_HZ),
        "energy_edge": band_energy(arr, sample_rate, TELEPHONY_PASSBAND_HZ, TELEPHONY_CUTOFF_HZ),
        "energy_above_cutoff": band_energy(arr, sample_rate, TELEPHONY_CUTOFF_HZ, nyquist),
    }
