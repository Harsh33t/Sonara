"""Silence forensics: what the noise floor between words looks like.

The theory: a real microphone in a real room never records nothing. Between words there
is room tone, breath, mouth noise, preamp hiss - structured, drifting, never identical
twice. Synthetic speech often has a noise floor that is too clean, too stationary, or
literally digital zero.

**What this module deliberately does not measure: how much silence there is.**

That distinction is the whole design, and it came out of a measurement rather than a
guess. On ASVspoof 2019 LA, `speech_ratio` separates bonafide from spoof at AUC 0.88 -
far stronger than any genuine voice-quality cue - because the corpus's bonafide files
simply carry more leading and trailing silence than its spoof files. It is a property of
how the corpus was assembled, not of how the audio was produced. A scorer keyed on it
would look superb in-domain and tell a real caller nothing, which is precisely the
failure mode Kavach exists to avoid.

So the features here describe the *character* of non-speech audio - its level, its
stability, its spectral shape - and never its duration or its proportion of the file.
Duration-shaped features live in prosody.py, where they are labelled and can be dropped.

That rule needed enforcing twice. `silence_frames` is a frame count, which is duration
under another name, and it sat in the modelled feature set until a per-feature AUC on real
data showed it separating the classes at 0.662 - more strongly than any actual noise-floor
measure. It is now a diagnostic. The genuine signal here is spectral: bonafide noise floors
are *less* flat than synthetic ones (flatness AUC 0.626 inverted), which is what room tone
against generated near-silence should look like.
"""

from __future__ import annotations

import numpy as np

from kavach.audio.io import TARGET_SR

FRAME_LENGTH = 512
HOP_LENGTH = 256

# Below roughly a third of a second of non-speech, these statistics are estimated from too
# few frames to mean anything, and a confident number from 3 frames is worse than none.
MIN_SILENCE_SAMPLES = 5000

# Floor for the dB conversion, about -100 dBFS. Real 16-bit audio cannot go below this,
# so it bounds the digital-zero case instead of returning -inf.
EPS = 1e-5

SILENCE_FEATURES = (
    "silence_level_db_mean", "silence_level_db_std", "silence_level_db_range",
    "silence_level_drift", "silence_stationarity",
    "silence_flatness_mean", "silence_flatness_std",
    "silence_centroid_hz", "silence_rolloff_hz",
    "silence_lf_ratio", "silence_hf_ratio",
    "silence_zcr_mean", "silence_zcr_std",
    "silence_digital_zero_ratio",
)

# Reported for diagnostics and never modelled. silence_frames is a frame count, which is
# duration wearing a different name: measured on the ASVspoof training split it separates
# the classes at AUC 0.662, more strongly than any genuine noise-floor feature, because
# bonafide files there simply contain more silence. It sat inside SILENCE_FEATURES until
# that measurement caught it - the test guarding this module banned "duration" and "pause"
# by name and a frame count slipped straight past.
SILENCE_DIAGNOSTICS = ("silence_frames",)


def _frame(x: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    if x.size < frame_length:
        return np.zeros((0, frame_length), dtype=np.float32)
    n_frames = 1 + (x.size - frame_length) // hop_length
    indices = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return x[indices]


def extract_silence_features(
    non_speech_audio: np.ndarray, sample_rate: int = TARGET_SR
) -> dict[str, float]:
    """Describe the noise floor of concatenated non-speech audio.

    Takes the audio directly rather than a VadResult so it can be fed either the VAD's
    non_speech_audio() or, in streaming, whatever the chunker has accumulated.
    """
    audio = np.asarray(non_speech_audio, dtype=np.float32).reshape(-1)
    features = dict.fromkeys(SILENCE_FEATURES + SILENCE_DIAGNOSTICS, 0.0)
    if audio.size < MIN_SILENCE_SAMPLES:
        return features

    # A real recording chain always dithers; exact zero means something wrote it, either
    # a synthesiser or a codec's priming/padding.
    features["silence_digital_zero_ratio"] = float(np.mean(audio == 0.0))

    frames = _frame(audio, FRAME_LENGTH, HOP_LENGTH)
    if frames.shape[0] < 3:
        features["silence_frames"] = float(frames.shape[0])
        return features
    features["silence_frames"] = float(frames.shape[0])

    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    level_db = 20.0 * np.log10(np.maximum(rms, EPS))

    features["silence_level_db_mean"] = float(np.mean(level_db))
    features["silence_level_db_std"] = float(np.std(level_db))
    features["silence_level_db_range"] = float(
        np.percentile(level_db, 95) - np.percentile(level_db, 5)
    )
    # Slope of level over time, in dB per second: a room drifts, a generated pad does not.
    seconds = np.arange(level_db.size) * (HOP_LENGTH / sample_rate)
    if seconds[-1] > 0:
        features["silence_level_drift"] = float(
            np.polyfit(seconds, level_db, 1)[0]
        )
    # Lag-1 autocorrelation of the level envelope. Near 1 means smoothly varying room
    # tone; near 0 means frame-independent noise, which is what a generator tends to emit.
    centred = level_db - level_db.mean()
    denominator = float(np.sum(centred**2))
    if denominator > 1e-12:
        features["silence_stationarity"] = float(
            np.sum(centred[:-1] * centred[1:]) / denominator
        )

    window = np.hanning(FRAME_LENGTH)
    spectrum = np.abs(np.fft.rfft(frames * window, axis=1)) + 1e-12
    freqs = np.fft.rfftfreq(FRAME_LENGTH, d=1.0 / sample_rate)
    power = spectrum**2
    total = power.sum(axis=1)

    # Geometric over arithmetic mean: 1.0 is white noise, low values mean tonal structure
    # such as mains hum or a resonant room.
    flatness = np.exp(np.mean(np.log(spectrum), axis=1)) / np.mean(spectrum, axis=1)
    features["silence_flatness_mean"] = float(np.mean(flatness))
    features["silence_flatness_std"] = float(np.std(flatness))

    features["silence_centroid_hz"] = float(np.mean((power * freqs).sum(axis=1) / total))
    cumulative = np.cumsum(power, axis=1) / total[:, None]
    rolloff_bin = np.argmax(cumulative >= 0.85, axis=1)
    features["silence_rolloff_hz"] = float(np.mean(freqs[rolloff_bin]))

    # Band ratios. Room rumble lives low; hiss lives high. A telephony path removes both
    # ends, so these are informative about the channel as well as the source - which is
    # why the scorer using them must be trained on degraded audio too.
    low = power[:, freqs < 300].sum(axis=1)
    high = power[:, freqs > 3400].sum(axis=1)
    features["silence_lf_ratio"] = float(np.mean(low / total))
    features["silence_hf_ratio"] = float(np.mean(high / total))

    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1)
    features["silence_zcr_mean"] = float(np.mean(zcr))
    features["silence_zcr_std"] = float(np.std(zcr))
    return features


def extract_silence_from_vad(
    audio: np.ndarray, vad_result, sample_rate: int = TARGET_SR
) -> dict[str, float]:
    """Convenience wrapper: pull the VAD-negative audio out and describe it."""
    if vad_result is None:
        return dict.fromkeys(SILENCE_FEATURES + SILENCE_DIAGNOSTICS, 0.0)
    return extract_silence_features(vad_result.non_speech_audio(audio), sample_rate)
