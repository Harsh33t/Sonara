"""Prosody features: pitch, perturbation, energy and pause structure.

The premise, and its limits. Synthetic speech tends to be prosodically *too* regular:
vocoders and neural TTS produce pitch contours with less cycle-to-cycle perturbation than
a real larynx, and duration models produce pause structure that is more uniform than a
person talking. None of that is decisive on its own - a calm speaker reading text is also
regular - which is exactly why this is a *secondary* signal feeding Phase 4 fusion rather
than a detector in its own right.

Two honesty notes that must travel with any number computed here:

**These are frame-based approximations, not Praat's period-synchronous jitter and
shimmer.** Praat measures perturbation between consecutive glottal periods after pitch-
synchronous marking. We measure it between consecutive analysis frames of a pyin contour.
The two correlate but are not the same quantity, so the names carry a `_frame` suffix and
the values must never be reported as Praat jitter/shimmer.

**The yin backend's voicing gate is energy-based, and that couples two feature groups.**
pyin decides voicing probabilistically; yin has no confidence output, so voicing is
inferred from frame energy and pitch continuity. The energy features are then computed
over that mask, so they partly encode level structure rather than voice quality. On
ASVspoof this inflates them - `rms_cv` reads 0.675 AUC under pyin and 0.819 under yin -
because level structure there encodes the corpus's silence artefact. On In-the-Wild the
two backends agree within 0.03 AUC on average. Treat any energy feature's in-domain
strength as suspect for this reason as well as the corpus one.

**Telephony removes the fundamental.** An 8 kHz phone path passes roughly 300-3400 Hz,
and adult F0 sits at 85-255 Hz - below the passband. Pitch is still recoverable because
the harmonics survive and autocorrelation locks onto the period, but F0 tracking on
degraded audio is doing something harder than on studio audio, and its error rate is
higher. Any prosody scorer trained here must be trained on degraded audio too, for the
same reason the artifact model was.
"""

from __future__ import annotations

import numpy as np

from kavach.audio.io import TARGET_SR

# pyin needs frame_length >= 2 * sr / fmin to resolve the lowest period it is asked for.
# 65 Hz covers low male voices; 400 Hz covers high female and child voices without
# inviting octave errors from tracking a harmonic instead of the fundamental.
F0_MIN_HZ = 65.0
F0_MAX_HZ = 400.0
FRAME_LENGTH = 1024
HOP_LENGTH = 160  # 10 ms at 16 kHz

# Below this many voiced frames the perturbation measures are dominated by tracking
# error rather than by the speaker, so they are reported as unavailable instead.
MIN_VOICED_FRAMES = 10

F0_FEATURES = (
    "f0_mean",
    "f0_std",
    "f0_cv",
    "f0_range",
    "f0_iqr",
    "f0_delta_abs_mean",
    "f0_delta_std",
    "jitter_local_frame",
    "jitter_ddp_frame",
    "voiced_ratio",
    "voiced_prob_mean",
    "voiced_prob_std",
)
ENERGY_FEATURES = (
    "rms_mean",
    "rms_std",
    "rms_cv",
    "shimmer_local_frame",
    "shimmer_db_frame",
    "spectral_flatness_mean",
    "spectral_flatness_std",
)
PAUSE_FEATURES = (
    "pause_count",
    "pause_rate_per_min",
    "pause_mean_s",
    "pause_std_s",
    "pause_cv",
    "pause_max_s",
    "pause_ratio",
    "speech_ratio",
)
PROSODY_FEATURES = F0_FEATURES + ENERGY_FEATURES + PAUSE_FEATURES


def _safe_cv(values: np.ndarray) -> float:
    """Coefficient of variation. Scale-free, so it survives the peak normalisation the
    degradation chain applies - a plain std would partly measure our own gain staging."""
    mean = float(np.mean(values))
    return float(np.std(values) / mean) if abs(mean) > 1e-12 else 0.0


def _relative_perturbation(values: np.ndarray) -> float:
    """Mean absolute difference between consecutive values, divided by the mean.

    This is the frame-based stand-in for jitter (on F0) and shimmer (on amplitude).
    """
    if values.size < 2:
        return 0.0
    mean = float(np.mean(values))
    if abs(mean) < 1e-12:
        return 0.0
    return float(np.mean(np.abs(np.diff(values))) / mean)


def _voicing_from_energy_and_continuity(
    audio: np.ndarray, f0: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray]:
    """Voicing decision for the yin backend, which returns pitch but no confidence.

    Two cheap conditions stand in for pyin's probabilistic one: the frame must carry
    energy well above the utterance's own noise floor, and its pitch must be continuous
    with its neighbour. Octave jumps and pitch tracked out of silence both fail the
    second test, and those are the errors that corrupt perturbation measures.
    """
    import librosa

    rms = librosa.feature.rms(
        y=audio, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH, center=True
    )[0][: f0.size]
    if rms.size < f0.size:
        rms = np.pad(rms, (0, f0.size - rms.size))

    # Relative to this utterance's own median, so the gate survives the peak
    # normalisation the degradation chain applies.
    loud_enough = rms > max(float(np.median(rms)) * 0.25, 1e-5)

    in_range = (f0 >= F0_MIN_HZ) & (f0 <= F0_MAX_HZ) & np.isfinite(f0)
    ratio = np.ones_like(f0)
    ratio[1:] = np.where(f0[:-1] > 0, f0[1:] / np.maximum(f0[:-1], 1e-9), 1.0)
    continuous = (ratio > 0.8) & (ratio < 1.25)

    voiced = loud_enough & in_range & continuous
    # Confidence stand-in, so voiced_prob_* keep a defined meaning across backends.
    confidence = np.where(voiced, np.clip(rms / (np.max(rms) + 1e-12), 0.0, 1.0), 0.0)
    return voiced, confidence


def extract_f0_features(
    audio: np.ndarray, sample_rate: int = TARGET_SR, method: str = "yin"
) -> tuple[dict[str, float], np.ndarray]:
    """Pitch contour statistics. Returns (features, voiced_flag) for reuse downstream.

    Two backends, and the choice is a measured one rather than a preference:

    `pyin` returns a per-frame voicing probability and costs ~600 ms per 4 s utterance.
    `yin` costs ~11 ms - 60x less - but returns pitch with no confidence, so voicing is
    decided by energy and continuity instead.

    yin is the default because pyin's extra accuracy did not buy transferable signal.
    Of the 27 prosody features, only 4 separate the classes above chance on *both*
    ASVspoof and In-the-Wild, and only one of those depends on F0 at all. Paying 60x for
    a per-frame voicing probability to compute features that do not generalise is not a
    trade worth making at corpus scale. Pass method="pyin" when analysing a handful of
    utterances closely.
    """
    import librosa

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size < FRAME_LENGTH:
        return dict.fromkeys(F0_FEATURES, 0.0), np.zeros(0, dtype=bool)

    if method == "pyin":
        f0, voiced_flag, voiced_prob = librosa.pyin(
            audio,
            fmin=F0_MIN_HZ,
            fmax=F0_MAX_HZ,
            sr=sample_rate,
            frame_length=FRAME_LENGTH,
            hop_length=HOP_LENGTH,
        )
        f0 = np.nan_to_num(np.asarray(f0, dtype=np.float64))
    elif method == "yin":
        f0 = np.asarray(
            librosa.yin(
                audio,
                fmin=F0_MIN_HZ,
                fmax=F0_MAX_HZ,
                sr=sample_rate,
                frame_length=FRAME_LENGTH,
                hop_length=HOP_LENGTH,
            ),
            dtype=np.float64,
        )
        voiced_flag, voiced_prob = _voicing_from_energy_and_continuity(audio, f0, sample_rate)
    else:
        raise ValueError(f"unknown f0 method {method!r}; expected 'yin' or 'pyin'")

    voiced_flag = np.asarray(voiced_flag, dtype=bool)
    voiced = f0[: voiced_flag.size][voiced_flag]
    voiced = voiced[np.isfinite(voiced) & (voiced > 0)]

    features = dict.fromkeys(F0_FEATURES, 0.0)
    features["voiced_ratio"] = float(voiced_flag.mean()) if voiced_flag.size else 0.0
    features["voiced_prob_mean"] = float(np.nanmean(voiced_prob)) if voiced_prob.size else 0.0
    features["voiced_prob_std"] = float(np.nanstd(voiced_prob)) if voiced_prob.size else 0.0

    if voiced.size < MIN_VOICED_FRAMES:
        return features, voiced_flag

    deltas = np.diff(voiced)
    features.update(
        f0_mean=float(np.mean(voiced)),
        f0_std=float(np.std(voiced)),
        f0_cv=_safe_cv(voiced),
        f0_range=float(np.percentile(voiced, 95) - np.percentile(voiced, 5)),
        f0_iqr=float(np.percentile(voiced, 75) - np.percentile(voiced, 25)),
        f0_delta_abs_mean=float(np.mean(np.abs(deltas))),
        f0_delta_std=float(np.std(deltas)),
        jitter_local_frame=_relative_perturbation(voiced),
        # Second-order perturbation: how much the *change* in pitch itself jitters.
        jitter_ddp_frame=_relative_perturbation(np.abs(deltas)) if deltas.size > 1 else 0.0,
    )
    return features, voiced_flag


def extract_energy_features(
    audio: np.ndarray, voiced_flag: np.ndarray | None = None, sample_rate: int = TARGET_SR
) -> dict[str, float]:
    """Frame energy statistics, restricted to voiced frames where one is available.

    Shimmer over silence measures the noise floor, not the voice, so the voiced mask from
    the F0 pass is reused rather than recomputed.
    """
    import librosa

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    features = dict.fromkeys(ENERGY_FEATURES, 0.0)
    if audio.size < FRAME_LENGTH:
        return features

    rms = librosa.feature.rms(
        y=audio, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH, center=True
    )[0]
    flatness = librosa.feature.spectral_flatness(
        y=audio, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH, center=True
    )[0]

    features["spectral_flatness_mean"] = float(np.mean(flatness))
    features["spectral_flatness_std"] = float(np.std(flatness))

    if voiced_flag is not None and voiced_flag.size:
        mask = (
            voiced_flag[: rms.size]
            if voiced_flag.size >= rms.size
            else np.pad(voiced_flag, (0, rms.size - voiced_flag.size), constant_values=False)
        )
        selected = rms[mask]
    else:
        selected = rms
    selected = selected[selected > 0]

    if selected.size < MIN_VOICED_FRAMES:
        return features

    features.update(
        rms_mean=float(np.mean(selected)),
        rms_std=float(np.std(selected)),
        rms_cv=_safe_cv(selected),
        shimmer_local_frame=_relative_perturbation(selected),
        # In dB, the measure most comparable to what the phonetics literature reports.
        shimmer_db_frame=float(np.mean(np.abs(np.diff(20.0 * np.log10(selected))))),
    )
    return features


def extract_pause_features(vad_result, total_duration_s: float | None = None) -> dict[str, float]:
    """Pause structure from a VadResult.

    Kept separate from the F0 pass because it needs the VAD and the F0 pass does not;
    a caller scoring a stream already has the VadResult and should not pay for pitch
    tracking to get pause statistics.
    """
    features = dict.fromkeys(PAUSE_FEATURES, 0.0)
    if vad_result is None:
        return features

    total = total_duration_s
    if total is None:
        total = vad_result.n_samples / vad_result.sample_rate if vad_result.sample_rate else 0.0
    if total <= 0:
        return features

    # Leading and trailing silence are recording artefacts, not conversational pauses;
    # an inter-word pause is one bounded by speech on both sides.
    speech = sorted(vad_result.speech, key=lambda s: s.start)
    internal = [
        p
        for p in vad_result.non_speech
        if speech and p.start > speech[0].start and p.end < speech[-1].end
    ]
    durations = np.array([p.duration_s for p in internal], dtype=np.float64)

    features["speech_ratio"] = float(vad_result.speech_ratio)
    features["pause_ratio"] = float(durations.sum() / total) if durations.size else 0.0
    features["pause_count"] = float(durations.size)
    features["pause_rate_per_min"] = float(durations.size / (total / 60.0))
    if durations.size:
        features.update(
            pause_mean_s=float(np.mean(durations)),
            pause_std_s=float(np.std(durations)),
            pause_cv=_safe_cv(durations),
            pause_max_s=float(np.max(durations)),
        )
    return features


def extract_prosody(
    audio: np.ndarray, sample_rate: int = TARGET_SR, vad_result=None, method: str = "yin"
) -> dict[str, float]:
    """All prosody features for one utterance, in a fixed key order.

    The key set never varies with the input, so a feature matrix built from many
    utterances has stable columns even when some are silent or unvoiced.
    """
    f0_features, voiced_flag = extract_f0_features(audio, sample_rate, method)
    energy = extract_energy_features(audio, voiced_flag, sample_rate)
    duration = len(np.asarray(audio).reshape(-1)) / sample_rate if sample_rate else 0.0
    pauses = extract_pause_features(vad_result, duration)
    merged = {**f0_features, **energy, **pauses}
    return {key: float(merged[key]) for key in PROSODY_FEATURES}
