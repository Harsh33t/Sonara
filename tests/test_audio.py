"""Phase 1 tests: the codec chain, the streaming chunker, and the VAD partition.

These assert on measurements, not on vibes. The headline assertion is that every
telephony preset removes >40 dB above 4 kHz while leaving the passband roughly intact -
if that ever regresses, the whole differentiator is gone and everything downstream is
training on audio that never went through a phone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kavach.audio.chunker import StreamChunker, chunk_array
from kavach.audio.degrade import PRESETS, DegradationConfig, TelephonyDegrader, sample_config
from kavach.audio.impairments import apply_packet_loss, gilbert_elliott_mask
from kavach.audio.io import TARGET_SR, band_energy
from kavach.audio.vad import SileroVAD, complement

SR = TARGET_SR


@pytest.fixture(scope="module")
def speech_like() -> np.ndarray:
    """Harmonic-rich surrogate with real energy above 4 kHz for the codec to destroy."""
    t = np.arange(int(2.0 * SR), dtype=np.float32) / SR
    sig = np.zeros_like(t)
    for k in range(1, 60):
        sig += (1.0 / k) * np.sin(2 * np.pi * 120 * k * t)
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t)
    return (0.3 * sig * envelope).astype(np.float32)


# -- degradation ------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", sorted(PRESETS))
def test_preset_destroys_the_band_above_4khz(speech_like, preset_name):
    result = TelephonyDegrader(PRESETS[preset_name]).process_array(speech_like, SR, seed=7)
    assert result.stats["highband_suppression_db"] > 40.0, (
        f"{preset_name} only removed {result.stats['highband_suppression_db']:.1f} dB "
        "above 4 kHz - the codec stage is not doing its job"
    )


@pytest.mark.parametrize("preset_name", sorted(PRESETS))
def test_preset_preserves_the_passband(speech_like, preset_name):
    result = TelephonyDegrader(PRESETS[preset_name]).process_array(speech_like, SR, seed=7)
    assert result.stats["passband_suppression_db"] < 6.0, (
        f"{preset_name} attenuated 300-3400 Hz by "
        f"{result.stats['passband_suppression_db']:.1f} dB - speech should survive"
    )


def test_degradation_is_deterministic_under_a_seed(speech_like):
    cfg = PRESETS["voip_congested"]
    a = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=42)
    b = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=42)
    assert a.audio.shape == b.audio.shape
    assert np.array_equal(a.audio, b.audio)


def test_different_seeds_give_different_impairments(speech_like):
    cfg = PRESETS["voip_congested"]
    a = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=1)
    b = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=2)
    same_length = a.audio.size == b.audio.size
    assert not (same_length and np.array_equal(a.audio, b.audio))


def test_duration_is_approximately_preserved(speech_like):
    for name, cfg in PRESETS.items():
        result = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=3)
        expected = speech_like.size / SR
        assert abs(result.duration_s - expected) < 0.25, f"{name} warped duration too far"


def test_output_never_clips(speech_like):
    for cfg in PRESETS.values():
        result = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=5)
        assert np.max(np.abs(result.audio)) <= 1.0


def test_config_rejects_nonsense():
    with pytest.raises(ValueError):
        DegradationConfig(codec="not_a_codec")
    with pytest.raises(ValueError):
        DegradationConfig(packet_loss=1.5)
    with pytest.raises(ValueError):
        DegradationConfig(concealment="teleport")


def test_fingerprint_tracks_config_identity():
    a = DegradationConfig(codec="amr_nb", bitrate=5900)
    b = DegradationConfig(codec="amr_nb", bitrate=5900)
    c = DegradationConfig(codec="amr_nb", bitrate=12200)
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


def test_sampled_augmentation_configs_are_valid(speech_like):
    rng = np.random.default_rng(0)
    for _ in range(12):
        cfg = sample_config(rng, seed=11)
        result = TelephonyDegrader(cfg).process_array(speech_like, SR)
        assert result.audio.size > 0
        assert result.stats["highband_suppression_db"] > 40.0


# -- impairments ------------------------------------------------------------------


def test_gilbert_elliott_hits_its_target_rate():
    rng = np.random.default_rng(1234)
    mask = gilbert_elliott_mask(200_000, 0.05, 2.0, rng)
    assert abs(mask.mean() - 0.05) < 0.005


def test_gilbert_elliott_produces_bursts():
    rng = np.random.default_rng(1234)
    solo = gilbert_elliott_mask(200_000, 0.05, 1.0, rng)
    bursty = gilbert_elliott_mask(200_000, 0.05, 4.0, rng)

    def mean_run(mask):
        runs, cur = [], 0
        for v in mask:
            if v:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        return float(np.mean(runs)) if runs else 0.0

    assert mean_run(bursty) > 2.5 * mean_run(solo)


def test_zero_concealment_actually_silences_lost_frames(speech_like):
    rng = np.random.default_rng(0)
    out, mask = apply_packet_loss(
        speech_like, SR, loss_rate=0.3, concealment="zero", mean_burst_frames=1.0, rng=rng
    )
    assert mask.any()
    frame = int(SR * 0.02)
    lost = np.flatnonzero(mask)
    lost = lost[lost > 0]  # frame 0 has no predecessor and is handled separately
    assert np.allclose(out[lost[0] * frame : (lost[0] + 1) * frame], 0.0)


def test_no_loss_configured_means_no_frames_touched(speech_like):
    cfg = DegradationConfig(codec="g711_alaw", packet_loss=0.0)
    result = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=9)
    assert result.stats["measured_loss_rate"] == 0.0


# -- chunker ----------------------------------------------------------------------


def test_chunker_emits_expected_window_count():
    audio = np.arange(SR * 10, dtype=np.float32)
    chunks = chunk_array(audio, SR, window_s=2.0, hop_s=1.0, include_tail=False)
    # 10 s of audio, 2 s window, 1 s hop -> starts at 0..8 s inclusive
    assert len(chunks) == 9
    assert all(c.samples.size == 2 * SR for c in chunks)


def test_chunker_positions_are_exact():
    audio = np.arange(SR * 5, dtype=np.float32)
    chunks = chunk_array(audio, SR, window_s=2.0, hop_s=1.0, include_tail=False)
    for i, chunk in enumerate(chunks):
        assert chunk.start_sample == i * SR
        assert chunk.start_s == pytest.approx(float(i))
        assert chunk.end_s == pytest.approx(float(i + 2))


def test_chunker_content_matches_the_source():
    audio = np.arange(SR * 5, dtype=np.float32)
    for chunk in chunk_array(audio, SR, window_s=2.0, hop_s=1.0, include_tail=False):
        expected = audio[chunk.start_sample : chunk.start_sample + chunk.samples.size]
        assert np.array_equal(chunk.samples, expected)


def test_chunker_handles_ragged_pushes_identically_to_one_push():
    rng = np.random.default_rng(0)
    audio = rng.standard_normal(SR * 7).astype(np.float32)

    single = StreamChunker(SR, 2.0, 1.0)
    expected = single.push(audio)

    ragged = StreamChunker(SR, 2.0, 1.0)
    got = []
    pos = 0
    while pos < audio.size:
        n = int(rng.integers(1, 5000))
        got.extend(ragged.push(audio[pos : pos + n]))
        pos += n

    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert a.start_sample == b.start_sample
        assert np.array_equal(a.samples, b.samples)


def test_chunker_survives_a_burst_larger_than_capacity():
    chunker = StreamChunker(SR, 2.0, 1.0, capacity_windows=2)
    chunks = chunker.push(np.zeros(SR * 30, dtype=np.float32))
    assert len(chunks) > 0
    assert chunker.total_samples_seen == SR * 30


def test_chunker_ring_wraps_without_corruption():
    chunker = StreamChunker(SR, 1.0, 0.5, capacity_windows=2)
    audio = np.arange(SR * 20, dtype=np.float32)
    for chunk in chunker.push(audio):
        expected = audio[chunk.start_sample : chunk.start_sample + chunk.samples.size]
        assert np.array_equal(chunk.samples, expected), "ring buffer wrapped incorrectly"


def test_flush_pads_a_partial_tail_and_marks_it():
    chunker = StreamChunker(SR, 2.0, 1.0)
    chunker.push(np.ones(int(SR * 1.5), dtype=np.float32))
    tail = chunker.flush()
    assert tail is not None
    assert tail.is_partial
    assert tail.samples.size == 2 * SR


def test_flush_refuses_a_scrap_too_short_to_score():
    chunker = StreamChunker(SR, 2.0, 1.0)
    chunker.push(np.ones(int(SR * 0.2), dtype=np.float32))
    assert chunker.flush() is None


def test_chunker_rejects_hop_larger_than_window():
    with pytest.raises(ValueError):
        StreamChunker(SR, window_s=1.0, hop_s=2.0)


# -- VAD --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def speech_with_silence() -> np.ndarray:
    """Silence, speech, silence - so there is a real partition to find."""
    rng = np.random.default_rng(0)
    quiet = (rng.standard_normal(int(SR * 1.0)) * 1e-4).astype(np.float32)
    t = np.arange(int(SR * 1.5), dtype=np.float32) / SR
    voiced = np.zeros_like(t)
    for k in range(1, 25):
        voiced += (1.0 / k) * np.sin(2 * np.pi * 140 * k * t)
    voiced = (0.35 * voiced * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)
    return np.concatenate([quiet, voiced, quiet])


def test_complement_is_an_exact_partition():
    from kavach.audio.vad import Segment

    speech = [Segment(100, 200, SR), Segment(400, 500, SR)]
    gaps = complement(speech, 800, SR)
    covered = sum(s.end - s.start for s in speech) + sum(s.end - s.start for s in gaps)
    assert covered == 800
    for gap in gaps:
        for seg in speech:
            assert gap.end <= seg.start or gap.start >= seg.end


def test_vad_returns_both_sides_of_the_partition(speech_with_silence):
    result = SileroVAD().segment(speech_with_silence, SR)
    assert result.n_samples == speech_with_silence.size
    total = result.speech_duration_s + result.non_speech_duration_s
    assert total == pytest.approx(speech_with_silence.size / SR, abs=1e-6)


def test_vad_non_speech_audio_is_quieter_than_speech_audio(speech_with_silence):
    """Phase 3 silence forensics depends on this slice actually being the quiet part."""
    result = SileroVAD().segment(speech_with_silence, SR)
    if not result.speech or not result.non_speech:
        pytest.skip("VAD found no partition on the synthetic probe")
    speech_rms = float(np.sqrt(np.mean(result.speech_audio(speech_with_silence) ** 2)))
    quiet_rms = float(np.sqrt(np.mean(result.non_speech_audio(speech_with_silence) ** 2)))
    assert quiet_rms < speech_rms


def test_vad_handles_empty_input():
    result = SileroVAD().segment(np.zeros(0, dtype=np.float32), SR)
    assert result.speech == [] and result.non_speech == []


def test_degraded_speech_still_has_passband_energy(speech_with_silence):
    """Sanity: after the worst preset there is still something for the VAD to find."""
    result = TelephonyDegrader(PRESETS["mobile_amr_poor"]).process_array(
        speech_with_silence, SR, seed=4
    )
    assert band_energy(result.audio, result.sample_rate, 300.0, 3400.0) > 0.0


def test_load_audio_accepts_an_open_stream(tmp_path):
    """The serving upload path decodes a posted clip in memory, never to disk.

    `str()` on a file object yields its repr rather than a handle, so the stream case has
    to be recognised explicitly - it silently produced 'unreadable audio' otherwise.
    """
    import io as _io

    import numpy as np
    import soundfile as sf

    from kavach.audio.io import TARGET_SR, load_audio

    tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(TARGET_SR) / TARGET_SR)).astype("float32")
    path = tmp_path / "tone.wav"
    sf.write(path, tone, TARGET_SR)

    from_path, rate_a = load_audio(path)
    from_stream, rate_b = load_audio(_io.BytesIO(path.read_bytes()))

    assert rate_a == rate_b == TARGET_SR
    assert np.allclose(from_path, from_stream)


def test_spectral_noise_suppression(speech_like):
    from kavach.audio.impairments import apply_spectral_noise_suppression

    out = apply_spectral_noise_suppression(speech_like, SR, suppression_db=14.0)
    assert out.shape == speech_like.shape
    assert not np.isnan(out).any()
    assert np.max(np.abs(out)) <= 1.0


def test_automatic_gain_control(speech_like):
    from kavach.audio.impairments import apply_automatic_gain_control

    quiet_speech = speech_like * 0.01
    out = apply_automatic_gain_control(quiet_speech, SR, target_rms=0.1)
    assert out.shape == speech_like.shape
    assert np.sqrt(np.mean(out**2)) > np.sqrt(np.mean(quiet_speech**2))


def test_handset_acoustic_filter(speech_like):
    from kavach.audio.impairments import apply_handset_acoustic_filter

    out = apply_handset_acoustic_filter(speech_like, SR)
    assert out.shape == speech_like.shape
    assert not np.isnan(out).any()


def test_smartphone_presets(speech_like):
    from kavach.audio.degrade import SMARTPHONE_PRESETS, TelephonyDegrader

    for cfg in SMARTPHONE_PRESETS.values():
        res = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=42)
        assert res.audio.size > 0
        assert not np.isnan(res.audio).any()


def test_every_declared_bitrate_actually_encodes():
    """A bitrate a codec cannot open is a training crash waiting for the right draw.

    `sample_config` picks uniformly from `spec.bitrates`, so an entry ffmpeg rejects does
    not fail at import or on the first batch - it fails partway through an epoch, whenever
    that variant is first drawn for a real utterance. `ogg_vorbis` shipped with 128 kbps
    listed, which libvorbis refuses to open at 16 kHz mono, and it took down a run.

    Every codec here encodes at TARGET_SR mono, so that is what this checks.
    """
    import subprocess
    import tempfile

    import soundfile as sf

    from kavach.audio.codecs import CODECS, encode_cmd

    tmp = Path(tempfile.mkdtemp())
    src = tmp / "probe.wav"
    tone = (0.1 * np.random.default_rng(0).standard_normal(TARGET_SR)).astype(np.float32)
    sf.write(src, tone, TARGET_SR)

    broken = []
    for key, spec in CODECS.items():
        for bitrate in spec.bitrates or (spec.default_bitrate,):
            if bitrate is None:
                continue
            out = tmp / f"{key}_{bitrate}{spec.suffix}"
            done = subprocess.run(
                encode_cmd(spec, src, out, bitrate), capture_output=True, check=False
            )
            if done.returncode != 0 or not out.exists() or out.stat().st_size == 0:
                broken.append(f"{key}@{bitrate // 1000}k")
    assert not broken, f"declared bitrates that will not encode at {TARGET_SR} Hz mono: {broken}"


# -- RIR & Environmental Noise Tests ------------------------------------------


def test_generate_synthetic_rir_properties():
    from kavach.audio.impairments import generate_synthetic_rir

    rng = np.random.default_rng(123)
    rir = generate_synthetic_rir(SR, rt60_s=0.3, rng=rng)
    assert rir.size == int(0.3 * SR)
    assert np.max(np.abs(rir)) <= 1.0001
    assert not np.isnan(rir).any()

    # Direct path and early reflections carry significantly more energy than late tail
    early = rir[: int(0.05 * SR)]
    late = rir[-int(0.05 * SR) :]
    assert np.mean(early**2) > np.mean(late**2) * 5.0


def test_apply_room_reverberation(speech_like):
    from kavach.audio.impairments import apply_room_reverberation

    dry = speech_like.copy()
    wet = apply_room_reverberation(dry, SR, rt60_s=0.25, wet_ratio=0.4, rng=np.random.default_rng(42))

    assert wet.shape == dry.shape
    assert not np.array_equal(dry, wet)
    assert np.max(np.abs(wet)) <= 1.0
    assert not np.isnan(wet).any()

    # Zero wet ratio returns identical dry array
    zero_wet = apply_room_reverberation(dry, SR, rt60_s=0.25, wet_ratio=0.0)
    assert np.allclose(dry, zero_wet, atol=1e-5)


def test_generate_procedural_noise_types():
    from kavach.audio.impairments import generate_procedural_noise

    rng = np.random.default_rng(99)
    for ntype in ("babble", "street", "office", "white"):
        noise = generate_procedural_noise(int(1.0 * SR), SR, noise_type=ntype, rng=rng)
        assert noise.size == int(1.0 * SR)
        assert not np.isnan(noise).any()
        assert np.max(np.abs(noise)) <= 1.0
        assert np.mean(noise**2) > 1e-4


def test_apply_additive_noise_measures_accurate_snr():
    from kavach.audio.impairments import apply_additive_noise, generate_procedural_noise

    rng = np.random.default_rng(7)
    tone = (0.2 * np.sin(2 * np.pi * 440 * np.arange(int(2.0 * SR)) / SR)).astype(np.float32)
    noise = generate_procedural_noise(int(1.0 * SR), SR, noise_type="office", rng=rng)

    target_snr = 15.0
    # Additive noise with looping
    mixed = apply_additive_noise(tone, noise, target_snr_db=target_snr, rng=rng)
    assert mixed.size == tone.size
    assert np.max(np.abs(mixed)) <= 1.0

    # Effective noise component estimate
    noise_est = mixed - tone
    tone_power = float(np.mean(tone**2))
    noise_power = float(np.mean(noise_est**2))
    measured_snr = 10.0 * np.log10(tone_power / max(noise_power, 1e-12))
    assert abs(measured_snr - target_snr) < 1.5, f"Expected {target_snr} dB, got {measured_snr:.2f} dB"


def test_acoustic_presets_end_to_end(speech_like):
    from kavach.audio.degrade import ACOUSTIC_PRESETS, TelephonyDegrader

    for name, cfg in ACOUSTIC_PRESETS.items():
        res = TelephonyDegrader(cfg).process_array(speech_like, SR, seed=42)
        assert res.audio.size > 0, f"{name} produced empty audio"
        assert not np.isnan(res.audio).any(), f"{name} produced NaNs"
        assert np.max(np.abs(res.audio)) <= 1.0001, f"{name} clipped"
        desc = cfg.describe()
        assert len(desc) > 0

