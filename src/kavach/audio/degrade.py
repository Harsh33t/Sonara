"""TelephonyDegrader: turn studio audio into audio that has genuinely been through a phone.

This is Kavach's differentiator and it is built before any model code. Published
anti-spoofing systems report >98% on clean audio and collapse on telephony because an
8 kHz codec destroys the high-frequency vocoder artifacts they key on. Training and
evaluating through this chain is the whole point.

Signal path, ordered to match physical reality:

    input (any sr)
      -> resample to 16 kHz
      -> analogue line noise + mains hum      (acoustic/analogue side, pre-codec)
      -> ffmpeg encode to codec bitstream @ 8 kHz
      -> ffmpeg decode back to PCM @ 8 kHz
      -> packet loss with concealment          (network side, see impairments.py caveat)
      -> jitter-buffer warp
      -> resample to 16 kHz output

Noise goes in before the codec because that is where it happens on a real line, and
because a CELP codec's response to noisy input is itself part of the artifact signature.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from kavach.audio import impairments as imp
from kavach.audio.codecs import CODECS, DEFAULT_CODEC, decode_cmd, encode_cmd, get_codec
from kavach.audio.io import TARGET_SR, load_audio, resample, save_audio, spectral_summary


@dataclass(frozen=True)
class DegradationConfig:
    """One fully-specified telephony path. Frozen so it can be hashed for caching."""

    codec: str = DEFAULT_CODEC
    bitrate: int | None = None
    packet_loss: float = 0.0
    mean_burst_frames: float = 2.0
    concealment: str = "fade"
    jitter_rate: float = 0.0
    snr_db: float | None = None
    hum_db: float | None = None
    hum_freq: float = 50.0
    noise_suppression_db: float | None = None
    agc: bool = False
    handset_filter: bool = False
    output_sample_rate: int = TARGET_SR
    rir_rt60_s: float | None = None
    rir_wet_ratio: float = 0.35
    rir_path: str | None = None
    environmental_noise_snr_db: float | None = None
    environmental_noise_type: str | None = None
    environmental_noise_path: str | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.codec not in CODECS:
            raise ValueError(f"unknown codec {self.codec!r}; available: {sorted(CODECS)}")
        if not 0.0 <= self.packet_loss < 1.0:
            raise ValueError(f"packet_loss must be in [0, 1), got {self.packet_loss}")
        if self.concealment not in imp.CONCEALMENT_MODES:
            raise ValueError(f"concealment must be one of {imp.CONCEALMENT_MODES}")
        if not 0.0 <= self.rir_wet_ratio <= 1.0:
            raise ValueError(f"rir_wet_ratio must be in [0, 1], got {self.rir_wet_ratio}")
        if self.rir_rt60_s is not None and self.rir_rt60_s < 0.0:
            raise ValueError(f"rir_rt60_s must be non-negative, got {self.rir_rt60_s}")

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def describe(self) -> str:
        spec = get_codec(self.codec)
        rate = spec.resolve_bitrate(self.bitrate)
        parts = [
            spec.label if rate is None else f"{spec.label.split(' (')[0]} @ {rate // 1000} kbps"
        ]
        if self.packet_loss:
            parts.append(
                f"{self.packet_loss:.0%} loss (burst {self.mean_burst_frames:g}, {self.concealment})"
            )
        if self.jitter_rate:
            parts.append(f"{self.jitter_rate:.0%} jitter warp")
        if self.rir_rt60_s is not None or self.rir_path is not None:
            rir_desc = (
                f"RIR ({self.rir_rt60_s:.2f}s RT60)" if self.rir_rt60_s is not None else "RIR file"
            )
            parts.append(f"{rir_desc} @ {int(self.rir_wet_ratio * 100)}% wet")
        if self.environmental_noise_snr_db is not None:
            noise_name = self.environmental_noise_type or "ambient"
            parts.append(f"{noise_name} noise @ {self.environmental_noise_snr_db:g} dB SNR")
        if self.snr_db is not None:
            parts.append(f"{self.snr_db:g} dB SNR")
        if self.hum_db is not None:
            parts.append(f"{self.hum_freq:g} Hz hum")
        if self.noise_suppression_db is not None:
            parts.append(f"{self.noise_suppression_db:g} dB noise suppression")
        if self.agc:
            parts.append("AGC")
        if self.handset_filter:
            parts.append("handset EQ")
        return ", ".join(parts)


# Benchmark narrowband presets that span what an Indian caller traverses.
PRESETS: dict[str, DegradationConfig] = {
    "pstn_clean": DegradationConfig(codec="g711_alaw", snr_db=35.0),
    "pstn_typical": DegradationConfig(
        codec="g711_alaw", packet_loss=0.005, snr_db=28.0, hum_db=42.0
    ),
    "mobile_amr_good": DegradationConfig(
        codec="amr_nb", bitrate=12200, packet_loss=0.01, snr_db=26.0
    ),
    "mobile_amr_poor": DegradationConfig(
        codec="amr_nb", bitrate=5900, packet_loss=0.05, mean_burst_frames=3.0, snr_db=18.0
    ),
    "voip_congested": DegradationConfig(
        codec="opus_nb",
        bitrate=8000,
        packet_loss=0.08,
        mean_burst_frames=3.0,
        jitter_rate=0.02,
        snr_db=22.0,
    ),
    "legacy_2g": DegradationConfig(codec="gsm_fr", packet_loss=0.03, snr_db=20.0),
}

# Modern smartphone presets with active noise suppression, AGC, and wideband VoLTE.
SMARTPHONE_PRESETS: dict[str, DegradationConfig] = {
    "smartphone_ans_clean": DegradationConfig(
        codec="opus_wb",
        noise_suppression_db=14.0,
        agc=True,
        handset_filter=True,
    ),
    "smartphone_noisy_ans": DegradationConfig(
        codec="opus_wb",
        snr_db=22.0,
        noise_suppression_db=18.0,
        agc=True,
        handset_filter=True,
    ),
    "volte_wideband_anc": DegradationConfig(
        codec="amr_wb",
        bitrate=12650,
        packet_loss=0.01,
        noise_suppression_db=12.0,
        agc=True,
        handset_filter=True,
    ),
    "whatsapp_opus_mobile": DegradationConfig(
        codec="opus_wb",
        bitrate=16000,
        packet_loss=0.03,
        jitter_rate=0.01,
        noise_suppression_db=16.0,
        agc=True,
        handset_filter=True,
    ),
}

# Consumer presets: MP3, AAC voice memos, podcasts, and streaming voice
CONSUMER_PRESETS: dict[str, DegradationConfig] = {
    "consumer_mp3_clean": DegradationConfig(
        codec="mp3_standard",
        bitrate=128000,
    ),
    "consumer_mp3_voice": DegradationConfig(
        codec="mp3_low",
        bitrate=64000,
        snr_db=30.0,
    ),
    "consumer_aac_voicenote": DegradationConfig(
        codec="aac_voice",
        bitrate=64000,
        noise_suppression_db=10.0,
        agc=True,
    ),
    "consumer_ogg_stream": DegradationConfig(
        codec="ogg_vorbis",
        bitrate=96000,
    ),
}

# Realistic acoustic presets with room impulse responses (RIR), environmental noise, and codecs
ACOUSTIC_PRESETS: dict[str, DegradationConfig] = {
    "smartphone_speakerphone_room": DegradationConfig(
        codec="opus_wb",
        rir_rt60_s=0.35,
        rir_wet_ratio=0.40,
        environmental_noise_snr_db=24.0,
        environmental_noise_type="office",
        noise_suppression_db=16.0,
        agc=True,
        handset_filter=True,
    ),
    "noisy_street_call": DegradationConfig(
        codec="amr_nb",
        bitrate=12200,
        packet_loss=0.02,
        environmental_noise_snr_db=14.0,
        environmental_noise_type="street",
        handset_filter=True,
        noise_suppression_db=10.0,
        agc=True,
    ),
    "boiler_room_scam": DegradationConfig(
        codec="g711_alaw",
        rir_rt60_s=0.45,
        rir_wet_ratio=0.35,
        environmental_noise_snr_db=18.0,
        environmental_noise_type="babble",
        packet_loss=0.01,
        snr_db=26.0,
        hum_db=45.0,
    ),
    "office_cubicle_voip": DegradationConfig(
        codec="opus_nb",
        bitrate=12000,
        rir_rt60_s=0.20,
        rir_wet_ratio=0.25,
        environmental_noise_snr_db=26.0,
        environmental_noise_type="office",
        noise_suppression_db=12.0,
        agc=True,
    ),
}

ALL_PRESETS: dict[str, DegradationConfig] = {
    **PRESETS,
    **SMARTPHONE_PRESETS,
    **CONSUMER_PRESETS,
    **ACOUSTIC_PRESETS,
}

# Named families a training config can ask for by name.
#
# `narrowband` is what every existing checkpoint was trained on. `wideband` adds only the
# smartphone/VoLTE paths, which is the one variable the codec_wideband experiment is
# meant to change. `all` additionally includes the consumer and acoustic presets.
PRESET_FAMILIES: dict[str, dict[str, DegradationConfig]] = {
    "narrowband": PRESETS,
    "wideband": {**PRESETS, **SMARTPHONE_PRESETS},
    "acoustic_noisy": {**SMARTPHONE_PRESETS, **ACOUSTIC_PRESETS},
    "all": ALL_PRESETS,
}


@dataclass
class DegradationResult:
    audio: np.ndarray
    sample_rate: int
    config: DegradationConfig
    stats: dict[str, float] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return float(self.audio.size / self.sample_rate)


class FFmpegError(RuntimeError):
    """ffmpeg returned non-zero. Message carries stderr so failures are diagnosable."""


class TelephonyDegrader:
    """Applies a DegradationConfig to audio. Optionally caches file-level results.

    Deterministic when config.seed is set: the same input and config always produce
    byte-identical output, which is what makes eval reproducible.
    """

    def __init__(self, config: DegradationConfig | None = None, cache_dir: Path | None = None):
        self.config = config or DegradationConfig()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # -- public API ---------------------------------------------------------------

    def process_array(
        self, x: np.ndarray, sample_rate: int, seed: int | None = None
    ) -> DegradationResult:
        cfg = self.config
        spec = get_codec(cfg.codec)
        rng = np.random.default_rng(seed if seed is not None else cfg.seed)

        audio = np.asarray(x, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        if sample_rate != TARGET_SR:
            audio = resample(audio, sample_rate, TARGET_SR)

        before = spectral_summary(audio, TARGET_SR)

        # 1. Acoustic room reverberation (RIR)
        if cfg.rir_rt60_s is not None or cfg.rir_path is not None:
            loaded_rir = None
            if cfg.rir_path is not None:
                p = Path(cfg.rir_path)
                if p.is_dir():
                    rirs = sorted(list(p.glob("*.wav")) + list(p.glob("*.flac")))
                    if rirs:
                        chosen = rirs[int(rng.integers(0, len(rirs)))]
                        loaded_rir, _ = load_audio(chosen, target_sr=TARGET_SR)
                elif p.is_file():
                    loaded_rir, _ = load_audio(p, target_sr=TARGET_SR)
            audio = imp.apply_room_reverberation(
                audio,
                TARGET_SR,
                rir=loaded_rir,
                rt60_s=cfg.rir_rt60_s if cfg.rir_rt60_s is not None else 0.3,
                wet_ratio=cfg.rir_wet_ratio,
                rng=rng,
            )

        # 2. Environmental acoustic background noise (MUSAN or procedural noise)
        if cfg.environmental_noise_snr_db is not None:
            noise_audio = None
            if cfg.environmental_noise_path is not None:
                np_path = Path(cfg.environmental_noise_path)
                if np_path.is_dir():
                    noise_files = sorted(
                        list(np_path.glob("**/*.wav"))
                        + list(np_path.glob("**/*.flac"))
                        + list(np_path.glob("**/*.mp3"))
                    )
                    if noise_files:
                        chosen = noise_files[int(rng.integers(0, len(noise_files)))]
                        noise_audio, _ = load_audio(chosen, target_sr=TARGET_SR)
                elif np_path.is_file():
                    noise_audio, _ = load_audio(np_path, target_sr=TARGET_SR)

            if noise_audio is None:
                ntype = cfg.environmental_noise_type or "babble"
                noise_audio = imp.generate_procedural_noise(
                    audio.size, TARGET_SR, noise_type=ntype, rng=rng
                )

            audio = imp.apply_additive_noise(
                audio, noise_audio, target_snr_db=cfg.environmental_noise_snr_db, rng=rng
            )

        if cfg.handset_filter:
            audio = imp.apply_handset_acoustic_filter(audio, TARGET_SR)

        if cfg.snr_db is not None or cfg.hum_db is not None:
            audio = imp.add_line_noise(
                audio, TARGET_SR, cfg.snr_db, cfg.hum_db, cfg.hum_freq, rng=rng
            )
            audio = imp.peak_normalise(audio)

        if cfg.noise_suppression_db is not None and cfg.noise_suppression_db > 0:
            audio = imp.apply_spectral_noise_suppression(
                audio, TARGET_SR, suppression_db=cfg.noise_suppression_db, rng=rng
            )

        if cfg.agc:
            audio = imp.apply_automatic_gain_control(audio, TARGET_SR)

        coded = self._roundtrip_codec(audio, TARGET_SR, spec.key, cfg.bitrate)

        loss_mask = np.zeros(0, dtype=bool)
        if cfg.packet_loss > 0:
            coded, loss_mask = imp.apply_packet_loss(
                coded,
                spec.sample_rate,
                loss_rate=cfg.packet_loss,
                frame_ms=spec.frame_ms,
                mean_burst_frames=cfg.mean_burst_frames,
                concealment=cfg.concealment,
                rng=rng,
            )
        if cfg.jitter_rate > 0:
            coded = imp.apply_jitter(
                coded, spec.sample_rate, cfg.jitter_rate, frame_ms=spec.frame_ms, rng=rng
            )

        out = resample(coded, spec.sample_rate, cfg.output_sample_rate)
        out = imp.peak_normalise(out)

        after = spectral_summary(out, cfg.output_sample_rate)
        stats = {
            **{f"in_{k}": v for k, v in before.items()},
            **{f"out_{k}": v for k, v in after.items()},
            "measured_loss_rate": float(loss_mask.mean()) if loss_mask.size else 0.0,
            "lost_frames": float(loss_mask.sum()) if loss_mask.size else 0.0,
            # Per-band suppression. The above-cutoff figure is the one that proves a
            # real 8 kHz codec happened; passband should stay near 0 dB.
            "passband_suppression_db": _suppression_db(
                before["energy_passband"], after["energy_passband"]
            ),
            "edge_suppression_db": _suppression_db(before["energy_edge"], after["energy_edge"]),
            "highband_suppression_db": _suppression_db(
                before["energy_above_cutoff"], after["energy_above_cutoff"]
            ),
        }
        return DegradationResult(out, cfg.output_sample_rate, cfg, stats)

    def process_file(
        self, src: str | Path, dst: str | Path | None = None, use_cache: bool = True
    ) -> DegradationResult:
        src = Path(src)
        cached = self._cache_path(src) if (use_cache and self.cache_dir) else None
        if cached is not None and cached.exists():
            audio, sr = load_audio(cached, target_sr=None)
            result = DegradationResult(audio, sr, self.config, {"cache_hit": 1.0})
        else:
            audio, sr = load_audio(src, target_sr=TARGET_SR)
            result = self.process_array(audio, sr)
            if cached is not None:
                save_audio(cached, result.audio, result.sample_rate)
        if dst is not None:
            save_audio(dst, result.audio, result.sample_rate)
        return result

    # -- internals ----------------------------------------------------------------

    def _cache_path(self, src: Path) -> Path:
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        assert self.cache_dir is not None
        return self.cache_dir / f"{src.stem}.{digest}.{self.config.fingerprint()}.wav"

    def _roundtrip_codec(
        self, audio: np.ndarray, sample_rate: int, codec_key: str, bitrate: int | None
    ) -> np.ndarray:
        """Encode to the codec bitstream and decode back. Returns PCM at the codec rate."""
        spec = get_codec(codec_key)
        with tempfile.TemporaryDirectory(prefix="kavach_codec_") as tmp:
            tmpdir = Path(tmp)
            src_wav = tmpdir / "in.wav"
            encoded = tmpdir / f"coded{spec.suffix}"
            decoded = tmpdir / "out.wav"
            save_audio(src_wav, audio, sample_rate)
            _run_ffmpeg(encode_cmd(spec, src_wav, encoded, bitrate), "encode")
            _run_ffmpeg(decode_cmd(encoded, decoded, spec.sample_rate), "decode")
            coded, sr = load_audio(decoded, target_sr=None)
        if sr != spec.sample_rate:  # defensive: ffmpeg was told otherwise
            coded = resample(coded, sr, spec.sample_rate)
        return coded


def _run_ffmpeg(cmd: list[str], stage: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise FFmpegError(
            f"ffmpeg {stage} failed (exit {proc.returncode})\n"
            f"  command: {' '.join(cmd)}\n"
            f"  stderr : {proc.stderr.strip()}"
        )


def _suppression_db(before: float, after: float) -> float:
    """How much high-band energy the chain removed, in dB. Positive = removed."""
    if before <= 0:
        return 0.0
    return float(10.0 * np.log10(before / max(after, 1e-20)))


def get_preset(name: str) -> DegradationConfig:
    try:
        return ALL_PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; available: {', '.join(ALL_PRESETS)}") from None


def sample_config(
    rng: np.random.Generator,
    seed: int | None = None,
    presets: dict[str, DegradationConfig] | None = None,
) -> DegradationConfig:
    """Draw a random telephony path, for on-the-fly training augmentation.

    Perturbs a randomly chosen preset rather than sampling every parameter freely, so the
    augmented distribution spans real PSTN, legacy 2G, modern VoLTE, and smartphone noise-cancelled VoIP.

    `presets` selects which family to draw from and defaults to the narrowband `PRESETS`.
    That default is deliberate: every checkpoint in `models_store` was trained against it,
    and changing it silently would alter the pool fingerprint and invalidate the caches
    those runs are reproducible from. Pass `ALL_PRESETS` to include the wideband paths -
    which is what a WebRTC call actually uses, and what no run has trained on yet.
    """
    table = PRESETS if presets is None else presets
    base = table[str(rng.choice(list(table)))]
    spec = get_codec(base.codec)
    bitrate = int(rng.choice(spec.bitrates)) if spec.bitrates else None
    ns_db = (
        float(rng.uniform(8.0, 20.0))
        if (base.noise_suppression_db is not None or rng.random() < 0.45)
        else None
    )
    rir_s = base.rir_rt60_s
    rir_wet = base.rir_wet_ratio
    env_snr = base.environmental_noise_snr_db
    env_type = base.environmental_noise_type
    if presets is not None and presets is not PRESETS:
        if base.rir_rt60_s is not None or rng.random() < 0.25:
            rir_s = float(rng.uniform(0.15, 0.55))
            rir_wet = float(rng.uniform(0.20, 0.45))
        if base.environmental_noise_snr_db is not None or rng.random() < 0.30:
            env_snr = float(rng.uniform(12.0, 30.0))
            env_type = str(rng.choice(["babble", "street", "office"]))

    return replace(
        base,
        bitrate=bitrate,
        packet_loss=float(np.clip(base.packet_loss * rng.uniform(0.0, 2.0), 0.0, 0.15)),
        mean_burst_frames=float(rng.uniform(1.0, 4.0)),
        concealment=str(rng.choice(imp.CONCEALMENT_MODES)),
        snr_db=None if base.snr_db is None else float(base.snr_db + rng.uniform(-6.0, 6.0)),
        noise_suppression_db=ns_db,
        agc=base.agc or (rng.random() < 0.4),
        handset_filter=base.handset_filter or (rng.random() < 0.45),
        rir_rt60_s=rir_s,
        rir_wet_ratio=rir_wet,
        environmental_noise_snr_db=env_snr,
        environmental_noise_type=env_type,
        seed=seed,
    )
