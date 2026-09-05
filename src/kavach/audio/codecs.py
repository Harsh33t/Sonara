"""Telephony codec definitions and the ffmpeg commands that drive them.

These are the codecs that actually carry voice on Indian networks:
G.711 A-law on PSTN trunks, AMR-NB on 2G/3G mobile, GSM-FR on legacy 2G,
and Opus on modern VoIP/WebRTC. Each one is a lossy 8 kHz bottleneck, which is
precisely what destroys the high-frequency vocoder artifacts that clean-audio
spoof detectors depend on.

Availability of every encoder here is asserted by scripts/doctor.py.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CodecSpec:
    key: str
    label: str
    encoder: str  # ffmpeg encoder name
    fmt: str  # ffmpeg container for the encoded intermediate
    suffix: str
    sample_rate: int
    default_bitrate: int | None  # bps; None = fixed-rate codec
    bitrates: tuple[int, ...] = ()  # selectable rates, empty if fixed
    extra_args: tuple[str, ...] = ()
    frame_ms: float = 20.0  # native frame size, used by packet-loss simulation
    note: str = ""

    def resolve_bitrate(self, requested: int | None) -> int | None:
        """Snap a requested bitrate to the nearest rate this codec actually supports."""
        if not self.bitrates:
            return None
        if requested is None:
            return self.default_bitrate
        return min(self.bitrates, key=lambda b: abs(b - requested))


CODECS: dict[str, CodecSpec] = {
    "g711_ulaw": CodecSpec(
        key="g711_ulaw",
        label="G.711 mu-law (64 kbps)",
        encoder="pcm_mulaw",
        fmt="wav",
        suffix=".wav",
        sample_rate=8000,
        default_bitrate=None,
        frame_ms=20.0,
        note="North American PSTN and most SIP trunks. Logarithmic 8-bit companding.",
    ),
    "g711_alaw": CodecSpec(
        key="g711_alaw",
        label="G.711 A-law (64 kbps)",
        encoder="pcm_alaw",
        fmt="wav",
        suffix=".wav",
        sample_rate=8000,
        default_bitrate=None,
        frame_ms=20.0,
        note="Indian and European PSTN default. The most likely real-world path.",
    ),
    "amr_nb": CodecSpec(
        key="amr_nb",
        label="AMR-NB",
        encoder="libopencore_amrnb",
        fmt="amr",
        suffix=".amr",
        sample_rate=8000,
        default_bitrate=12200,
        bitrates=(4750, 5150, 5900, 6700, 7400, 7950, 10200, 12200),
        frame_ms=20.0,
        note="Dominant Indian mobile voice codec (2G/3G). CELP - heavily model-based, "
        "so it mangles synthetic residuals differently than it does real glottal ones.",
    ),
    "gsm_fr": CodecSpec(
        key="gsm_fr",
        label="GSM 06.10 full-rate (13 kbps)",
        encoder="libgsm",
        fmt="gsm",
        suffix=".gsm",
        sample_rate=8000,
        default_bitrate=None,
        frame_ms=20.0,
        note="Legacy 2G. Worst-case quality floor; useful as a stress test.",
    ),
    "opus_nb": CodecSpec(
        key="opus_nb",
        label="Opus narrowband (VoIP mode)",
        encoder="libopus",
        fmt="ogg",
        suffix=".opus",
        sample_rate=8000,
        default_bitrate=12000,
        bitrates=(6000, 8000, 10000, 12000, 16000, 20000, 24000),
        extra_args=("-application", "voip", "-vbr", "on"),
        frame_ms=20.0,
        note="WebRTC / modern VoIP. What browser-captured demo audio would traverse.",
    ),
    "opus_wb": CodecSpec(
        key="opus_wb",
        label="Opus wideband (WebRTC 16 kHz)",
        encoder="libopus",
        fmt="ogg",
        suffix=".opus",
        sample_rate=16000,
        default_bitrate=24000,
        bitrates=(12000, 16000, 20000, 24000, 32000),
        extra_args=("-application", "voip", "-vbr", "on"),
        frame_ms=20.0,
        note="Modern smartphone VoIP/WhatsApp/FaceTime wideband voice.",
    ),
    "amr_wb": CodecSpec(
        key="amr_wb",
        label="AMR-WB (VoLTE G.722.2)",
        encoder="libvo_amrwbenc",
        fmt="amr",
        suffix=".amr",
        sample_rate=16000,
        default_bitrate=12650,
        bitrates=(6600, 8850, 12650, 14250, 15850, 18250, 19850, 23050, 23850),
        frame_ms=20.0,
        note="Modern VoLTE HD Voice on 4G/5G mobile carriers.",
    ),
    "mp3_standard": CodecSpec(
        key="mp3_standard",
        label="MP3 Standard (128 kbps)",
        encoder="libmp3lame",
        fmt="mp3",
        suffix=".mp3",
        sample_rate=16000,
        default_bitrate=128000,
        bitrates=(32000, 64000, 96000, 128000, 192000, 320000),
        frame_ms=26.0,
        note="Standard consumer MP3 audio compression.",
    ),
    "mp3_low": CodecSpec(
        key="mp3_low",
        label="MP3 Voice / Low (64 kbps)",
        encoder="libmp3lame",
        fmt="mp3",
        suffix=".mp3",
        sample_rate=16000,
        default_bitrate=64000,
        bitrates=(32000, 48000, 64000, 96000),
        frame_ms=26.0,
        note="Low bitrate MP3 compression common in web and podcast voice clips.",
    ),
    "aac_voice": CodecSpec(
        key="aac_voice",
        label="AAC Voice Memo / WhatsApp (64 kbps)",
        encoder="aac",
        fmt="adts",
        suffix=".aac",
        sample_rate=16000,
        default_bitrate=64000,
        bitrates=(32000, 48000, 64000, 128000),
        frame_ms=21.0,
        note="Modern messaging voice note and social media audio compression.",
    ),
    "ogg_vorbis": CodecSpec(
        key="ogg_vorbis",
        label="Ogg Vorbis (96 kbps)",
        encoder="libvorbis",
        fmt="ogg",
        suffix=".ogg",
        sample_rate=16000,
        default_bitrate=96000,
        # 128 kbps is omitted deliberately: libvorbis refuses to open an encoder at that
        # rate for 16 kHz mono ("encoder setup failed"), and every codec here runs at
        # TARGET_SR mono. Leaving it listed crashed a training run partway through an
        # epoch, because sample_config draws uniformly from this tuple.
        bitrates=(48000, 64000, 96000),
        frame_ms=20.0,
        note="Open source web and streaming voice audio.",
    ),
}

DEFAULT_CODEC = "g711_alaw"


def get_codec(key: str) -> CodecSpec:
    try:
        return CODECS[key]
    except KeyError:
        raise KeyError(f"unknown codec {key!r}; available: {', '.join(sorted(CODECS))}") from None


def ffmpeg_binary() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        import os
        winget_path = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        if winget_path.exists():
            exe = str(winget_path)
    if exe is None:
        raise RuntimeError(
            "ffmpeg not found on PATH. Kavach's degradation pipeline is ffmpeg-driven; "
            "run scripts/doctor.py for the full environment report."
        )
    return str(exe)


_BASE_ARGS = ("-y", "-hide_banner", "-loglevel", "error", "-nostdin")


def encode_cmd(spec: CodecSpec, src: Path, dst: Path, bitrate: int | None = None) -> list[str]:
    """Command that encodes a 16 kHz mono wav into the codec's own bitstream."""
    cmd = [ffmpeg_binary(), *_BASE_ARGS, "-i", str(src), "-ac", "1", "-ar", str(spec.sample_rate)]
    rate = spec.resolve_bitrate(bitrate)
    if rate is not None:
        cmd += ["-b:a", str(rate)]
    cmd += ["-c:a", spec.encoder, *spec.extra_args, "-f", spec.fmt, str(dst)]
    return cmd


def decode_cmd(src: Path, dst: Path, out_sample_rate: int) -> list[str]:
    """Command that decodes a codec bitstream back to linear PCM wav."""
    return [
        ffmpeg_binary(),
        *_BASE_ARGS,
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        str(out_sample_rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(dst),
    ]
