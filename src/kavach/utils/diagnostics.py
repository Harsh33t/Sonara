"""Environment checks backing `scripts/doctor.py`.

Every check returns a CheckResult instead of raising, so doctor.py can report a full
picture even on a broken machine. Imports of torch are deliberately lazy - doctor must
still run and produce a useful report before dependencies are installed.
"""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Codecs the Phase 1 TelephonyDegrader chain needs. Names are ffmpeg *encoder* names.
REQUIRED_ENCODERS = {
    "pcm_mulaw": "G.711 mu-law (North American / most VoIP trunks)",
    "pcm_alaw": "G.711 A-law (Indian / European PSTN)",
    "libopus": "Opus low-bitrate (WebRTC, modern VoIP)",
    "libgsm": "GSM 06.10 full-rate (legacy 2G mobile)",
    "libopencore_amrnb": "AMR-NB (3G mobile, the dominant Indian mobile codec)",
}
OPTIONAL_ENCODERS = {
    "libvo_amrwbenc": "AMR-WB / HD voice (VoLTE)",
}

MIN_FREE_GB = 80.0  # ASVspoof LA (~25 GB) + extraction headroom + caches


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    critical: bool = True
    extra: dict[str, str] = field(default_factory=dict)


def check_python() -> CheckResult:
    v = sys.version_info
    ok = (v.major, v.minor) == (3, 11)
    return CheckResult(
        name="Python 3.11",
        ok=ok,
        detail=f"{platform.python_version()} at {sys.executable}",
        extra={"platform": f"{platform.system()} {platform.release()}"},
    )


def check_torch() -> CheckResult:
    if importlib.util.find_spec("torch") is None:
        return CheckResult("PyTorch", False, "not installed (run: uv sync)")
    import torch

    return CheckResult(
        name="PyTorch",
        ok=True,
        detail=f"torch {torch.__version__} (CUDA build: {torch.version.cuda or 'CPU-only'})",
    )


def check_torchaudio() -> CheckResult:
    if importlib.util.find_spec("torchaudio") is None:
        return CheckResult("torchaudio", False, "not installed (run: uv sync)")
    import torchaudio

    return CheckResult("torchaudio", True, f"torchaudio {torchaudio.__version__}")


def check_cuda() -> CheckResult:
    if importlib.util.find_spec("torch") is None:
        return CheckResult("CUDA / GPU", False, "torch not installed, cannot query")
    import torch

    if not torch.cuda.is_available():
        return CheckResult(
            "CUDA / GPU",
            False,
            "torch.cuda.is_available() is False - CPU-only wheel or driver problem",
        )
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    free_b, total_b = torch.cuda.mem_get_info(idx)
    free_gb, total_gb = free_b / 1024**3, total_b / 1024**3
    cudnn = torch.backends.cudnn.version()
    # 12 GB is the binding constraint for this project; warn if we somehow have less.
    ok = total_gb >= 10.0
    return CheckResult(
        name="CUDA / GPU",
        ok=ok,
        detail=f"{props.name} | {total_gb:.1f} GB total, {free_gb:.1f} GB free",
        extra={
            "compute capability": f"sm_{props.major}{props.minor}",
            "cuDNN": str(cudnn) if cudnn else "unavailable",
            "device count": str(torch.cuda.device_count()),
        },
    )


def _run(cmd: list[str], timeout: int = 20) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe is None:
        import os
        winget_path = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        if winget_path.exists():
            return str(winget_path)
    return exe


def check_ffmpeg() -> CheckResult:
    exe = _find_ffmpeg()
    if exe is None:
        return CheckResult("ffmpeg", False, "not on PATH")
    code, out = _run([exe, "-hide_banner", "-version"])
    if code != 0:
        return CheckResult("ffmpeg", False, f"present at {exe} but failed to run")
    first = out.splitlines()[0] if out.splitlines() else "unknown version"
    return CheckResult("ffmpeg", True, first, extra={"path": exe})


def check_ffmpeg_codecs() -> CheckResult:
    exe = _find_ffmpeg()
    if exe is None:
        return CheckResult("Telephony codecs", False, "ffmpeg not on PATH")
    code, out = _run([exe, "-hide_banner", "-encoders"])
    if code != 0:
        return CheckResult("Telephony codecs", False, "could not list ffmpeg encoders")
    available = {
        line.split()[1]
        for line in out.splitlines()
        if line.startswith(" ") and len(line.split()) >= 2
    }
    missing = [name for name in REQUIRED_ENCODERS if name not in available]
    extra = {
        name: ("OK" if name in available else "MISSING")
        for name in {**REQUIRED_ENCODERS, **OPTIONAL_ENCODERS}
    }
    if missing:
        return CheckResult(
            name="Telephony codecs",
            ok=False,
            detail=f"missing required encoder(s): {', '.join(missing)}",
            extra=extra,
        )
    n_opt = sum(1 for k in OPTIONAL_ENCODERS if k in available)
    return CheckResult(
        name="Telephony codecs",
        ok=True,
        detail=f"all {len(REQUIRED_ENCODERS)} required present "
        f"(+{n_opt}/{len(OPTIONAL_ENCODERS)} optional)",
        extra=extra,
    )


def check_disk(target: Path) -> CheckResult:
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / 1024**3
    total_gb = usage.total / 1024**3
    ok = free_gb >= MIN_FREE_GB
    return CheckResult(
        name="Disk space",
        ok=ok,
        detail=f"{free_gb:.1f} GB free of {total_gb:.1f} GB on {probe.anchor or probe} "
        f"(need >= {MIN_FREE_GB:.0f} GB)",
        extra={"project root": str(target)},
    )


def check_cache_redirect() -> CheckResult:
    """HF/torch caches must not sit on C: - it has too little headroom."""
    import os

    entries = {}
    problems = []
    for var in ("HF_HOME", "TORCH_HOME"):
        value = os.environ.get(var)
        if not value:
            entries[var] = "unset -> defaults to a user home dir (risky on C:)"
            problems.append(var)
        else:
            entries[var] = value
            if Path(value).drive.upper() == "C:":
                problems.append(var)
    if problems:
        return CheckResult(
            name="Cache redirect",
            ok=False,
            detail=f"{', '.join(problems)} unset or pointing at C: - copy .env.example to .env",
            critical=False,
            extra=entries,
        )
    return CheckResult("Cache redirect", True, "HF and torch caches are off C:", extra=entries)
