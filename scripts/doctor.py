#!/usr/bin/env python3
"""Kavach environment doctor.

Deliberately stdlib-only so it still runs and gives a useful report *before*
`uv sync` has installed anything. Exit code 0 = all critical checks passed.

    python scripts/doctor.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running straight from a clone, before the package is installed.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.utils import diagnostics as dx
from kavach.utils.paths import ensure_dirs, load_dotenv, project_root

WIDTH = 78
PASS = "[ PASS ]"
FAIL = "[ FAIL ]"
WARN = "[ WARN ]"


def rule(char: str = "-") -> str:
    return char * WIDTH


def render(result: dx.CheckResult) -> None:
    if result.ok:
        tag = PASS
    else:
        tag = FAIL if result.critical else WARN
    print(f"{tag}  {result.name:<20} {result.detail}")
    for key, value in result.extra.items():
        print(f"{'':<10}{'':<20} - {key}: {value}")


def main() -> int:
    loaded = load_dotenv()
    root = project_root()
    created = ensure_dirs()

    print(rule("="))
    print("KAVACH ENVIRONMENT DOCTOR".center(WIDTH))
    print(rule("="))
    print(f"project root : {root}")
    print(
        f".env         : {'loaded (' + str(len(loaded)) + ' vars)' if loaded else 'not found - using defaults'}"
    )
    print(f"data dirs    : {len(created)} present")
    print(rule())

    checks = [
        dx.check_python(),
        dx.check_torch(),
        dx.check_torchaudio(),
        dx.check_cuda(),
        dx.check_ffmpeg(),
        dx.check_ffmpeg_codecs(),
        dx.check_disk(root),
        dx.check_cache_redirect(),
    ]
    for result in checks:
        render(result)

    print(rule())
    critical_failures = [c for c in checks if not c.ok and c.critical]
    warnings = [c for c in checks if not c.ok and not c.critical]
    passed = sum(1 for c in checks if c.ok)

    print(
        f"{passed}/{len(checks)} checks passed, "
        f"{len(critical_failures)} critical failure(s), {len(warnings)} warning(s)"
    )

    if critical_failures:
        print(rule())
        print("BLOCKERS:")
        for c in critical_failures:
            print(f"  - {c.name}: {c.detail}")
    print(rule("="))
    return 1 if critical_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
