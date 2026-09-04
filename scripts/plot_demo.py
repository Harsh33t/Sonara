#!/usr/bin/env python3
"""Plot the demo's risk trajectories: genuine against clone, wideband against telephony.

    uv run python scripts/plot_demo.py

Reads the JSON `demo_call.py` writes and draws one panel per condition. This is the figure
for the eval report and the slide for the judges, and it is drawn from the demo's actual
output rather than redrawn by hand, so it cannot drift from what the system does.

Both panels are on the same axes deliberately. The wideband panel shows the clone crossing
into ELEVATED while the genuine call stays flat; the telephony panel shows the same two
calls with the separation mostly gone. Putting them side by side is the honest version of
the claim - the system works, and here is the channel that breaks it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.utils.paths import models_dir

CONDITION_TITLES = {
    "clean": "Wideband (app / VoIP)",
    "codec_unseen": "8 kHz telephony, unseen channel",
    "codec": "8 kHz telephony, matched channel",
    "codec_unseen_b": "8 kHz telephony, second unseen channel",
}


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Plot demo risk trajectories")
    parser.add_argument(
        "--reports",
        nargs="+",
        default=["clean", "codec_unseen"],
        help="condition names; reads demo_call_<name>.json",
    )
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    report_dir = Path(args.report_dir) if args.report_dir else models_dir() / "reports"
    out = Path(args.out) if args.out else report_dir / "demo_trajectories.png"

    panels = []
    for name in args.reports:
        path = report_dir / f"demo_call_{name}.json"
        if not path.exists():
            raise SystemExit(
                f"{path} not found; run scripts/demo_call.py --condition {name} --out {path} first"
            )
        panels.append((name, json.loads(path.read_text(encoding="utf-8"))))

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.4), sharey=True)
    if len(panels) == 1:
        axes = [axes]

    for ax, (name, results) in zip(axes, panels, strict=True):
        ax.axhspan(0.90, 1.0, color="#c62828", alpha=0.10)
        ax.axhspan(0.70, 0.90, color="#ef6c00", alpha=0.10)
        ax.axhline(0.90, color="#c62828", lw=1, ls="--")
        ax.axhline(0.70, color="#ef6c00", lw=1, ls="--")

        for result in results:
            rows = result["rows"]
            times = [r[0] for r in rows]
            smoothed = [r[2] for r in rows]
            clone = "clone" in result["file"].lower()
            ax.plot(
                times,
                smoothed,
                color="#c62828" if clone else "#2e7d32",
                lw=2.2,
                label=f"{'cloned voice' if clone else 'genuine caller'} "
                f"- peak {result['peak_risk']:.2f}, {result['band'].lower()}",
            )

        ax.set_title(CONDITION_TITLES.get(name, name))
        ax.set_xlabel("seconds into the call")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    axes[0].set_ylabel("risk that the voice is synthetic")
    axes[0].text(0.4, 0.92, "recommend verification", fontsize=7, color="#c62828")
    axes[0].text(0.4, 0.72, "elevated", fontsize=7, color="#ef6c00")

    fig.suptitle(
        "Kavach - the same two calls, wideband and through a phone",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.005,
        "Real scores from models_store/codec_augmented on Avi's voice and an F5-TTS clone "
        "of it. The system recommends verification, never rejection.",
        ha="center",
        fontsize=7.5,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
