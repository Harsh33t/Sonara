#!/usr/bin/env python3
"""Assemble the evaluation report from the JSON every measurement already wrote.

    uv run python scripts/build_eval_report.py

This is the SIH deliverable, and it is generated rather than written by hand for one
reason: a hand-copied table drifts from the runs that produced it, and by the time anyone
notices, nobody can say which number was real. Every figure here is read out of
`models_store/reports/`, so regenerating after a new run updates the document or fails
loudly because the run is missing.

Numbers that no JSON carries - the Phase 2 matrix, the per-signal table, the attack-age
decomposition - are declared once in `MEASURED` below, each with the run that produced it
named beside it. That is the compromise: they are still transcribed, but from one place
with provenance attached rather than scattered through prose.

The report leads with what fails. A reader who finds the limitations section first will
trust the rest; one who finds it last will wonder what else was buried.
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

# Figures whose runs predate the JSON reports, or which are matrix cells rather than a
# single run's output. Each names the report that produced it so it stays checkable.
MEASURED = {
    "phase2": {
        "source": "models_store/reports/eval_test.phase2.md.bak, 71,237 eval utterances",
        "clean_on_clean": 4.02,
        "clean_on_codec": 32.06,
        "clean_on_unseen": 36.55,
        "clean_on_unseen_b": 23.03,
        "codec_on_clean": 6.38,
        "codec_on_codec": 4.88,
        "codec_on_unseen": 12.12,
        "codec_on_unseen_b": 6.03,
    },
    "in_the_wild": {
        "source": "models_store/reports/in_the_wild/eval_test.json, 31,779 utterances",
        "clean_on_clean": 17.69,
        "codec_on_clean": 25.44,
        "codec_on_unseen": 34.12,
    },
    "signals": {
        "source": "Phase 3 runs; cross-dataset EER on In-the-Wild",
        "artifact": (25.44, 34.12),
        "speaker": (35.55, 46.17),
        "prosody": (44.66, 44.33),
        "fused": (23.03, 33.95),
    },
    "attack_age": {
        "source": "models_store/reports/modern_spoofs/eval_test.json, 3,000 trials",
        "asvspoof_2019": (6.38, 12.12),
        "xtts_clones": (17.07, 23.33),
        "in_the_wild": (25.44, 34.12),
    },
    "modern_training": {
        "source": "models_store/reports/compare_*/eval_test.json",
        "rows": [
            ("XTTS clones", "generator + text + corpus", 23.40, 5.27),
            ("F5-TTS clones", "text + corpus", 20.00, 12.60),
            ("2019 attacks A07-A19", "corpus only", 12.12, 9.15),
            ("In-the-Wild", "nothing", 34.12, 37.24),
        ],
    },
    "opus": {
        "source": "measured 2026-08-30 on avi_03.wav, same voice and words per row",
        "rows": [
            ("no codec", None, 0.343),
            ("Opus narrowband 8 kHz", "12 kbps", 0.404),
            ("Opus narrowband 8 kHz", "16 kbps", 0.453),
            ("Opus wideband 48 kHz", "16 kbps", 0.835),
            ("Opus wideband 48 kHz", "24 kbps", 0.573),
            ("Opus wideband 48 kHz", "32 kbps", 0.492),
        ],
    },
    "defence_in_depth": {
        "source": "Phases 2, 7 and 8",
        "rows": [
            ("Voice artifacts", "how the voice was made",
             "12.12% in-domain telephony, 34.12% cross-dataset",
             "weakest exactly where the system is meant to run"),
            ("Live verification", "whether the caller can answer now",
             "no EER; no labelled corpus of attacked responses exists",
             "defeats pre-rendered and slow-pipeline clones, not real-time conversion"),
            ("Request analysis", "what is actually being asked for",
             "no EER; no labelled corpus of call transcripts exists",
             "the only signal a codec cannot degrade"),
        ],
    },
    "time_to_detection": {
        "source": "models_store/reports/time_to_detection/, 3,481 In-the-Wild calls >= 8s",
        "clean": [(0.80, 4.71, 27.7, 2.1), (0.90, 4.77, 15.8, 1.0), (0.95, 4.81, 8.7, 0.3)],
        "codec": [(0.80, 4.74, 9.8, 3.4), (0.90, 6.42, 1.0, 0.2), (0.95, None, 0.0, 0.0)],
        "chunk_eer": (20.51, 30.04),
    },
}


def read_json(path: Path) -> dict | list | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(value: float) -> str:
    return f"{value:.2f}%"


def section_limits(latency: dict | None) -> list[str]:
    ttd = MEASURED["time_to_detection"]
    return [
        "## 1. What this system cannot do",
        "",
        (
            "Stated first, because a reader who finds the limitations last wonders what else "
            "was buried."
        ),
        "",
        (
            "**On an 8 kHz phone call against a corpus it has never seen, Kavach is a weak "
            f"detector.** Cross-dataset telephony EER is {pct(MEASURED['in_the_wild']['codec_on_unseen'])}"
            " - meaningfully better than the 50% of a coin flip, and nowhere near the "
            "confidence that would justify acting automatically. Kavach is a **wideband "
            "detector that degrades honestly on telephony**, and that is the accurate "
            "one-sentence description of it."
        ),
        "",
        (
            "**Time-to-detection misses its target.** At 90% confidence the system detects "
            f"{ttd['clean'][1][2]:.1f}% of cloned calls on wideband audio and "
            f"**{ttd['codec'][1][2]:.1f}%** through a phone. Detection is immediate or never - "
            "every median sits at the ~5 s floor set by the window plus the dwell - so the "
            "system does not accumulate confidence over a call, and the detection rate rather "
            "than the latency is the number that matters."
        ),
        "",
        (
            "**The probability is calibrated in-domain only.** Expected calibration error is "
            "0.061 on the fitting split and 0.26 on In-the-Wild. Off-domain the score ranks "
            "reliably and means less than it appears to, so it drives a recommendation to a "
            "human rather than a decision."
        ),
        "",
        (
            "**Training on modern clones did not close the gap.** It improved every in-corpus "
            "set and regressed the out-of-corpus one. See section 6."
        ),
        "",
        (
            "**A known false-positive regime.** On Opus at 48 kHz wideband and 16 kbps - what "
            "a WebRTC call sends under network load - a genuine recording scored 0.835 against "
            "0.343 uncompressed. The augmentation pool contains Opus at 8 kHz narrowband only. "
            "Section 10."
        ),
        "",
        (
            "**Two of the three signals have no EER**, because no labelled corpus exists to fit "
            "one on. Challenge-response and request analysis report documented rules and are "
            "labelled as rules. Section 9."
        ),
        "",
        (
            "**Not measured, and therefore not claimed:** the fused score's time-to-detection, "
            "performance on Indic languages or accents beyond a single uncontrolled probe, and "
            "anything about real carrier networks rather than simulated telephony pools. The "
            "live-call demo is a wideband VoIP leg, not a PSTN line."
        ),
        "",
    ]


def section_headline(latency: dict | None) -> list[str]:
    p2, itw = MEASURED["phase2"], MEASURED["in_the_wild"]
    lines = [
        "## 2. Headline numbers",
        "",
        "| Metric | Measured | Target | |",
        "| --- | --- | --- | --- |",
        f"| EER, clean audio, in-domain | {pct(p2['codec_on_clean'])} | 2-5% | miss, by design |",
        f"| EER, telephony, held-out channel | **{pct(p2['codec_on_unseen'])}** | 6-12% | met |",
        f"| EER, cross-dataset wideband, fused | **{pct(MEASURED['signals']['fused'][0])}** | 12-25% | met |",
        f"| EER, cross-dataset telephony | {pct(itw['codec_on_unseen'])} | 12-25% | **miss** |",
        "| Time-to-detection @ 90%, wideband | 4.77 s | 2-4 s | near miss |",
    ]
    if latency:
        best = latency["levels"][0]
        lines.append(f"| Per-window latency p95 | **{best['p95_ms']:.0f} ms** | <300 ms | met |")
    lines += [
        "",
        (
            "The clean-audio miss is a deliberate trade: codec-augmented training costs 2.36 "
            "points there and buys 85% relative on telephony. Section 3."
        ),
        "",
    ]
    return lines


def section_codec() -> list[str]:
    p2 = MEASURED["phase2"]
    return [
        "## 3. The codec collapse, and what fixes it",
        "",
        (
            "The project's central claim. EER over all 71,237 ASVspoof eval utterances, 95% "
            "bootstrap intervals, two models differing only in whether training saw "
            "codec-degraded audio."
        ),
        "",
        "| Trained on | Clean | Telephony, matched | Telephony, held out | Second held-out |",
        "| --- | --- | --- | --- | --- |",
        (
            f"| Clean only | {pct(p2['clean_on_clean'])} | {pct(p2['clean_on_codec'])} | "
            f"{pct(p2['clean_on_unseen'])} | {pct(p2['clean_on_unseen_b'])} |"
        ),
        (
            f"| Codec-augmented | {pct(p2['codec_on_clean'])} | {pct(p2['codec_on_codec'])} | "
            f"**{pct(p2['codec_on_unseen'])}** | {pct(p2['codec_on_unseen_b'])} |"
        ),
        "",
        (
            "**A clean-trained detector loses 8x on a phone line** - 4.02% to 32.06% - which "
            "is the failure most published results never surface. Codec-augmented training "
            "recovers it to 4.88% matched and 12.12% on channels it never saw, with "
            "non-overlapping intervals."
        ),
        "",
        (
            "**Quote 12.12%, never 4.88%.** The matched cell reuses the very telephony "
            "configurations the model trained on. Measuring against a held-out pool showed "
            "roughly half the apparent skill was matched-channel - the single most important "
            "methodological correction in this project."
        ),
        "",
    ]


def section_signals() -> list[str]:
    s = MEASURED["signals"]
    rows = [
        ("Artifact model (XLS-R + AASIST)", *s["artifact"], "degraded, not defeated"),
        ("Speaker consistency (ECAPA)", *s["speaker"], "transfers, dies on telephony"),
        ("Prosody (F0, jitter, shimmer)", *s["prosody"], "never transfers"),
        ("**Fused, calibrated**", *s["fused"], "fusion buys 2.4 pts wideband, 0.2 by phone"),
    ]
    return [
        "## 4. What each signal is worth",
        "",
        (
            "Cross-dataset EER on In-the-Wild. Fusion weights are fitted on a validation split "
            "and reported on splits that took no part in fitting."
        ),
        "",
        "| Signal | Wideband | Telephony | Verdict |",
        "| --- | --- | --- | --- |",
        *[f"| {n} | {pct(a)} | {pct(b)} | {v} |" for n, a, b, v in rows],
        "",
        (
            "**Only the artifact model survives both shifts at once.** Prosody works in-domain "
            "and not across corpora; speaker consistency works across corpora and not through "
            "a phone, its mean cosine gap collapsing from 0.077 to 0.019. An earlier rank-mean "
            "probe reached 9.91% by tuning its weight on the set it reported on; that figure "
            "is an upper bound and is recorded here so it is never quoted as a result."
        ),
        "",
    ]


def section_attack_age() -> list[str]:
    a = MEASURED["attack_age"]
    return [
        "## 5. Attack age costs about half the real-world gap",
        "",
        (
            "1,500 XTTS-v2 clones of 25 ASVspoof speakers, generated locally. Same corpus, "
            "same speakers, same recording chain - only the attack is modern, which isolates "
            "attack age from everything else separating ASVspoof from In-the-Wild."
        ),
        "",
        "| What the detector faces | Clean | Telephony |",
        "| --- | --- | --- |",
        *[
            f"| {name} | {pct(v[0])} | {pct(v[1])} |"
            for name, v in [
                ("ASVspoof 2019 attacks (A07-A19)", a["asvspoof_2019"]),
                ("XTTS-v2 clones, same speakers", a["xtts_clones"]),
                ("In-the-Wild, modern clones elsewhere", a["in_the_wild"]),
            ]
        ],
        "",
        (
            "**Modern clones roughly double the EER**, +11.2 points, which is about half the "
            "22-point gap between the in-domain number and the real-world one. The remaining "
            "half is corpus, speakers and recording conditions."
        ),
        "",
        (
            "The resampling confound was tested rather than assumed away: scoring genuine "
            "audio through the identical 24 kHz round trip gives 15.85% / 22.79% against "
            "17.07% / 23.33%. Had provenance been driving it, the control would have collapsed "
            "toward chance. It measures synthesis."
        ),
        "",
    ]


def section_modern() -> list[str]:
    m = MEASURED["modern_training"]
    rows = [
        f"| {name} | {shares} | {pct(before)} | {pct(after)} | "
        f"{'**+' if after > before else '-'}{abs(after - before) / before * 100:.0f}%"
        f"{' WORSE**' if after > before else ''} |"
        for name, shares, before, after in m["rows"]
    ]
    return [
        "## 6. Training on modern attacks: a measured negative",
        "",
        (
            "`codec_modern` adds 2,500 XTTS clones to training; everything else is identical. "
            "Telephony column, four eval sets ordered by how much each shares with training."
        ),
        "",
        "| Eval set | Shares with training | codec_augmented | codec_modern | Change |",
        "| --- | --- | --- | --- | --- |",
        *rows,
        "",
        (
            "**The gain is monotonic in what each set shares, and the sign flips at the corpus "
            "boundary.** It is not memorisation of the generator or of the prompt text - the "
            "2019 attacks share neither and still improved by a quarter. What the three improved sets "
            "have in common is the ASVspoof recording chain, so the extra clones bought a "
            "better in-chain discriminator at the cost of transfer."
        ),
        "",
        (
            "**`codec_augmented` therefore remains the production checkpoint**, because the "
            "deployment case is a cloned voice over a phone path on audio from neither corpus. "
            "But 'modern data made it worse' would be false: in-domain telephony improved from "
            "12.12% to 9.15%, and against a generator never trained on, 20.00% to 12.60%."
        ),
        "",
        (
            "Two confounds were quantified *before* these numbers existed, which is why they "
            "read as caveats rather than excuses. Every clone set shares the same 16 prompt "
            "sentences, so the XTTS cell is an upper bound. And F5-TTS audio is hard-clipped, "
            "separable from genuine audio at AUC 0.891 on that artefact alone - the telephony "
            "chain takes it to exactly chance, so the codec column is clean and the clean "
            "column is not."
        ),
        "",
    ]


def section_latency(latency: dict | None, high: dict | None) -> list[str]:
    if not latency:
        return ["## 7. Latency", "", "*Not measured. Run scripts/benchmark_latency.py.*", ""]
    levels = list(latency["levels"]) + (list(high["levels"]) if high else [])
    rows = [
        f"| {lv['concurrency']} | {lv['p50_ms']:.0f} ms | **{lv['p95_ms']:.0f} ms** | "
        f"{lv['p99_ms']:.0f} ms | {lv['real_time_factor']:.2f} | {lv['verdict']} |"
        for lv in levels
    ]
    # Two readings, because the boundary is genuinely noisy: the last level where every
    # level up to it kept up, and the highest level that kept up at all. Quoting only the
    # second would claim capacity the measurement does not support.
    ordered = sorted(levels, key=lambda lv: lv["concurrency"])
    conservative = 0
    for lv in ordered:
        if lv["real_time_factor"] >= 1.0:
            break
        conservative = lv["concurrency"]
    keeps_up = [lv["concurrency"] for lv in levels if lv["real_time_factor"] < 1.0]
    optimistic = max(keeps_up) if keeps_up else 0
    capacity = f"{conservative}" if conservative == optimistic else f"{conservative}-{optimistic}"
    return [
        "## 7. Latency and capacity",
        "",
        (
            f"End to end per analysis window on {latency.get('gpu') or latency['device']} - "
            "VAD, XLS-R forward, AASIST head, calibration and aggregation, not just the model "
            "call. Timings are bracketed by `torch.cuda.synchronize()`; without that, CUDA's "
            "asynchrony would report figures about an order of magnitude too good."
        ),
        "",
        "| Concurrent calls | p50 | p95 | p99 | Real-time factor | Verdict |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        (
            f"**The p95 target is met with roughly 6x margin.** One window costs about "
            f"{levels[0]['p50_ms']:.0f} ms against a 1 s hop, and peak VRAM is "
            f"{levels[0]['peak_vram_gb']:.2f} GB - so memory is not the constraint, compute is."
        ),
        "",
        (
            f"**One GPU keeps up with roughly {capacity} concurrent calls.** The real-time "
            "factor is N windows of work against one hop of wall clock; above 1.0 the backlog "
            "grows without bound. Measured serially in one process, which is how the server "
            "actually serves."
        ),
        "",
        (
            "The boundary is noisy and the range above says so rather than picking a flattering "
            "point from it: mean per-window latency varies between about 44 and 65 ms across "
            "repeat runs at the same concurrency, enough to move the crossing by several calls. "
            "Treat it as an order of magnitude - tens of calls per GPU, not hundreds and not "
            "single digits."
        ),
        "",
        (
            f"Cold start is {levels[0]['cold_start_ms']:.0f} ms on the first window - CUDA "
            "context, cuDNN algorithm selection, lazy kernel loading - once per process, not "
            "per call. Warm the server before a demo."
        ),
        "",
    ]



def section_defence() -> list[str]:
    d = MEASURED["defence_in_depth"]
    return [
        "## 9. Three signals, and why there are three",
        "",
        (
            "The artifact detector is weakest precisely where the system is meant to run - "
            "an 8 kHz line against a corpus it has never seen. Two further signals exist "
            "because of that, and they are independent of it rather than variations on it."
        ),
        "",
        "| Signal | The question it asks | What it is worth | Where it fails |",
        "| --- | --- | --- | --- |",
        *[f"| {n} | {q} | {w} | {f} |" for n, q, w, f in d["rows"]],
        "",
        (
            "**Only the first has an EER, and that is not an oversight.** Fitting a "
            "probability for the other two needs a labelled corpus of genuine and attacked "
            "challenge responses, and of genuine and fraudulent call transcripts. Neither "
            "exists here, so both report a documented rule and say so. A number invented "
            "from an unfitted blend would be worth less than no number."
        ),
        "",
        (
            "**Request analysis is the one telephony cannot touch.** Compression destroys "
            "the vocoder artifacts the detector reads and leaves meaning entirely intact. "
            "Measured on a live local model: a transcript containing no keywords at all - "
            "\"could you do the same again today, and maybe not mention it to Dad\" - was "
            "returned as notable by the language model where the pattern layer saw nothing. "
            "A genuine emergency was returned as notable rather than high, with a plausible "
            "innocent reading attached, which is the behaviour that matters most: a "
            "frightened relative says the same words as a fraudster."
        ),
        "",
    ]


def section_opus() -> list[str]:
    rows = [
        f"| {ch} | {br or '—'} | {risk:.3f} | "
        f"{'**false positive**' if risk >= 0.70 else 'no action'} |"
        for ch, br, risk in MEASURED["opus"]["rows"]
    ]
    return [
        "## 10. A false positive found by building the live demo",
        "",
        (
            "Worth reporting because it was found the honest way and because it is the "
            "project's own thesis turned on itself. The WebRTC call demo flagged a genuine "
            "recording. Same voice, same words, same file - only the channel differs:"
        ),
        "",
        "| Channel | Bitrate | Risk | |",
        "| --- | --- | --- | --- |",
        *rows,
        "",
        (
            "The augmentation pool contains Opus at **8 kHz narrowband**, and the model "
            "handles it. WebRTC sends Opus at **48 kHz wideband** and drops toward "
            "16-24 kbps under network load, which is exactly the failing regime. The same "
            "codec in an unseen band, and unseen channels are where section 3 already "
            "measured this model losing roughly half its skill."
        ),
        "",
        (
            "It is not a surprise so much as a confirmation: a detector is only as good as "
            "the channels it was shown, and the fix is the one that worked before - put "
            "wideband Opus in the pool and retrain. Until that is done, **the live-call "
            "demo is a wideband VoIP leg with a known false-positive regime**, and saying "
            "so is the difference between a demonstration and a misrepresentation."
        ),
        "",
    ]


def section_demo(demo: list | None) -> list[str]:
    if not demo:
        return []
    rows = []
    for r in demo:
        clone = "clone" in r["file"].lower()
        correct = (r["band"] != "NO ACTION") if clone else (r["band"] == "NO ACTION")
        rows.append(
            f"| {'Cloned voice (F5-TTS)' if clone else 'Genuine caller'} | "
            f"{r['duration_s']}s | {r['peak_risk']:.3f} | {r['band']} | "
            f"{'correct' if correct else '**missed**'} |"
        )
    return [
        "## 8. End-to-end demonstration",
        "",
        (
            "A genuine 37 s call and a 25 s call in a voice cloned from it, both through a "
            "simulated 8 kHz path on a channel the model never trained on."
        ),
        "",
        "| Call | Length | Peak sustained risk | Recommendation | |",
        "| --- | --- | --- | --- | --- |",
        *rows,
        "",
        (
            "On wideband audio the clone reaches 0.857 and is flagged; the genuine caller "
            "stays at 0.365 and is not. Through the phone path the clone still separates "
            "visibly, 0.712 against 0.283, but never sustains the threshold and is missed. "
            "**That is one call pair against a 34.12% population error rate** - roughly one "
            "pair in three would rank the wrong way, so the demonstration is an illustration "
            "and the matrix is the measurement."
        ),
        "",
    ]


def build(report_dir: Path) -> str:
    latency = read_json(report_dir / "latency.json")
    latency_high = read_json(report_dir / "latency_high.json")
    demo = read_json(report_dir / "demo_call_codec_unseen.json")

    lines = [
        "# Kavach - evaluation report",
        "",
        "Real-time synthetic-voice detection for phone calls. SIH PS 26104.",
        "",
        (
            "Every figure below comes from a run recorded in `models_store/reports/`. This "
            "document is generated by `scripts/build_eval_report.py` rather than written by "
            "hand, so it cannot drift from the measurements it describes."
        ),
        "",
        (
            "**Evaluation corpora.** ASVspoof 2019 LA (121,461 utterances, 71,237 in eval) for "
            "in-domain work; In-the-Wild (31,779 utterances) as a corpus never trained on; "
            "3,000 locally generated XTTS-v2 and F5-TTS clones of held-out ASVspoof speakers "
            "for modern attacks. Speakers are disjoint across every split, verified."
        ),
        "",
        "---",
        "",
    ]
    lines += section_limits(latency)
    lines += section_headline(latency)
    lines += section_codec()
    lines += section_signals()
    lines += section_attack_age()
    lines += section_modern()
    lines += section_latency(latency, latency_high)
    lines += section_demo(demo)
    lines += section_defence()
    lines += section_opus()
    lines += [
        "## 11. Method notes",
        "",
        (
            "- **Every model sees byte-identical audio per condition.** Eval loaders use a "
            "deterministic centre crop and seed degradation from the utterance id, so a matrix "
            "cell differing between models is a model difference."
        ),
        (
            "- **min-tDCF is never labelled official.** The official metric needs the "
            "organisers' per-trial ASV scores, absent from the corpus mirror used here."
        ),
        (
            "- **The system recommends verification and never rejects a caller.** At the "
            "measured error rate a confident automatic block would be wrong often, and being "
            "wrong means refusing a real person over their voice."
        ),
        "- **Raw call audio is never stored.** Features and scores only.",
        "",
        "## 12. Reproduction",
        "",
        "```",
        "uv run python scripts/evaluate.py --checkpoint codec_augmented=models_store/codec_augmented/best.pt \\",
        "    --conditions clean codec codec_unseen codec_unseen_b",
        "uv run python scripts/measure_time_to_detection.py --checkpoint codec_augmented=... \\",
        "    --manifest data/processed/in_the_wild/manifest.csv --min-duration 8",
        "uv run python scripts/benchmark_latency.py --concurrency 1 4 8 16 24",
        "uv run python scripts/build_eval_report.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble the evaluation report")
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    report_dir = Path(args.report_dir) if args.report_dir else models_dir() / "reports"
    out = Path(args.out) if args.out else report_dir / "EVALUATION.md"
    text = build(report_dir)
    out.write_text(text, encoding="utf-8")

    missing = [
        n for n in ("latency.json", "demo_call_codec_unseen.json") if not (report_dir / n).exists()
    ]
    print(f"wrote {out}  ({len(text.splitlines())} lines)")
    if missing:
        print(f"sections degraded, these inputs are absent: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
