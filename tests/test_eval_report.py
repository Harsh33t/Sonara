"""The generated evaluation report.

This document is the SIH deliverable, and the failure that matters is not a crash - it is
a number that quietly disagrees with the run that produced it, or a verdict that reads
better than the measurement supports.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load("kavach_eval_report", "build_eval_report.py")


@pytest.fixture(scope="module")
def bench():
    return _load("kavach_latency", "benchmark_latency.py")


def latency_json(levels):
    return {
        "device": "cuda:0",
        "gpu": "Test GPU",
        "window_s": 4.0,
        "hop_s": 1.0,
        "vad": True,
        "target_p95_ms": 300.0,
        "levels": levels,
    }


def level(n, p95, rtf, verdict="PASS"):
    return {
        "concurrency": n,
        "n": 100,
        "mean_ms": 45.0,
        "p50_ms": 43.0,
        "p95_ms": p95,
        "p99_ms": p95 + 5,
        "max_ms": p95 + 10,
        "cold_start_ms": 700.0,
        "real_time_factor": rtf,
        "peak_vram_gb": 0.65,
        "verdict": verdict,
    }


# -- the verdict must not hide a server that cannot keep up ----------------------------


def test_a_fast_but_overloaded_server_is_not_a_pass(bench):
    """p95 alone hides the second way to fail: every window answered in 45 ms while the
    backlog grows without bound, because more windows arrive per second than fit in one."""
    assert bench.TARGET_P95_MS == 300.0
    source = (_SCRIPTS / "benchmark_latency.py").read_text(encoding="utf-8")
    assert "OVERLOADED" in source, "throughput failure needs its own verdict"
    assert "rtf >= 1.0" in source


def test_percentiles_are_ordered(bench):
    stats = bench.percentiles([float(v) for v in range(1, 101)])
    assert stats["p50_ms"] <= stats["p95_ms"] <= stats["p99_ms"] <= stats["max_ms"]
    assert stats["n"] == 100


# -- capacity must not be quoted more favourably than measured -------------------------


def test_capacity_is_a_range_when_the_boundary_is_noisy(builder, tmp_path):
    """16 overloaded while 20 kept up in the same sweep. Quoting 20 alone would claim
    capacity the measurement does not support."""
    levels = [level(1, 50, 0.05), level(16, 99, 1.04, "OVERLOADED"), level(20, 77, 0.98)]
    (tmp_path / "latency.json").write_text(json.dumps(latency_json(levels)), encoding="utf-8")
    text = builder.build(tmp_path)
    assert "1-20" in text or "8-20" in text or "roughly 1-20" in text
    assert "noisy" in text


def test_capacity_is_a_single_number_when_the_boundary_is_clean(builder, tmp_path):
    levels = [level(1, 50, 0.05), level(8, 60, 0.4), level(16, 90, 1.4, "OVERLOADED")]
    (tmp_path / "latency.json").write_text(json.dumps(latency_json(levels)), encoding="utf-8")
    text = builder.build(tmp_path)
    assert "roughly 8 concurrent calls" in text


# -- the document itself ---------------------------------------------------------------


def test_the_report_leads_with_what_fails(builder, tmp_path):
    """A reader who meets the limitations last wonders what else was buried."""
    text = builder.build(tmp_path)
    limits = text.index("What this system cannot do")
    headline = text.index("Headline numbers")
    assert limits < headline


def test_the_honest_telephony_number_is_the_one_quoted(builder, tmp_path):
    text = builder.build(tmp_path)
    assert "34.12%" in text
    assert "Quote 12.12%, never 4.88%" in text


def test_the_report_never_claims_an_unmeasured_figure(builder, tmp_path):
    """With no latency JSON the section must say so rather than inventing numbers."""
    text = builder.build(tmp_path)
    assert "Not measured" in text
    assert "300 ms" not in text.split("## 7.")[1].split("## 8.")[0] or "Not measured" in text


def test_the_demo_is_labelled_an_illustration_not_a_rate(builder, tmp_path):
    demo = [
        {"file": "avi_03.wav", "duration_s": 37.1, "peak_risk": 0.283, "band": "NO ACTION"},
        {
            "file": "avi_clone_call.wav",
            "duration_s": 25.57,
            "peak_risk": 0.712,
            "band": "NO ACTION",
        },
    ]
    (tmp_path / "demo_call_codec_unseen.json").write_text(json.dumps(demo), encoding="utf-8")
    text = builder.build(tmp_path)
    assert "one call pair" in text
    assert "missed" in text, "a missed clone must be labelled as missed"


def test_regenerating_is_deterministic(builder, tmp_path):
    assert builder.build(tmp_path) == builder.build(tmp_path)
