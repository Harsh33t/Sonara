"""Plumbing of the time-to-detection measurement.

The GPU part of that script is one model call; everything that can go quietly wrong is
around it. A window's speech seconds decide both the decay and the clock, a speaker split
that overlaps would calibrate the threshold on the speakers it is reported on, and a
regrouping that loses chunk order would feed the aggregator a call played out of sequence.
None of those raise.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from kavach.audio.chunker import chunk_array
from kavach.audio.vad import Segment

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def ttd():
    spec = importlib.util.spec_from_file_location(
        "kavach_ttd", _SCRIPTS / "measure_time_to_detection.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StubVad:
    """Stands in for Silero so the overlap arithmetic can be checked against known spans."""

    def __init__(self, spans_s, rate=16000):
        self.spans_s = spans_s
        self.rate = rate

    def segment(self, audio, rate):
        speech = [
            Segment(int(a * self.rate), int(b * self.rate), self.rate) for a, b in self.spans_s
        ]
        return type("R", (), {"speech": speech})()


def chunked(ttd, use_vad=True, spans=None):
    obj = ttd.ChunkedUtterances(manifest=None, base=None, window_s=4.0, hop_s=1.0, use_vad=use_vad)
    if spans is not None:
        obj._vad = StubVad(spans)
    return obj


# -- the speech clock -----------------------------------------------------------------


def test_speech_seconds_counts_only_the_overlap_with_speech(ttd):
    """A window contributes the speech in the region it *adds*, not in its whole span.

    An earlier version charged each window its full content, which counted every second
    of a call about four times at a 4 s window on a 1 s hop.
    """
    audio = np.zeros(16000 * 10, dtype=np.float32)
    chunks = chunk_array(audio, 16000, 4.0, 1.0, include_tail=False)
    # Speech from 0-2 s and 6-10 s; the 2-6 s stretch is a pause.
    speech = chunked(ttd, spans=[(0.0, 2.0), (6.0, 10.0)])._speech_seconds(audio, 16000, chunks)

    assert speech[0] == pytest.approx(2.0)  # first window is all new: 0-2 s of speech
    assert speech[2] == pytest.approx(0.0)  # window 2-6 s adds 5-6 s, inside the pause
    assert speech[-1] == pytest.approx(1.0)  # window 6-10 s adds only 9-10 s
    assert sum(speech) == pytest.approx(6.0)  # 2 s + 4 s, the real speech in the clip


def test_a_window_with_no_speech_scores_zero_rather_than_its_duration(ttd):
    audio = np.zeros(16000 * 6, dtype=np.float32)
    chunks = chunk_array(audio, 16000, 4.0, 1.0, include_tail=False)
    speech = chunked(ttd, spans=[])._speech_seconds(audio, 16000, chunks)
    assert speech == [0.0] * len(chunks)


def test_without_vad_a_window_is_worth_the_audio_it_adds(ttd):
    """With the VAD off the clock is wall-clock audio, which still must not double-count."""
    audio = np.zeros(16000 * 8, dtype=np.float32)
    chunks = chunk_array(audio, 16000, 4.0, 1.0, include_tail=False)
    speech = chunked(ttd, use_vad=False)._speech_seconds(audio, 16000, chunks)
    assert speech[0] == pytest.approx(4.0)
    assert all(s == pytest.approx(1.0) for s in speech[1:])
    assert sum(speech) == pytest.approx(chunks[-1].end_s)


def test_speech_never_exceeds_the_window(ttd):
    audio = np.zeros(16000 * 12, dtype=np.float32)
    chunks = chunk_array(audio, 16000, 4.0, 1.0, include_tail=False)
    speech = chunked(ttd, spans=[(0.0, 12.0)])._speech_seconds(audio, 16000, chunks)
    assert max(speech) <= 4.0 + 1e-9


# -- batching -------------------------------------------------------------------------


def item(n_chunks, utt_id, label=0, speaker="s1"):
    return {
        "waveform": torch.zeros(n_chunks, 64000),
        "speech_s": [1.0] * n_chunks,
        "label": label,
        "utt_id": utt_id,
        "speaker_id": speaker,
        "system_id": "-",
    }


def test_collate_keeps_the_utterance_boundaries(ttd):
    batch = ttd.collate([item(3, "a"), item(5, "b")])
    assert batch["counts"] == [3, 5]
    assert batch["waveform"].shape[0] == 8


def test_collate_drops_an_utterance_too_short_to_yield_a_window(ttd):
    batch = ttd.collate([item(0, "empty"), item(4, "b")])
    assert batch["counts"] == [4]
    assert batch["utt_id"] == ["b"]


def test_a_batch_of_nothing_is_survivable(ttd):
    batch = ttd.collate([item(0, "a"), item(0, "b")])
    assert not batch["counts"]


# -- the speaker split --------------------------------------------------------------


def test_the_calibration_and_report_speakers_never_overlap(ttd):
    frame = pd.DataFrame({"speaker_id": [f"s{i % 17}" for i in range(500)]})
    fit, held = ttd.speaker_split(frame, seed=0)
    assert not set(fit) & set(held)
    assert set(fit) | set(held) == set(frame["speaker_id"])


def test_the_split_is_reproducible_from_its_seed(ttd):
    frame = pd.DataFrame({"speaker_id": [f"s{i % 12}" for i in range(200)]})
    assert list(ttd.speaker_split(frame, 7)[0]) == list(ttd.speaker_split(frame, 7)[0])
    assert list(ttd.speaker_split(frame, 7)[0]) != list(ttd.speaker_split(frame, 8)[0])


# -- regrouping ---------------------------------------------------------------------


def scored(utt_id, risks, label, speech=1.0):
    return pd.DataFrame(
        {
            "utt_id": utt_id,
            "chunk": range(len(risks)),
            "risk": risks,
            "label": label,
            "speech_s": speech,
        }
    )


def test_streams_are_regrouped_in_chunk_order(ttd):
    frame = scored("a", [0.1, 0.5, 0.9], label=0)
    shuffled = frame.sample(frac=1.0, random_state=3)
    streams, _ = ttd.streams_from(shuffled)
    assert len(streams) == 1
    assert streams[0][1] == pytest.approx([0.1, 0.5, 0.9])


def test_each_call_becomes_its_own_stream(ttd):
    frame = pd.concat([scored("a", [0.9] * 4, 0), scored("b", [0.1] * 4, 1)])
    streams, durations = ttd.streams_from(frame)
    assert len(streams) == 2
    assert {label for label, _ in streams} == {0, 1}
    assert all(len(d) == 4 for d in durations)


# -- the measurement ------------------------------------------------------------------


def test_undetected_calls_lower_the_detection_rate_rather_than_the_median(ttd):
    frame = pd.concat(
        [scored(f"hit{i}", [0.99] * 6, 0) for i in range(3)]
        + [scored(f"miss{i}", [0.30] * 6, 0) for i in range(3)]
    )
    rows = {r["threshold"]: r for r in ttd.measure(frame, half_life_s=1.5, use_vad=True)}
    row = rows[0.90]
    assert row["n_spoof"] == 6
    assert row["n_detected"] == 3
    assert row["detection_rate"] == pytest.approx(0.5)
    assert row["median_s"] == pytest.approx(2.0)


def test_bonafide_crossings_are_counted_as_false_alarms(ttd):
    frame = pd.concat(
        [scored("spoof", [0.99] * 6, 0)]
        + [scored(f"clean{i}", [0.99] * 6, 1) for i in range(2)]
        + [scored(f"quiet{i}", [0.02] * 6, 1) for i in range(6)]
    )
    row = {r["threshold"]: r for r in ttd.measure(frame, 1.5, True)}[0.90]
    assert row["n_bonafide"] == 8
    assert row["n_false_alarm"] == 2
    assert row["false_alarm_rate"] == pytest.approx(0.25)


def test_a_silent_window_is_skipped_and_does_not_stall_the_call(ttd):
    """Zero-speech windows must not reach the aggregator, which refuses them - and must
    not advance the clock either, or a pause would be billed as time-to-detect."""
    frame = scored("a", [0.99, 0.99, 0.99], label=0)
    frame.loc[frame["chunk"] == 0, "speech_s"] = 0.0
    row = {r["threshold"]: r for r in ttd.measure(frame, 1.5, True)}[0.90]
    assert row["n_detected"] == 1
    assert row["median_s"] == pytest.approx(2.0)


def test_every_threshold_is_reported(ttd):
    frame = scored("a", [0.93] * 8, 0)
    rows = ttd.measure(frame, 1.5, True)
    assert [r["threshold"] for r in rows] == list(ttd.THRESHOLDS)
    by_threshold = {r["threshold"]: r for r in rows}
    assert by_threshold[0.80]["n_detected"] == 1
    assert by_threshold[0.95]["n_detected"] == 0


def test_nothing_detected_reports_none_not_zero(ttd):
    frame = scored("a", [0.2] * 8, 0)
    row = {r["threshold"]: r for r in ttd.measure(frame, 1.5, True)}[0.90]
    assert row["median_s"] is None
    assert row["p90_s"] is None
    assert row["detection_rate"] == 0.0


def test_the_report_renders_with_the_numbers_it_was_given(ttd):
    frame = pd.concat([scored("a", [0.99] * 6, 0), scored("b", [0.01] * 6, 1)])
    report = {
        "corpus": "in_the_wild",
        "n_utterances": 2,
        "n_speakers": 2,
        "min_duration_s": 8.0,
        "window_s": 4.0,
        "hop_s": 1.0,
        "half_life_s": 1.5,
        "speech_clock": "vad",
        "n_calibration_speakers": 1,
        "n_report_speakers": 1,
        "models": {
            "codec_augmented": {
                "codec_unseen": {
                    "chunk_eer": 0.3412,
                    "n_chunks": 12,
                    "ece": 0.079,
                    "latency": ttd.measure(frame, 1.5, True),
                }
            }
        },
    }
    text = ttd.render(report)
    assert "34.12%" in text
    assert "in_the_wild" in text
    assert "false alarm" in text.lower()
    assert "censored" in text


# -- the speech clock must not double-count overlap ------------------------------------


def test_windows_are_charged_only_for_the_audio_they_add(ttd):
    """At a 4 s window on a 1 s hop every second sits in four windows. Charging each
    window its full content counted every second roughly four times, which inflated the
    clock time-to-detection is reported in - the latency, not the detection rate."""
    audio = np.zeros(16000 * 20, dtype=np.float32)
    chunks = chunk_array(audio, 16000, 4.0, 1.0, include_tail=False)
    speech = chunked(ttd, spans=[(0.0, 20.0)])._speech_seconds(audio, 16000, chunks)

    assert sum(speech) <= 20.0 + 1e-6  # never more than the audio contains
    assert speech[0] == pytest.approx(4.0)  # the first window is entirely new
    assert all(s == pytest.approx(1.0) for s in speech[1:])  # the rest add one hop each


def test_the_clock_matches_the_vad_total_when_all_speech(ttd):
    audio = np.zeros(16000 * 15, dtype=np.float32)
    chunks = chunk_array(audio, 16000, 4.0, 1.0, include_tail=False)
    speech = chunked(ttd, spans=[(0.0, 15.0)])._speech_seconds(audio, 16000, chunks)
    assert sum(speech) == pytest.approx(chunks[-1].end_s)


def test_a_pause_is_still_excluded_from_the_added_audio(ttd):
    audio = np.zeros(16000 * 12, dtype=np.float32)
    chunks = chunk_array(audio, 16000, 4.0, 1.0, include_tail=False)
    speech = chunked(ttd, spans=[(0.0, 3.0), (8.0, 12.0)])._speech_seconds(audio, 16000, chunks)
    assert sum(speech) == pytest.approx(7.0, abs=1e-6)  # 3 s + 4 s of real speech
