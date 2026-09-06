"""Streaming chunker: fixed-capacity ring buffer emitting overlapping analysis windows.

The serving path (Phase 5) feeds this from a WebSocket in arbitrarily-sized PCM bursts,
so it must handle partial frames, never reallocate in the hot path, and keep exact
absolute sample positions so every score can be tied back to a wall-clock offset in the
call. 2.0 s windows at 50% overlap means a fresh score every 1.0 s of audio, which is
what makes the 2-4 s time-to-detection target reachable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kavach.audio.io import TARGET_SR, cyclic_extend_audio

DEFAULT_WINDOW_S = 2.0
DEFAULT_HOP_S = 1.0


@dataclass(frozen=True)
class AudioChunk:
    """One analysis window, tagged with where it came from in the stream."""

    samples: np.ndarray
    index: int
    start_sample: int
    sample_rate: int
    is_partial: bool = False
    # A warmup chunk is emitted *before* a full window exists, so its padding stands in
    # for audio that has not arrived yet. The final flush chunk is padded too, but there
    # the padding stands in for audio that will never arrive - that is the last honest
    # look at the call, so the two are not interchangeable and get separate flags.
    is_warmup: bool = False

    @property
    def start_s(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_s(self) -> float:
        return (self.start_sample + self.samples.size) / self.sample_rate

    @property
    def duration_s(self) -> float:
        return self.samples.size / self.sample_rate


class StreamChunker:
    """Accumulates PCM and emits overlapping windows as soon as each one is complete.

    Not thread-safe by design: one chunker per stream, owned by that stream's task.
    """

    def __init__(
        self,
        sample_rate: int = TARGET_SR,
        window_s: float = DEFAULT_WINDOW_S,
        hop_s: float = DEFAULT_HOP_S,
        capacity_windows: int = 8,
        warmup_emit: bool = False,
        min_warmup_s: float = 1.0,
    ):
        if hop_s <= 0 or window_s <= 0:
            raise ValueError("window_s and hop_s must be positive")
        if hop_s > window_s:
            raise ValueError(f"hop_s ({hop_s}) may not exceed window_s ({window_s})")

        self.sample_rate = sample_rate
        self.window = round(window_s * sample_rate)
        self.hop = round(hop_s * sample_rate)
        self.warmup_emit = warmup_emit
        self.min_warmup_s = min_warmup_s
        self._last_warmup_count = 0
        self._capacity = max(self.window * capacity_windows, self.window * 2)
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._head = 0  # ring index of the oldest retained sample
        self._count = 0  # samples currently buffered
        self._consumed = 0  # absolute index of the oldest retained sample
        self._emitted = 0
        self._total_pushed = 0

    # -- properties ---------------------------------------------------------------

    @property
    def pending_samples(self) -> int:
        return self._count

    @property
    def total_samples_seen(self) -> int:
        return self._total_pushed

    @property
    def chunks_emitted(self) -> int:
        return self._emitted

    # -- core ---------------------------------------------------------------------

    def reset(self) -> None:
        self._buf[:] = 0.0
        self._head = self._count = self._consumed = self._emitted = self._total_pushed = 0
        self._last_warmup_count = 0

    def push(self, samples: np.ndarray) -> list[AudioChunk]:
        """Append PCM and return every window that became complete as a result.

        Accepts bursts of any size, including ones larger than the buffer capacity.
        """
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        self._total_pushed += data.size
        out: list[AudioChunk] = []

        offset = 0
        while offset < data.size:
            room = self._capacity - self._count
            if room == 0:
                # Caller is pushing faster than they drain. Drop the oldest hop so the
                # stream stays live rather than stalling on stale audio.
                self._drop(self.hop)
                room = self._capacity - self._count
            take = min(room, data.size - offset)
            self._write(data[offset : offset + take])
            offset += take
            out.extend(self._drain())
        return out

    def flush(self, min_fill: float = 0.5, pad: bool = True) -> AudioChunk | None:
        """Emit the trailing remainder at end-of-stream.

        min_fill guards against scoring a 0.1 s scrap: below that fraction of a full
        window there is not enough audio for the artifact detector to say anything
        honest, so nothing is emitted.
        """
        if self._count == 0 or self._count < int(self.window * min_fill):
            return None
        tail = self._peek(self._count)
        samples = (
            cyclic_extend_audio(tail, self.window, sample_rate=self.sample_rate)
            if pad and tail.size < self.window
            else tail
        )
        chunk = AudioChunk(
            samples=samples,
            index=self._emitted,
            start_sample=self._consumed,
            sample_rate=self.sample_rate,
            is_partial=True,
        )
        self._emitted += 1
        self._drop(self._count)
        return chunk

    # -- ring internals -----------------------------------------------------------

    def _write(self, data: np.ndarray) -> None:
        tail = (self._head + self._count) % self._capacity
        first = min(data.size, self._capacity - tail)
        self._buf[tail : tail + first] = data[:first]
        if first < data.size:
            self._buf[: data.size - first] = data[first:]
        self._count += data.size

    def _peek(self, n: int) -> np.ndarray:
        """Copy the n oldest samples out, unwrapping the ring."""
        first = min(n, self._capacity - self._head)
        if first == n:
            return self._buf[self._head : self._head + n].copy()
        return np.concatenate((self._buf[self._head :], self._buf[: n - first]))

    def _drop(self, n: int) -> None:
        n = min(n, self._count)
        self._head = (self._head + n) % self._capacity
        self._count -= n
        self._consumed += n

    def _drain(self) -> list[AudioChunk]:
        out: list[AudioChunk] = []

        # Progressive warmup: emit early padded chunks so UI graphs update in real-time from second 1
        if self.warmup_emit and self._count < self.window:
            min_samples = int(self.min_warmup_s * self.sample_rate)
            if self._count >= min_samples and (self._count - self._last_warmup_count) >= self.hop:
                tail = self._peek(self._count)
                padded = cyclic_extend_audio(tail, self.window, sample_rate=self.sample_rate)
                chunk = AudioChunk(
                    samples=padded,
                    index=self._emitted,
                    start_sample=self._consumed,
                    sample_rate=self.sample_rate,
                    is_partial=True,
                    is_warmup=True,
                )
                out.append(chunk)
                self._emitted += 1
                self._last_warmup_count = self._count

        while self._count >= self.window:
            chunk = AudioChunk(
                samples=self._peek(self.window),
                index=self._emitted,
                start_sample=self._consumed,
                sample_rate=self.sample_rate,
                is_partial=False,
            )
            out.append(chunk)
            self._emitted += 1
            self._drop(self.hop)
        return out


def chunk_array(
    x: np.ndarray,
    sample_rate: int = TARGET_SR,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float = DEFAULT_HOP_S,
    include_tail: bool = True,
) -> list[AudioChunk]:
    """Offline convenience: window a complete array exactly as the stream would."""
    chunker = StreamChunker(sample_rate, window_s, hop_s)
    chunks = chunker.push(x)
    if include_tail:
        tail = chunker.flush()
        if tail is not None:
            chunks.append(tail)
    return chunks
