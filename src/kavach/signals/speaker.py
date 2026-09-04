"""ECAPA-TDNN speaker consistency: is this the voice we enrolled?

This is the signal built for the actual demo. A judge speaks, then a clone of their voice
speaks. Every other signal in Kavach asks "was this audio generated?" from production
artifacts; this one asks "is this the same person?" from identity. Those fail in different
ways, which is the entire reason for fusing them.

It is also the signal with the strictest rule attached, stated in CLAUDE.md and enforced
here: **with no enrollment there is no score.** Not 0.5, not "probably fine" - `None`,
with status `no_enrollment`. A speaker-consistency number invented for a caller nobody
enrolled would be a fabricated measurement about a real person, and the recommendation
built on it would be unfalsifiable.

The score reported is `(cosine + 1) / 2`, a monotone map of cosine similarity into the
[0, 1] range the SignalScore contract requires. **It is not a calibrated probability** -
it is a similarity, rank-preserved. EER and AUC are invariant to monotone transforms so
evaluation is unaffected, and Phase 4 is where calibration belongs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kavach.audio.io import TARGET_SR
from kavach.signals.base import INSUFFICIENT_AUDIO, NO_ENROLLMENT, OK, SignalScore

# The SpeechBrain recipe trained on VoxCeleb. 192-dimensional embeddings.
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
EMBEDDING_DIM = 192

# ECAPA on well under a second of audio is dominated by whatever phoneme happened to fall
# in the window. Below this the answer is noise wearing a confident number.
MIN_AUDIO_SAMPLES = int(1.0 * TARGET_SR)


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.atleast_2d(np.asarray(matrix, dtype=np.float64))
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class EcapaEmbedder:
    """Wraps the pretrained ECAPA-TDNN encoder. Loaded lazily and once."""

    def __init__(self, device: str = "cuda:0", source: str = ECAPA_SOURCE):
        self.device = device
        self.source = source
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier

            from kavach.utils.paths import cache_dir

            device = self.device if torch.cuda.is_available() else "cpu"
            self._model = EncoderClassifier.from_hparams(
                source=self.source,
                savedir=str(cache_dir() / "speechbrain" / self.source.split("/")[-1]),
                run_opts={"device": device},
            )
        return self._model

    def embed(self, audio: np.ndarray, sample_rate: int = TARGET_SR) -> np.ndarray:
        """Embedding for one utterance, L2-normalised. Shape (EMBEDDING_DIM,)."""
        return self.embed_batch([audio], sample_rate)[0]

    def embed_batch(
        self, batch: list[np.ndarray], sample_rate: int = TARGET_SR
    ) -> np.ndarray:
        """Embeddings for a list of equal-or-unequal length utterances.

        Shorter items are zero-padded to the longest and their true lengths passed to
        SpeechBrain, so padding does not leak into the statistics pooling.
        """
        import torch

        if sample_rate != TARGET_SR:
            raise ValueError(f"ECAPA expects {TARGET_SR} Hz audio, got {sample_rate}")
        if not batch:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float64)

        lengths = np.array([len(np.asarray(a).reshape(-1)) for a in batch], dtype=np.float64)
        longest = int(lengths.max())
        padded = np.zeros((len(batch), longest), dtype=np.float32)
        for row, audio in enumerate(batch):
            flat = np.asarray(audio, dtype=np.float32).reshape(-1)
            padded[row, : flat.size] = flat

        with torch.no_grad():
            embeddings = self.model.encode_batch(
                torch.from_numpy(padded),
                wav_lens=torch.from_numpy(lengths / longest).float(),
            )
        return _l2_normalise(embeddings.squeeze(1).cpu().numpy())


@dataclass
class Enrollment:
    """One speaker's reference embedding, plus what it was built from."""

    speaker_id: str
    centroid: np.ndarray
    n_utterances: int
    utt_ids: tuple[str, ...] = ()

    def similarity(self, embedding: np.ndarray) -> float:
        """Cosine similarity. Both sides are L2-normalised, so this is a dot product."""
        return float(np.dot(_l2_normalise(self.centroid)[0], _l2_normalise(embedding)[0]))


class SpeakerConsistency:
    """Scores audio against enrolled speakers, or refuses when none is enrolled."""

    name = "speaker"

    def __init__(self, embedder: EcapaEmbedder | None = None):
        self.embedder = embedder or EcapaEmbedder()
        self.enrollments: dict[str, Enrollment] = {}

    # -- enrollment -----------------------------------------------------------------

    def enroll(
        self,
        speaker_id: str,
        clips: list[np.ndarray],
        sample_rate: int = TARGET_SR,
        utt_ids: tuple[str, ...] = (),
    ) -> Enrollment:
        """Build a reference from genuine clips of one speaker.

        The centroid is the mean of L2-normalised embeddings, renormalised - the standard
        recipe. Clips used here must never appear in evaluation; an enrolled utterance
        scored against its own centroid measures nothing.
        """
        usable = [c for c in clips if np.asarray(c).size >= MIN_AUDIO_SAMPLES]
        if not usable:
            raise ValueError(
                f"{speaker_id}: no clip reaches the {MIN_AUDIO_SAMPLES / TARGET_SR:.1f}s "
                "minimum, so an enrollment would be built from noise"
            )
        embeddings = self.embedder.embed_batch(usable, sample_rate)
        centroid = _l2_normalise(embeddings.mean(axis=0, keepdims=True))
        enrollment = Enrollment(speaker_id, centroid, len(usable), tuple(utt_ids))
        self.enrollments[speaker_id] = enrollment
        return enrollment

    def enroll_embeddings(
        self, speaker_id: str, embeddings: np.ndarray, utt_ids: tuple[str, ...] = ()
    ) -> Enrollment:
        """Enroll from already-computed embeddings, for batched offline evaluation."""
        matrix = _l2_normalise(embeddings)
        centroid = _l2_normalise(matrix.mean(axis=0, keepdims=True))
        enrollment = Enrollment(speaker_id, centroid, len(matrix), tuple(utt_ids))
        self.enrollments[speaker_id] = enrollment
        return enrollment

    @property
    def is_enrolled(self) -> bool:
        return bool(self.enrollments)

    # -- scoring --------------------------------------------------------------------

    def score(
        self, audio: np.ndarray, speaker_id: str | None = None, sample_rate: int = TARGET_SR
    ) -> SignalScore:
        """Compare audio against an enrolled speaker.

        Returns `no_enrollment` when there is nothing to compare against - the case
        CLAUDE.md singles out. This is the normal state for an unknown caller, not an
        error, and the fusion layer must proceed without this signal rather than
        substituting one.
        """
        if not self.enrollments:
            return SignalScore.unavailable(
                self.name, NO_ENROLLMENT,
                "no speaker has been enrolled; consistency is undefined",
            )
        if speaker_id is not None and speaker_id not in self.enrollments:
            return SignalScore.unavailable(
                self.name, NO_ENROLLMENT,
                f"speaker {speaker_id!r} is not enrolled",
            )

        flat = np.asarray(audio, dtype=np.float32).reshape(-1)
        if flat.size < MIN_AUDIO_SAMPLES:
            return SignalScore.unavailable(
                self.name, INSUFFICIENT_AUDIO,
                f"{flat.size / sample_rate:.2f}s of audio, need "
                f"{MIN_AUDIO_SAMPLES / TARGET_SR:.1f}s",
            )

        embedding = self.embedder.embed(flat, sample_rate)
        return self.score_embedding(embedding, speaker_id)

    def score_embedding(
        self, embedding: np.ndarray, speaker_id: str | None = None
    ) -> SignalScore:
        """Score a precomputed embedding. Used by the batched offline evaluation."""
        if not self.enrollments:
            return SignalScore.unavailable(
                self.name, NO_ENROLLMENT, "no speaker has been enrolled"
            )
        if speaker_id is not None:
            if speaker_id not in self.enrollments:
                return SignalScore.unavailable(
                    self.name, NO_ENROLLMENT, f"speaker {speaker_id!r} is not enrolled"
                )
            enrollment = self.enrollments[speaker_id]
            similarity = enrollment.similarity(embedding)
        else:
            # No claimed identity: compare against the closest enrolled speaker.
            best = max(
                self.enrollments.values(), key=lambda e: e.similarity(embedding)
            )
            enrollment, similarity = best, best.similarity(embedding)

        return SignalScore(
            name=self.name,
            # Monotone map of cosine into [0, 1]. A similarity, not a calibrated
            # probability - Phase 4 calibrates, EER is unaffected either way.
            score=float((similarity + 1.0) / 2.0),
            status=OK,
            features={
                "cosine_similarity": float(similarity),
                "enrollment_utterances": float(enrollment.n_utterances),
            },
            detail=f"vs enrolled speaker {enrollment.speaker_id!r}",
        )

    # -- persistence ----------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            **{f"centroid::{k}": v.centroid for k, v in self.enrollments.items()},
        )
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    k: {"n_utterances": v.n_utterances, "utt_ids": list(v.utt_ids)}
                    for k, v in self.enrollments.items()
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return path
