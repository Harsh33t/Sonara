"""Score a corpus the way the stream sees it: one row per analysis window.

The eval matrix scores one 4 s centre crop per utterance, which answers "is this file
synthetic". The streaming path asks a different question every second of a call, and
anything measuring latency, calibration-per-chunk, or a live risk trajectory needs the
windows rather than the summary.

Degradation goes through `SpoofDataset.planned_variant` and `.degrade` rather than being
reimplemented here: the same variant selection, the same seeded ffmpeg chain, the same disk
cache. A second implementation would drift from the one the matrix used, and then a latency
number would belong to a detector nobody had measured.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from kavach.audio.chunker import chunk_array
from kavach.audio.io import TARGET_SR, load_audio
from kavach.audio.vad import SileroVAD
from kavach.data.asvspoof import Manifest
from kavach.data.dataset import SpoofDataset


class ChunkedUtterances(Dataset):
    """One item per utterance, carrying every analysis window cut from it."""

    def __init__(
        self,
        manifest: Manifest,
        base: SpoofDataset,
        window_s: float,
        hop_s: float,
        use_vad: bool = True,
    ):
        self.manifest = manifest
        self.base = base
        self.window_s = window_s
        self.hop_s = hop_s
        self.use_vad = use_vad
        self._vad: SileroVAD | None = None

    def __len__(self) -> int:
        return len(self.manifest)

    def _speech_seconds(self, audio: np.ndarray, rate: int, chunks) -> list[float]:
        """Speech each window *adds*, from VAD run on the degraded audio.

        On the degraded audio deliberately, not the clean source: in deployment the VAD
        sees only what came through the channel, and giving the metric a cleaner signal
        than production has would flatter it.

        Each window is charged only for the audio it brings that the previous one did not.
        Windows overlap by `window - hop`, so at 4 s on a 1 s hop every second of speech
        appears in four of them; charging each window its whole content counted every
        second about four times and inflated the clock the latency is reported in. Only
        the first window is charged in full, because only it is all new.
        """
        if self._vad is None and self.use_vad:
            self._vad = SileroVAD()
        spans = np.zeros((0, 2))
        if self.use_vad:
            speech = self._vad.segment(audio, rate).speech
            if speech:
                spans = np.array([[s.start_s, s.end_s] for s in speech])

        out, previous_end = [], None
        for chunk in chunks:
            start = chunk.start_s if previous_end is None else max(chunk.start_s, previous_end)
            new_s = max(chunk.end_s - start, 0.0)
            previous_end = max(chunk.end_s, previous_end or 0.0)
            if not self.use_vad:
                out.append(new_s)
                continue
            if not spans.size or new_s <= 0.0:
                out.append(0.0)
                continue
            overlap = np.minimum(spans[:, 1], chunk.end_s) - np.maximum(spans[:, 0], start)
            out.append(float(np.clip(overlap, 0.0, None).sum()))
        return out

    def __getitem__(self, index: int) -> dict:
        utt = self.manifest[index]
        audio, rate = load_audio(utt.path, target_sr=TARGET_SR)
        variant = self.base.planned_variant(utt.utt_id)
        if variant >= 0:
            audio, rate = self.base.degrade(utt.utt_id, variant, audio, rate)

        chunks = chunk_array(audio, rate, self.window_s, self.hop_s)
        speech = self._speech_seconds(audio, rate, chunks)
        waveforms = (
            np.stack([c.samples for c in chunks]) if chunks else np.zeros((0, 1), np.float32)
        )
        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(waveforms, dtype=np.float32)),
            "speech_s": speech,
            "label": int(utt.label),
            "utt_id": utt.utt_id,
            "speaker_id": utt.speaker_id,
            "system_id": utt.system_id,
        }


def collate(batch: list[dict]) -> dict:
    """Flatten every utterance's windows into one tensor, keeping the boundaries."""
    batch = [item for item in batch if item["waveform"].shape[0] > 0]
    if not batch:
        return {"waveform": torch.zeros(0), "counts": []}
    return {
        "waveform": torch.cat([item["waveform"] for item in batch], dim=0),
        "counts": [item["waveform"].shape[0] for item in batch],
        "speech_s": [item["speech_s"] for item in batch],
        "label": [item["label"] for item in batch],
        "utt_id": [item["utt_id"] for item in batch],
        "speaker_id": [item["speaker_id"] for item in batch],
        "system_id": [item["system_id"] for item in batch],
    }


def score_chunks(
    model,
    extractor,
    dataset: ChunkedUtterances,
    batch_size: int = 4,
    workers: int = 6,
    amp: bool = True,
) -> pd.DataFrame:
    """One row per window: the model's raw logit, plus where the window came from."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate,
        pin_memory=True,
    )
    device = next(model.parameters()).device
    model.eval()
    rows: list[dict] = []

    with torch.no_grad():
        for batch in loader:
            if not batch.get("counts"):
                continue
            features = extractor(batch["waveform"].to(device, non_blocking=True)).float()
            with torch.amp.autocast("cuda", enabled=amp):
                scores = model.score(features)
            scores = scores.float().cpu().numpy()

            offset = 0
            for i, count in enumerate(batch["counts"]):
                for j in range(count):
                    rows.append(
                        {
                            "utt_id": batch["utt_id"][i],
                            "speaker_id": batch["speaker_id"][i],
                            "system_id": batch["system_id"][i],
                            "label": batch["label"][i],
                            "chunk": j,
                            "speech_s": batch["speech_s"][i][j],
                            "artifact": float(scores[offset + j]),
                        }
                    )
                offset += count
    return pd.DataFrame(rows)
