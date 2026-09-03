# Kavach

Real-time detection of synthetic / cloned voices on phone calls.
Audio streams in live; the system emits a continuously-updating risk score.

Built for Smart India Hackathon, problem statement 26104.

## Why this is different

Published deepfake-audio detectors report >98% accuracy on clean studio recordings and
collapse to roughly 65-75% on real telephony audio. The reason is mundane: an 8 kHz
codec throws away the high-frequency vocoder artifacts that those detectors key on.

Kavach treats codec degradation as the primary problem rather than an afterthought.
Training and evaluation both run over G.711 / AMR-NB / Opus / GSM-degraded audio with
packet loss and jitter, and results are reported as a trained-on x evaluated-on matrix
instead of a single headline number.

**Kavach recommends verification. It never rejects a caller.**

## Quickstart

```bash
uv sync --extra dev
cp .env.example .env      # adjust paths if the repo is not at D:\kavach
uv run python scripts/doctor.py
```

`doctor.py` must pass before anything else. It verifies CUDA, VRAM, the ffmpeg
telephony encoders that Phase 1 depends on, and disk headroom.

On Windows without GNU make:

```powershell
.\make.ps1 doctor
.\make.ps1 test
```

## Layout

```
src/kavach/
  audio/     codec degradation, streaming chunker, VAD
  features/  SSL embeddings, prosody, silence forensics
  models/    AASIST spoof head, speaker verification
  fusion/    calibrated score fusion + temporal aggregation
  serving/   FastAPI websocket + REST
scripts/     doctor, training, demos
configs/     degradation and training configs
data/        datasets, caches, samples  (gitignored)
models_store/ checkpoints                (gitignored)
```

## Status

Phases 0-1 complete and accepted; Phase 2 (artifact detector) all but the final
evaluation. See **[HANDOFF.md](HANDOFF.md)** for the current build state, measured
numbers, decisions and the ordered plan, and `CLAUDE.md` for build rules and honest
target metrics.

## Privacy

Raw call audio is never stored by default. The database holds extracted features and
scores only.
