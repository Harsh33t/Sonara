# Kavach — persistent build rules

> **New session: read [HANDOFF.md](HANDOFF.md), then [TASKS.md](TASKS.md), immediately
> after this file.**
> This file is the *contract* (how to behave). HANDOFF.md is the *state* (where the
> build is, what has been measured, what broke and why). TASKS.md is the *checklist*
> (what to do next, and which task to pick up first).
> Update HANDOFF.md at the end of any session that changes the build state, and update
> TASKS.md whenever a task changes state.

Real-time synthetic-voice (cloned/AI) detection for phone calls. SIH PS 26104.
A judge speaks, then a clone of their voice speaks; the risk score must visibly
diverge within ~3 seconds. This must be a working system, not a demo shell.

**Core differentiator:** most deepfake-audio detectors score >98% on clean studio
audio and collapse to ~65-75% on real telephony, because 8 kHz codec compression
destroys the high-frequency vocoder artifacts they rely on. Kavach trains and
evaluates on codec-degraded audio and reports honest cross-dataset numbers.
The codec pipeline is Phase 1, before any model work.

## Operating rules

**ASK AVI protocol** — when something needs a human, print exactly this and stop:

```
=== ASK AVI ===
NEED:      <one line>
WHY:       <one line>
DO THIS:   <numbered, copy-pasteable steps>
EXPECTED:  <what to paste back / what file should exist>
BLOCKING:  <yes = stop entirely | no = continue other tasks>
===============
```

**Checkpoints** — at the end of each phase: run the acceptance test, paste the real
terminal output (not a description), give a 3-line summary (works / stubbed / next).
Never start Phase N+1 while Phase N's acceptance test fails.

**No fake work**
- Never mock an ML output. No placeholder scores. Untrained model => `{"status": "model_not_trained"}`.
- Never claim training succeeded without loss/EER curves from an actual run.
- Never leave a `TODO` body. Implement it or raise ASK AVI.
- Didn't run it => say "I have not run this." Estimated number => label `[ESTIMATED]`.

**Build order** — backend returns real scores before any frontend work.

**Push protocol** — when Avi says "push", never commit straight to `main`. Every batch of
new code goes in through a pull request, then gets merged:
1. `git checkout -b <topic>` off an up-to-date `main`, commit the work there.
2. `git push -u origin <topic>`
3. `gh pr create --base main --title "<plain English>" --body "<what and why>"`
4. `gh pr merge <n> --merge --delete-branch` — a **merge commit**, never `--squash`.
   Squashing collapses the individual commits, which is the whole point of the exercise.
5. `git checkout main && git pull`
The repo is private, so the contribution graph only shows it while GitHub profile setting
*Include private contributions on my profile* is enabled.

## Anti-patterns
- Frontend before the backend returns real scores.
- Downloading a full multi-hundred-GB dataset without asking.
- Unfreezing the SSL front-end "for accuracy" — it will OOM at 12 GB.
- Reporting one accuracy number instead of EER + the 2x2 codec matrix.
- Auto-blocking a caller. **The system recommends verification, never rejection.**
  A false positive on someone's grandmother because of her accent is real harm.
- Storing raw call audio by default. Features and scores only.
- Any dependency needing a paid account. Budget is Rs 0.
- An 800-line file where three 250-line modules would do.

## Hardware / constraints
- RTX 4070 SUPER, **12 GB VRAM** — the binding constraint. i9-14900K, 32 GB DDR5.
- Repo on `D:\kavach`. C: has ~24 GB free and is OneDrive-synced — keep everything off it.
- Home Ubuntu server (12 GB RAM, 1 TB HDD) runs Ollama + n8n for Phase 8.

## VRAM strategy
Freeze XLS-R. Train only the AASIST head. Precompute SSL embeddings to `.npy` so head
training is minutes. `torch.amp`, batch 8, grad-accum to effective 32, 4 s crops @ 16 kHz.
Log peak VRAM every epoch. If it still overflows, drop to `wav2vec2-base` before anything else.

## Locked stack
uv / Python 3.11 / PyTorch 2.x CUDA 12.x / torchaudio + soundfile + librosa + ffmpeg /
frozen `facebook/wav2vec2-xls-r-300m` / AASIST head / SpeechBrain ECAPA-TDNN / Silero VAD /
faster-whisper / Ollama (Qwen2.5 7B) / ONNX Runtime GPU / FastAPI + WebSocket / SQLite ->
Supabase free tier / Next.js 15 + TS + Tailwind + shadcn/ui / Recharts /
Coqui XTTS-v2 + F5-TTS + OpenVoice for local spoof generation.
Substitutions require an ASK AVI first.

## Honest targets
| Metric | Realistic | Not credible |
|---|---|---|
| EER in-domain clean | 2-5% | "99.8% accuracy" |
| EER codec-degraded in-domain | 6-12% | under 3% |
| EER cross-dataset unseen synthesizer | 12-25% | under 8% |
| Time-to-detection @ 90% conf | 2-4 s | under 1 s |
| Per-chunk latency p95 | <300 ms | |

A suspiciously good number means data leakage until proven otherwise. Usual culprit:
speakers overlapping between train and eval splits.
