# Kavach — live task board

> **Read order for a new session:** [CLAUDE.md](CLAUDE.md) (the contract) →
> [HANDOFF.md](HANDOFF.md) (narrative state, decisions, traps) → this file (what to do next).
>
> This file is the *checklist*. HANDOFF.md is the *story*: why things are the way they are,
> what was measured, and the nine traps that cost real time. Neither replaces the other.
>
> **Update this file whenever a task changes state.** Last updated 2026-08-24.

## Legend

`[x]` done and verified · `[~]` in progress · `[ ]` not started · `[!]` blocked on Avi

---

## RIGHT NOW — pick up here

**Task 1b: the held-out-codec evaluation.** Everything it needed is in place; the
experiment itself has not been run yet.

- [x] **1a. Cache pool guard** — commit `21a36ee`. `SpoofDataset` stamps
      `(pool_size, seed, fingerprint)` into a cache dir and refuses a mismatched pool.
      Existing caches stamped with their true identity (pool_size 8, seed 1234,
      fingerprint `5a3a9367d1ad85ca`). 6 tests, 104 passing.
- [ ] **1b. Add a `codec_unseen` eval condition.** Needs a pool built from a *different*
      seed so the telephony paths are genuinely unseen.
      - Add `pool_seed` to `EvalCondition` in `src/kavach/eval/matrix.py`, thread it
        through `score_model` into `DatasetConfig(seed=...)`.
      - **Use a separate cache dir** (`data/cache/degraded_eval_unseen`). The guard will
        now raise if you forget, which is the point of task 1a.
      - Cost: degradation is not cached, ~119 utt/s measured → roughly 10 min of ffmpeg
        for 71,237 utterances, plus ~5 min GPU per pass.
      - **Report the held-out number next to 4.88%.** The gap is the honest telephony
        figure and is what a judge should be shown.

**Why this is first:** the headline codec number (4.88% EER) is measured on the *same*
8 telephony paths the model trained on — verified `IDENTICAL POOL: True`, recorded as
Trap 7 in HANDOFF.md. It also beats CLAUDE.md's own "realistic" target of 6–12%, and the
build rules say a suspiciously good number means leakage until proven otherwise.

---

## Phase 2 — DONE, accepted

- [x] Clean baseline trained — 13 epochs, best dev EER 0.01% @ epoch 5.
- [x] Codec-augmented trained — 17 epochs, early stopped, best dev EER **0.329733%**
      @ epoch 9, peak VRAM 2.2096 GB, 54.8 min.
- [x] Full 2×2 over **all 71,237** eval utterances, with bootstrap CIs and the A07–A19
      per-attack breakdown.

| trained on \ evaluated on | clean | codec |
| --- | --- | --- |
| clean | 4.02% [3.82–4.22] | **32.06%** [31.39–32.77] |
| codec_augmented | 6.38% [6.17–6.61] | **4.88%** [4.68–5.06] |

Central hypothesis **supported**: 85% relative EER reduction on degraded audio, with
non-overlapping CIs. Costs 2.36 points on clean audio — report that, don't hide it.
A10 is the hard attack everywhere (49.1% clean-trained on degraded; 19.1% codec-trained).

- [x] `scripts/evaluate.py` emits a "Method and caveats" section into every report.
- [x] Results committed `4878e29`, pushed to `github.com/xOAviOx/kavach`.

---

## Task 2 — cross-dataset EER (In-the-Wild)

Avi approved the ~8 GB pull. **Not started.**

- [ ] Download In-the-Wild (~8 GB). D: has 928 GB free.
- [ ] Build a manifest in the same schema as `data/processed/asvspoof2019/manifest.csv`.
- [ ] Score both checkpoints on it, clean and codec conditions.
- [ ] Report cross-dataset EER. CLAUDE.md target is 12–25%; **under 8% is not credible**
      and would mean something is wrong.

**Why it matters:** everything measured so far is ASVspoof LA in-domain — same corpus,
same recording conditions. No general claim about real calls is defensible until a corpus
we never trained on is scored.

---

## Task 3 — optional, decide before the next long run

- [ ] **Resume support** (~30 lines): save optimizer + scheduler + GradScaler state, add
      `--resume`. Would have made the overnight shutdown free. Phases 3–4 have longer runs
      coming. **Edit before starting any run, never during** — Trap 1.

---

## Phase 3 — secondary signals

- [ ] **Prosody scorer.** F0 / jitter / shimmer / pause statistics → GRU or GBM.
      No blockers.
- [ ] **Silence forensics.** Operates on VAD-negative frames only; `src/kavach/audio/vad.py`
      already returns them as a first-class output for exactly this.
      No blockers — developed and evaluated on VAD-negative frames from the 121,461-utterance
      ASVspoof corpus, *not* on Avi's clips.
- [!] **ECAPA-TDNN speaker consistency.** Must return `null`, never a fabricated score,
      when no enrollment exists. Usable now with the 3 clips below; see the room-tone note.

### Avi's voice clips — status

- [x] `avi_01.wav` 24.11 s, `avi_02.wav` 21.78 s, `avi_03.wav` 31.45 s — converted to
      PCM_16 / 16 kHz / mono. Originals preserved verbatim at `data/samples/avi/raw/*.m4a`.
      **Good enough for ECAPA enrollment and Phase 10 cloning.**
- [ ] **Room tone still missing.** All three clips start speaking at 0.25 s; the first
      0.25 s is exact digital zero (AAC encoder priming), not room tone. Only `avi_01` has
      a real tail: **2.86 s at −41.4 dBFS**, which is genuine and usable.
      `avi_roomtone.wav` is **unusable** — Opus @ 17 kbps in an Ogg container (WhatsApp
      signature), dead-flat at −20 dBFS across all 30 s, energy piled into 20–300 Hz.
      That is AGC normalising a quiet input, so the level relationship between silence and
      speech — the actual signal — is gone.
      **Fix when convenient, non-blocking:** record and transfer exactly the way
      `avi_01`–`avi_03` were done (131 kbps AAC over the cable, which worked fine), just
      stay quiet for 30 s. Do not route through WhatsApp.

---

## Phase 4 — calibrated fusion + streaming risk engine

- [ ] Logistic regression over sub-scores, Platt / temperature calibration.
- [ ] Missing-sub-score handling (ECAPA returns `null` with no enrollment).
- [ ] EMA temporal aggregation.
- [ ] **Time-to-detection** — seconds of speech to cross 90% confidence. The headline
      metric nobody else reports, and what makes the ~3 s judge demo a measured fact.
- [ ] Run `peer-review` against this design **before** implementing. A subtly wrong
      probability here poisons every downstream number.

## Phase 5 — FastAPI serving

- [ ] `WS /stream`, `POST /analyze`, `POST /enroll`, `GET /call/{id}/report`.
- [ ] ONNX export; latency p50/p95 per chunk, **<300 ms target**; concurrency test.
- [ ] SQLite stores **features and scores only, never raw audio**.

## Phase 6 — dashboard

- [ ] Only after the backend returns real scores. Dark operator-console aesthetic.
- [ ] The mock transfer screen must **recommend verification, never auto-reject**.

## Phases 7–10

- [ ] **7** — active challenge-response (`avi_03` has digit strings for this).
- [!] **8** — Ollama semantic layer. Needs the Ubuntu server's LAN IP.
- [!] **9** — Indic spoof dataset. Needs AI4Bharat / IndicTTS access.
- [ ] **10** — demo harness + eval report. The SIH deliverable. Needs the clips (have them).

---

## Open ASK AVI items

| Item | Blocking? | Note |
| --- | --- | --- |
| Room-tone re-record | no | See Phase 3 above. Everything proceeds without it. |
| Ollama LAN IP | no, until Phase 8 | |
| AI4Bharat / IndicTTS access | no, until Phase 9 | |
| Supabase project | no | Only when SQLite is outgrown |

---

## Environment snapshot (2026-08-24)

- `uv run python scripts/doctor.py` → **8/8**, 0 warnings.
- **104 tests** passing, ruff clean.
- Caches: train `data/cache/degraded` 207,282 files / 8.90 GB;
  eval `data/cache/degraded_eval` 71,235 files / 2.89 GB. Both stamped `pool.json`.
- Checkpoints: `models_store/{clean,codec_augmented}/best.pt`.
  Interrupted-run reference curve at `models_store/_backup/codec_augmented_e4/`.
- Git: `main` at `21a36ee`, in sync with `origin`.
