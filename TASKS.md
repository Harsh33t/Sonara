# Kavach — live task board

> **Read order for a new session:** [CLAUDE.md](CLAUDE.md) (the contract) →
> [HANDOFF.md](HANDOFF.md) (narrative state, decisions, traps) → this file (what to do next).
>
> This file is the *checklist*. HANDOFF.md is the *story*: why things are the way they are,
> what was measured, and the nine traps that cost real time. Neither replaces the other.
>
> **Update this file whenever a task changes state.** Last updated 2026-08-27.

## Legend

`[x]` done and verified · `[~]` in progress · `[ ]` not started · `[!]` blocked on Avi

---

## RIGHT NOW — pick up here

**Task 1b: the held-out-codec evaluation.** Code, caches and tests are done. The final
measurement was **launched but its result is not yet recorded here.**

### If you are a fresh session, do this first

1. `cat models_store/reports/eval_test.md` — if it contains a "Codec generalisation"
   section with `codec_unseen` rows, **the run finished**: transcribe the matrix into
   this file and into HANDOFF.md, then move to Task 2.
2. If it does not, the run did not complete. Re-run it (everything it needs is cached,
   ~45 min, GPU-bound only):

```powershell
uv run python scripts/evaluate.py `
  --checkpoint clean=models_store/clean/best.pt `
  --checkpoint codec_augmented=models_store/codec_augmented/best.pt `
  --conditions clean codec codec_unseen codec_unseen_b
```

The Phase 2 report is backed up at `models_store/reports/eval_test.phase2.md.bak` and
`.phase2.json.bak` — the command above overwrites `eval_test.md`, so keep those.

### What is already done

- [x] **1a. Cache pool guard** — commit `21a36ee`. `SpoofDataset` stamps
      `(pool_size, seed, fingerprint)` into a cache dir and refuses a mismatched pool.
- [x] **1b-code. `codec_unseen` + `codec_unseen_b` eval conditions.** `EvalCondition` now
      carries `pool_seed` and `cache_name`; `score_model` takes **no seed argument at
      all**, so a caller cannot pair one pool's audio with another pool's cache.
      - Two held-out pools, not one — a single pool cannot separate "the model fails to
        generalise" from "this pool happens to be harsher".
      - Verified: neither held-out pool shares a single telephony path with the training
        pool (`test_held_out_conditions_use_a_pool_the_training_run_never_saw`).
      - The report renders a generalisation table with the **clean-trained row as a
        difficulty control** — it never saw any pool, so its EER moves only with absolute
        channel difficulty.
- [x] **1b-caches.** Both held-out caches fully warmed, 71,237 files each:
      `degraded_eval_seed20260827` 2.93 GB (1132 s) and `degraded_eval_seed4242` 2.90 GB
      (1080 s). Measured ~63–66 entries/s at 16 workers, **not** the 119/s in the old
      note. Each stamped with its own `pool.json`.
- [ ] **1b-result.** Transcribe the measured matrix here and into HANDOFF.md.

### Pool composition — needed to read the result honestly

| pool | seed | codec mix | mean SNR | mean loss |
| --- | --- | --- | --- | --- |
| `codec` (training) | 1234 | g711×4, opus×2, gsm×1, amr×1 | 29.3 dB | 2.0% |
| `codec_unseen` | 20260827 | amr×4, opus×2, gsm×1, g711×1 | 20.2 dB | 2.8% |
| `codec_unseen_b` | 4242 | g711×5, amr×2, opus×1 | 28.3 dB | 1.8% |

`codec_unseen_b` is **difficulty-matched** to the training pool, so its gap is the
cleaner measure of pure generalisation to unseen configurations. `codec_unseen` is both
unseen *and* harsher, so its gap mixes the two — read them together, not separately.

A held-out pool differs in channel *configuration* (bitrate, loss, burst, concealment,
SNR, hum), not in codec *family* — there are only six real telephony families and both
pools sample from them. This measures generalisation to unseen channel conditions, not
to an unseen codec. Say that out loud rather than implying more.

**Why this is first:** the headline codec number (4.88% EER) is measured on the *same*
8 telephony paths the model trained on — verified `IDENTICAL POOL: True`, recorded as
Trap 7 in HANDOFF.md. It also beats CLAUDE.md's own "realistic" target of 6–12%, and the
build rules say a suspiciously good number means leakage until proven otherwise.

**A 200-utterance smoke run (noisy, CIs enormous, NOT quotable)** put the codec model at
4.89% matched vs 17.90% on `codec_unseen` and 8.67% on `codec_unseen_b`, with the
clean-trained control *better* on `codec_unseen` (41.82%) than on matched (47.55%). If
the full run keeps that shape, much of the 4.88% is matched-channel optimism. Do not
quote these numbers anywhere — they exist only to say what to expect.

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

## Task 3 — resume support — DONE and verified

- [x] **Checkpoints now carry resume state**: optimizer, scheduler, GradScaler, epoch
      history and `bad_epochs`. `last.pt` is written **every epoch**, not only on
      improvement, so an interrupted run restarts from where it stopped rather than from
      the last epoch that happened to improve.
- [x] **`--resume`** (`auto` → `<out-dir>/last.pt`, or an explicit path).
- [x] **Trap 6 is closed.** A fresh run into a directory that already holds a `best.pt`
      is now **refused**, because `History.best_val_eer` starts at infinity and epoch 0
      would overwrite it unconditionally. Pass `--force` to overwrite deliberately.
- [x] **Refuses an unresumable checkpoint.** The Phase 2 `best.pt` files are weights-only;
      continuing from one would restart AdamW cold at the wrong learning rate while
      calling itself epoch N. Also refuses config drift in any field that defines the
      training data (`RESUME_CRITICAL`), so a clean run cannot be resumed as a codec run.
- [x] Verified in **real runs**, not just unit tests: fresh → refuse → resume → "nothing
      to do". Logs at `resume_smoke.log` and `resume_smoke2.log`.

### Two bugs the smoke runs exposed, both fixed

1. **The cosine schedule ignored a changed `--epochs` on resume.** `load_state_dict`
   restores `T_max` from the checkpoint, so extending a finished run left every extra
   epoch training at `eta_min` while the log showed it progressing normally. Now
   re-anchored to the current config via a closed form (`cosine_lr`); verified epoch 1
   trains at `7.52e-05` instead of `1e-6`.
2. **The `lr` column logged the wrong epoch's rate.** It was read *after*
   `scheduler.step()`, so it reported the *next* epoch's learning rate. This affected the
   Phase 2 curves too — their logged `lr` is shifted one epoch late. Now read before the
   epoch runs.

### Also fixed: `scripts/warm_cache.py` reported two wrong numbers

- `entries/s` multiplied by the pool size even in `--match-eval` mode, which builds one
  variant per utterance — an **8× overstatement**.
- `[ESTIMATED]` divided the *whole* cache directory's bytes by a `--limit` sample, so
  re-measuring against a warm cache claimed 347.9 GB for a 2.93 GB cache. Now measured
  from exactly the entries that run targeted; re-checked at 2.9 GB vs 2.93 GB actual.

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

## Environment snapshot (2026-08-27)

- `uv run python scripts/doctor.py` → **8/8**, 0 warnings (last checked 2026-08-24).
- **140 tests** passing, ruff clean (was 104; +8 held-out conditions, +28 resume).
- Caches, all stamped with their own `pool.json`:

  | cache | pool seed | files | size |
  | --- | --- | --- | --- |
  | `data/cache/degraded` (train) | 1234 | 207,282 | 8.90 GB |
  | `data/cache/degraded_eval` | 1234 | 71,237 | 2.89 GB |
  | `data/cache/degraded_eval_seed20260827` | 20260827 | 71,237 | 2.93 GB |
  | `data/cache/degraded_eval_seed4242` | 4242 | 71,237 | 2.90 GB |

- D: had 928 GB free before the two new caches.
- Checkpoints: `models_store/{clean,codec_augmented}/best.pt`.
  Interrupted-run reference curve at `models_store/_backup/codec_augmented_e4/`.
- Git: `main` at `21a36ee`, in sync with `origin`.
