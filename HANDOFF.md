# Handoff: Kavach — real-time voice-clone detection

> State document. Build rules live in [CLAUDE.md](CLAUDE.md) — read that first, it is
> the contract. This file is *where we are*, not *how to behave*.
> Last updated 2026-08-22 ~03:45 IST, after the codec run was deliberately stopped
> mid-training for an overnight shutdown. Read "Next session focus" first.

## Next session focus

**The codec-augmented training run was killed on purpose at 03:41 IST for a planned
shutdown. It did not crash and it did not early-stop.** There is no resume support (see
Trap 6), so it must be re-run from scratch. The cache is warm, so that is ~40 min, not hours.

Do this, in order:

1. **Re-run codec training** — `uv run python scripts/train.py --config configs/train_codec.yaml --workers 12`
   Expect ~12-20 epochs at ~3.5 min each. Sanity check against the interrupted run's curve
   below; epoch 0 should land near 4.7% dev EER. If it does not, something changed — stop
   and find out what before spending an hour.
2. **Run the full 2×2** over all 71,237 eval utterances (command at the bottom). The eval
   degradation cache is **already fully warm** (71,235 entries), so this is GPU-bound only.
3. Record the measured matrix + the A07-A19 per-attack breakdown. If codec training does
   not beat clean training on degraded audio, report that plainly — it is the falsifiable
   claim and a negative result gets reported, not buried.

Only after that 2×2 exists with real numbers should Phase 3 (prosody / silence forensics /
speaker consistency) begin. Do not start the frontend under any circumstances until the
backend returns real scores.

## Context

- Repo: `D:\kavach` (git initialised, no remote). **Not** the OneDrive folder — C: had
  23.9 GB free, ASVspoof alone is bigger than that, and OneDrive would try to sync a
  5 GB venv and a 9 GB cache. Open with `code D:\kavach`.
- Smart India Hackathon PS 26104. Detect AI-cloned voices on live phone calls; a judge
  speaks, then a clone of their voice speaks, and the risk score must diverge within ~3 s.
- Hardware: RTX 4070 SUPER (12 GB, the binding constraint), i9-14900K, 32 GB RAM.
  Measured training peak so far: **2.21 GB**, flat across 13 epochs, no creep.
- Environment is verified: `uv run python scripts/doctor.py` → 8/8, including all five
  ffmpeg telephony encoders. Test suite: **98 passing**, ruff clean.

## Progress

Phases 0, 1 and most of 2 are done. Commits on the default branch:

| SHA | What |
| --- | --- |
| `b607fe1` | Phase 0 — scaffold, `doctor.py`, telephony codec verification |
| `7f1c583` | Phase 1 — codec degradation pipeline, streaming chunker, VAD |
| `4b1325d` | Phase 2 pt.1 — data, AASIST, metrics, training + eval harness |
| `25c1536` | Shared variant selection, clean-baseline results, leakage investigation |

**Phase 1 — accepted.** Measured on real speech: passband (300–3400 Hz) preserved within
1.6 dB, 3.4–4 kHz rolled off 3–13 dB, and **everything above 4 kHz removed by 95–103 dB**
across all six presets. Spectrogram sheet at `data/demo_degrade/spectrograms.png`.

**Phase 2 — harness done, one training run to redo, then the 2×2.**
- Clean baseline trained: 13 epochs, early stopped, best dev EER 0.01% @ epoch 5.
  Checkpoint `models_store/clean/best.pt`. **Complete, do not retrain.**
- Codec-augmented run: **INTERRUPTED at epoch 6 of a possible 40**, killed 03:41 IST
  2026-08-22 for a planned shutdown. Measured curve before the stop:

  | epoch | dev EER | train loss | epoch time |
  | --- | --- | --- | --- |
  | 0 | 4.7161% | 0.5813 | - |
  | 1 | 1.8228% | 0.1772 | 3.9 min |
  | 2 | 1.1262% | 0.1289 | 4.3 min |
  | 3 | 0.8522% | 0.1048 | 3.9 min |
  | **4** | **0.7872%** | 0.0859 | 5.2 min |
  | 5 | 0.9799% | - | 5.2 min |
  | 6 | 0.8150% | - | 4.4 min |

  Peak VRAM **2.2096 GB flat across all 7 epochs**, zero creep. Epochs 4-6 were slow
  because `warm_cache.py` was concurrently eating 8 cores; expect ~3.5 min on the redo.
  Best (epoch 4) checkpoint preserved and sha256-verified at
  `models_store/_backup/codec_augmented_e4/`, with `tb/` and a reconstructed
  `history_partial.json`. It is kept only as a reference curve — **the redo supersedes it.**
- **Eval degradation cache is fully warm**: 71,235 entries in `data/cache/degraded_eval/`,
  built by `warm_cache.py --split test --match-eval`, which completed at 03:36. The 2×2
  no longer pays any ffmpeg cost.
- **Preliminary and not final** — clean checkpoint, 800-utterance eval subset:
  clean-eval **4.92%** EER, codec-eval **34.97%** EER. A 7× collapse. This is the
  phenomenon the whole project exists to fix, measured on our own pipeline. Must be
  re-run over the full eval set before it is quoted anywhere.

## Decisions

- **Dataset source: the HuggingFace parquet mirror `Bisher/ASVspoof_2019_LA`, not
  Edinburgh DataShare.** DataShare measured 115 KB/s → 58 h ETA. The mirror pulled 7 GB
  in about an hour. Verified before trusting: the parquet carries the **original lossless
  FLAC bytes** (PCM_16, 16 kHz, mono). A lossy mirror would have stamped its own codec
  artifacts across the corpus and silently invalidated the entire premise.
- **Label polarity flipped exactly once, at ingest.** Parquet uses `key` 0 = bonafide;
  Kavach uses **label 1 = bonafide** so that higher score = more bonafide agrees with the
  metrics and with AASIST logit index 1. Guarded by `test_bonafide_label_polarity`.
- **Degraded audio is cached to disk, embeddings are not.** Measured: clean loading
  2131 utt/s, codec augmentation 119 utt/s, XLS-R forward 269 utt/s. ffmpeg was the
  bottleneck (Windows process-spawn bound, scales sublinearly with workers). Because
  degradation is seeded from `(utt_id, variant, seed)`, the cache is bit-identical to
  recomputing — asserted by `test_disk_cache_is_bit_identical_to_recomputing`.
- **Augmentation draws from a fixed pool of 8 telephony paths**, not a fresh random
  config per item. Makes the augmentation distribution reproducible *and* the audio
  cacheable, at the cost of some diversity. Documented in `configs/train_codec.yaml`.
- **min-tDCF is never labelled official.** The official metric needs the organisers'
  per-trial ASV scores, which ship in the DataShare zip and are absent from the mirror.
  `compute_min_tdcf` takes an explicit ASV operating point. Do not present it as official.
- **Batch 8 + accum 4 kept as specified** even though measured VRAM (2.21 GB of 12) allows
  far more. Raising it is the obvious lever if training time becomes a problem — flag it
  to Avi rather than changing it silently.

## Traps discovered the hard way

Read these before touching the training path.

1. **Never edit a module while a training run is live.** Windows DataLoader workers
   re-import on spawn and will catch a file mid-edit. This crashed a codec run between
   two edits to `dataset.py`. Finish and verify edits, then start the run.
2. **Piping a background run through `grep` block-buffers the log** — it looks like the
   job is hung when it is fine. Use `grep --line-buffered`, or read metrics out of
   TensorBoard events instead (that is how the clean run was monitored).
3. **Dev EER saturates near 0 on the clean config and is a weak model-selection signal.**
   Not leakage — investigated and ruled out: speakers disjoint across all three splits
   (20/20/67), zero utterance-id overlap, duration delta 0.03 s in train/dev. The cause is
   that LA dev reuses the *training* attacks A01–A06, so it is near-in-distribution.
   Eval (A07–A19, unseen attacks, unseen speakers) is the number that means anything.
4. **Utterances shorter than the 4 s crop used to be tiled from sample 0 every epoch**,
   presenting an identical waveform and wasting augmentation. Fixed — training mode varies
   the tiling phase, eval mode stays deterministic. Do not "simplify" that back.
5. **Eval must be byte-identical across models** or the matrix is meaningless. Eval loaders
   use `random_crop=False` and seed degradation from the utterance id. `planned_variant()`
   and `__getitem__` share `_select_variant` so they cannot drift.
6. **Training cannot be resumed, and a restart silently destroys the previous `best.pt`.**
   Verified on 2026-08-22: `Trainer.fit()` always does `for epoch in range(cfg.epochs)` from
   0, there is no `--resume` flag, and `save_checkpoint()` persists only
   `[aasist_config, epoch, model, ssl_hidden, ssl_layer, ssl_model, train_config, val_eer]`
   — **no optimizer, scheduler, or GradScaler state**, so the checkpoint could not resume
   even if asked. Worse, `History.best_val_eer` starts at `inf`, so **epoch 0 of any new run
   unconditionally overwrites `best.pt`**. Copy the checkpoint elsewhere before restarting a
   run whose result you still care about. Head training is only ~40 min with a warm cache,
   so this is a papercut, not a disaster — but it is a silent one.

## Open tasks

1. **Finish Phase 2.** Re-run codec training (interrupted, see Next session focus), then
   run the full 2×2 over all 71,237 eval utterances with the per-attack A07–A19 breakdown.
   Record the real numbers. If codec-augmented training does *not* beat clean training on
   degraded eval audio, say so plainly — that is the falsifiable claim and a negative
   result gets reported, not buried.
   *Optional, decide before the redo:* adding real resume support (save optimizer +
   scheduler + scaler state, add `--resume`) is maybe 30 lines and would have made this
   shutdown free. Worth doing if long runs are expected in Phases 3–4; skip if not. Edit it
   **before** starting the run, never during — see Trap 1.
2. **Phase 3 — secondary signals.** Prosody (F0/jitter/shimmer/pause stats → GRU or GBM);
   silence forensics on VAD-negative frames only (`vad.py` already returns them as a
   first-class output for exactly this); ECAPA-TDNN speaker consistency, which must return
   `null` and not a fake score when no enrollment exists.
3. **Phase 4 — calibrated fusion + streaming risk engine.** Logistic regression over
   sub-scores with Platt/temperature calibration, missing-sub-score handling, EMA temporal
   aggregation, and **time-to-detection** (seconds of speech to cross 90% confidence) —
   that is the headline metric nobody else reports.
4. **Phase 5 — FastAPI serving.** `WS /stream`, `POST /analyze`, `POST /enroll`,
   `GET /call/{id}/report`. ONNX export, latency p50/p95 per chunk (<300 ms target),
   concurrency test. SQLite stores **features and scores only, never raw audio**.
5. **Phase 6 — dashboard.** Only after the backend returns real scores. Dark operator-console
   aesthetic, not a SaaS landing page. The mock transfer screen must **recommend
   verification, never auto-reject** — a false positive on someone's grandmother because of
   her accent is real harm and the UX has to reflect that.
6. Phases 7–10: active challenge-response, Ollama semantic layer, Indic spoof dataset,
   demo harness + eval report. See [CLAUDE.md](CLAUDE.md) and the original build prompt.

## Blockers

Open ASK AVI items, none currently blocking Phase 2 or 3 scaffolding:

- **Avi's voice recordings** — 3 clips, ~20–30 s each, into `data/samples/avi/`. Needed for
  ECAPA enrollment (Phase 3) and as the clone source (Phase 10). Each clip must include
  ~3 s of silence at start and end without stopping the recording — that room tone is the
  literal input to the silence-forensics scorer. `data/samples/voices_reference.wav` is a
  public VOiCES clip used as a stand-in; it is not part of any split.
- **In-the-Wild dataset** — yes/no on pulling it (~8 GB) for honest cross-dataset EER. The
  §9 target of 12–25% on unseen synthesizers is not credible without a corpus we did not
  train on.
- Later: Ollama LAN IP for Phase 8, AI4Bharat/IndicTTS access for Phase 9, Supabase project
  when moving off SQLite.

## Commands

```powershell
cd D:\kavach
.\make.ps1 doctor        # environment report, must be 8/8
.\make.ps1 test          # 98 tests
uv run python scripts/demo_degrade.py --all          # Phase 1 demo, wavs + spectrograms

# STEP 1 — redo the interrupted codec run (~40 min; train cache warm, 8.72 GB)
uv run python scripts/train.py --config configs/train_codec.yaml --workers 12

# STEP 2 — the Phase 2 acceptance deliverable, all 71,237 eval utterances.
# Eval degradation cache is already warm, so this is GPU-bound only.
uv run python scripts/evaluate.py `
  --checkpoint clean=models_store/clean/best.pt `
  --checkpoint codec_augmented=models_store/codec_augmented/best.pt `
  --conditions clean codec
```

Monitoring a live run — **do not pipe it through plain `grep`** (Trap 2). Read epoch
metrics straight out of the TensorBoard events instead:
`uv run python -c "from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E; a=E('models_store/codec_augmented/tb'); a.Reload(); print([(s.step, round(s.value,5)) for s in a.Scalars('val/eer')])"`

## Suggested skills

- `commit`, for committing the Phase 2 results once the 2×2 matrix is measured.
- `peer-review`, worth running against the Phase 4 fusion/calibration design before
  implementing it — that is where a subtly wrong probability would poison every downstream
  number.

## Artifacts

| Artifact | Path |
| -------- | ---- |
| Build rules / contract | `CLAUDE.md` |
| Codec chain (the differentiator) | `src/kavach/audio/degrade.py`, `impairments.py`, `codecs.py` |
| Streaming + VAD | `src/kavach/audio/chunker.py`, `vad.py` |
| AASIST head (299k backbone params) | `src/kavach/models/aasist.py`, `graph_layers.py` |
| Metrics + 2×2 matrix | `src/kavach/eval/metrics.py`, `matrix.py` |
| Training loop | `src/kavach/training/loop.py` |
| Training configs | `configs/train_clean.yaml`, `configs/train_codec.yaml` |
| Prepared dataset (121,461 utts) | `data/processed/asvspoof2019/manifest.csv` |
| Degradation caches | `data/cache/degraded/` (8.72 GB), `data/cache/degraded_eval/` |
| Checkpoints | `models_store/clean/best.pt` (final), `models_store/codec_augmented/best.pt` (stale, from the interrupted run) |
| Interrupted-run reference curve | `models_store/_backup/codec_augmented_e4/` — `best.pt`, `tb/`, `history_partial.json` |
| Eval reports | `models_store/reports/eval_test.md` and `.json` |
