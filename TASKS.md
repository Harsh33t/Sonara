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

**Every phase 0-11 has working code.** 524 tests pass, ruff clean, tree clean.

### Phase 11: Enterprise Cloud LPU Defense & Statutory Cybercrime Reporting — [x] ALL DONE
- [x] **11.1 Groq LPU Hardware Acceleration Engine**: `src/kavach/utils/groq_client.py` powering sub-second ASR via `whisper-large-v3-turbo` (~150ms) and 70B semantic scam reasoning via `llama-3.3-70b-versatile` (280 tokens/sec).
- [x] **11.2 Bulletproof Crash-Proof Circuit Breaker**: Groq operates strictly as an accelerator with automatic HTTP 429 rate limit backoff (30s cooldown) and zero-downtime fallback to on-device `faster-whisper` and local Indian playbooks.
- [x] **11.3 Out-of-Band (OOB) Identity Challenge**: Dual-mode carrier delivery via Twilio Verify / SMS and ₹0 Simulated Demo Gateway, 6-digit cryptographic OTP, single-use burn, and human-in-the-loop operator gatekeeping.
- [x] **11.4 1930 / NCRP Cybercrime Complaint Dossier**: Section 65B Indian Evidence Act / Section 63 BSA compliance, canonical SHA-256 digital integrity seal, isolated A4 print engine, and JSON export.
- [x] **11.5 Automated AI Police FIR Legal Brief**: Formal cybercrime complaint narrative mapping incidents to Bharatiya Nyaya Sanhita (BNS 2023) Sections 318(4), 319 and IT Act Sections 66C, 66D.
- [x] **11.6 Apple Glass Settings Cockpit**: Live LPU latency benchmark button (`⚡ ~180ms`), API key management, and model telemetry status badges.
- [x] **11.7 Complete Test Suite**: 524 passing tests, 0 failures.

---

### 1. The call demo false-positives on genuine speech — decide this first

Measured, not guessed. Same voice, same words, only the channel differs:

| channel | risk | verdict |
| --- | --- | --- |
| no codec | 0.343 | NO ACTION |
| Opus narrowband 8 kHz, 12k / 16k | 0.404 / 0.453 | NO ACTION |
| **Opus wideband 48 kHz, 16k** | **0.835** | **ELEVATED — false positive** |
| Opus wideband 48 kHz, 24k / 32k | 0.573 / 0.492 | NO ACTION |

The pool has `opus_nb` at `sample_rate=8000`. WebRTC sends Opus at 48 kHz wideband, and
drops toward 16-24 kbps under load — the failure zone. Same codec, unseen regime.

- [x] **(a) done — SDP bitrate pinned.** `pinOpus` in `docs/call.html` sets
      `maxaveragebitrate=48000`, `usedtx=0`, `stereo=0` on both offer and answer, matching
      only the Opus fmtp line. Measured on one genuine clip through a real Opus round trip:
      0.163 at 32 kbps versus 0.538 at 16 kbps, while clones sit at 0.923/0.925. A
      mitigation, and named as one — the sending encoder decides, and an adversary owns theirs.
- [x] **(b) code ready, retrain NOT run.** The diagnosis needed one correction: `opus_wb`
      and `amr_wb` already existed in `codecs.py`. The gap was `sample_config`, which drew
      only from the narrowband `PRESETS`; the wideband presets live in `SMARTPHONE_PRESETS`
      and were reachable only by name. A 200-draw pool yields **zero** wideband paths, and
      a test now says so. `preset_family` threads through `sample_config` →
      `build_augmentation_pool` → `DatasetConfig` → `TrainConfig`; the default is
      byte-identical (pool fingerprints unchanged for all three seeds), so no cache or
      checkpoint is invalidated.
- [x] **DONE — and it worked.** `codec_wideband` cuts In-the-Wild EER from **25.44% to
      15.44%** [15.01-15.82], min-tDCF 0.7166 -> 0.4177, on 31,779 clips from a corpus
      it never trained on. The control arm `codec_narrowband_control` reaches only
      24.32%, so the gain belongs to the wideband presets and not to fd37e40's
      augmentation recipe. Zero speaker and zero path overlap between the corpora.
      It also fixes the live false positive: 0.749 -> 0.574 against a 0.70 threshold.
- [x] **Serving defaults now point at `codec_wideband` + `chunk_clean_wideband`.**
      Note `trainingfurther` sets them to `modern_phone` + `chunk_fused_telephony` and
      git merges that with no conflict — see the merge note below. Needs a human call.
- [x] **`codec_all` DONE — negative, and it confirms the mechanism.** 27.27% on
      In-the-Wild, worst of the four, against codec_wideband's 15.44%. The predicted
      dilution effect happened exactly as written down beforehand: wideband Opus has to
      be a *large share* of the pool, and codec variety alone makes things worse. Do not
      serve it. ~~running~~ — adds MP3/AAC/Ogg on top. Prediction recorded in the
      config before the run: its 16-slot pool draws `opus_wb` once against five in
      codec_wideband's eight, so if the gain was wideband Opus specifically rather than
      codec variety, most of it should come back.
- [ ] **Rebuild the eval caches before `scripts/evaluate.py`** — all three are stale
      against current fingerprints and the harness hard-errors rather than rebuilding.
      Use a fresh `--cache-root`.
- [x] ~~Run the retrain — needs Avi's go-ahead.~~ Given 2026-09-04. ~1 h of GPU:
      `uv run python -u scripts/train.py --config configs/train_wideband.yaml`
      (`-u`, or block buffering makes a healthy run look hung — trap 3). It differs from
      `train_codec.yaml` in `preset_family` alone, so `codec_wideband` versus
      `codec_augmented` is controlled. Run it **alone**: a second GPU or many-worker job
      beside it is what killed the earlier run.
      Expect a slow first epoch: the cache is keyed by pool fingerprint and must rebuild.
- [ ] Put it in the eval report. It is a good finding, not an embarrassment.

### 0. Runbook for the wideband experiment (in flight, 2026-09-04 night)

Order matters, and two steps have traps that will quietly corrupt the baseline.

1. **`codec_wideband` training** — running. `configs/train_wideband.yaml`,
   `--cache-dir data/cache/degraded_wideband`. Best so far epoch 4, val EER 0.49%.
2. **Control arm** — `configs/train_narrowband_control.yaml`,
   `--cache-dir data/cache/degraded_narrowband_v2`. Required: `codec_augmented` predates
   fd37e40's augmentation change and cannot be the control.
3. **Calibrator for each new checkpoint.** A raw logit is not a probability; a new head
   needs its own mapping. Match how `chunk_clean` was fitted so the comparison is fair —
   `--split validation --condition clean`, window 4.0, hop 1.0, 4000 utterances:

   ```
   uv run python scripts/fit_chunk_calibrator.py        --checkpoint models_store/codec_wideband/best.pt        --condition clean --split validation        --out models_store/calibrators/chunk_clean_wideband.joblib
   ```

   **`--out` is not optional.** Without it the script writes `chunk_{condition}.joblib`,
   which for `clean` overwrites `chunk_clean.joblib` — the calibrator serving uses and
   every baseline number in HANDOFF was measured against. Losing it silently re-bases the
   whole comparison.
4. **Live matrix** — the decisive test for the false positive, and it needs no eval cache.
   Serve with `KAVACH_CHECKPOINT` / `KAVACH_CALIBRATOR` pointing at the new pair and
   compare against: genuine worst 0.309 / 0.404 / **0.749** and clone median 0.859 / 0.934
   / 0.955 across no codec, Opus 32k, Opus 16k. The 0.749 crossing 0.70 is the target.
5. **Full matrix** — `scripts/evaluate.py` across all three checkpoints. Needs a fresh
   `--cache-root`; every existing eval cache is stale and the harness hard-errors.

Never run steps 2-5 beside step 1. A multi-worker cache job next to a training job is what
killed an earlier run — host RAM exhaustion that surfaced as a CUDA OOM.

### 1a. Building the frontend is now a required step

- [x] `tsc -b` failed on `LiveProtectionPage`, so `vite build` never ran and `/call` silently
      served `docs/app.html` via the `_spa_response` fallback. Fixed.
- [ ] **`frontend/dist` is gitignored.** Run `npm install && npm run build` in `frontend/`
      before any demo, or you are looking at the old UI with no indication of it.

### 1b. Prosody fusion was tested and rejected — do not re-enable it

- [x] Fitted `artifact + prosody` on held-out **speakers** (rows of one speaker share a
      voice, so a row split would leak). Held-out EER did not move: 0.15% → 0.15% on
      clean+handset, 0.15% → 0.00% once wideband was added, on a set already saturated.
      The prosody coefficient **flipped sign between the two fits** (+0.274 → −0.296)
      against artifact's ~+5.5, and ECE got slightly worse in one run. That is noise being
      fitted, not a signal. `scripts/fit_fused_calibrator.py` also had to be fixed first:
      it was reporting EER on the same clips it fitted on, and slicing 2 s against a 4 s
      serving window.
- [x] `app.py` defaults now point at artifacts that exist in this repo —
      `codec_augmented/best.pt` and `chunk_clean`. The previous defaults named
      `modern_phone/best.pt` and `chunk_fused_telephony`, so a fresh clone started in an
      error state.

### 1c. The call demo misses short clones — say this plainly in the demo

Every local clip through the serving engine: **18/23**. No false positives (genuine 5/5,
peaks 0.013–0.305). IndicF5 clones 10/10 at 1.000. The 25.6 s XTTS call 1/1 at 0.862.
But **short XTTS clips are 2/6**, missing at 0.480, 0.546, 0.467 and 0.078.

- [ ] Present the call demo as *needs several seconds of speech* — consistent with the
      measured 6.42 s time-to-detection. A one-sentence caller is genuinely missed.
- [ ] **Do not lower the threshold to fix this.** The worst genuine reading sits above
      three of the four missed clones. No threshold separates them on this evidence, and
      tuning one on 23 clips is exactly the overfitting CLAUDE.md warns about.
- [x] **2026-09-04: two merged serving changes were each moving the score** and were
      fixed — `warmup_emit` fed the model zero-padded silence and cost the clones up to
      0.534, the VAD energy fallback overrode Silero on 100% of word gaps and lifted
      genuine from 0.166 to 0.374. Clone medians restored to 0.859 / 0.934 / 0.955.
- [!] **The false positive is worse than recorded, and the retrain is the answer.**
      Genuine avi_03 through 16 kbps Opus now reads **0.749 against a 0.70 threshold**.
      It was previously masked by the VAD sample-rate bug, which undercounted the speech
      clock. This raises the priority of the wideband retrain above.

### 2. The deliverable describes a one-signal system, and there are three

- [x] **`models_store/reports/EVALUATION.md` regenerated — 12 sections, 179 lines.**
      Section 9 covers the three signals and states that two of them have no EER because
      no labelled corpus exists to fit one on. Section 10 is the Opus false positive, with
      the full narrowband-versus-wideband table. Both are named in section 1, the
      limitations, which still leads the document. Regenerate any time with
      `uv run python scripts/build_eval_report.py` — it reads the JSON the runs wrote, so
      it cannot drift from them.
- [ ] **Same gap in `docs/console.html`**, the judge-facing evidence page, published as an
      artifact. It still tells the codec-collapse story alone. The new story is three
      independent questions, one of which telephony cannot touch.
- [ ] **Full demo dry-run**, start to finish, and fix what breaks. Every failure this
      session came from something that "should" work.

### 3. Then

- [ ] Turn the Indic result into a measurement — needs genuine Hindi from the same
      recording chain as the clones. A data question more than a code one.
- [ ] Codec-adapt the ECAPA speaker embedding. Still the strongest untouched research
      idea for the cross-dataset number.

### The headline: the architecture works, the channel is what breaks it

Fused, all four signals, weights fitted on ASVspoof validation and reported on splits that
took no part in fitting:

| condition | corpus | artifact alone | **fused** | target met? |
| --- | --- | --- | --- | --- |
| clean | ASVspoof test | 6.38% | **3.37%** | — |
| clean | **In-the-Wild** | 25.44% | **23.03%** | **yes, inside 12–25%** |
| codec_unseen | ASVspoof test | 12.12% | **7.90%** | — |
| codec_unseen | **In-the-Wild** | 34.12% | **33.95%** | no |

**On clean audio the fused system meets the cross-dataset target for the first time.**
Fusion buys 2.41 points cross-dataset there against 0.17 through a phone — fourteen times
more. The secondary signals are not useless; telephony is what makes them useless.

**Telephony costs the full system ~11 EER points cross-dataset** (23.03% → 33.95%). That
is now the single measured number that says where the remaining work is.

This also means Kavach as it stands is a **wideband** detector. On an app, a VoIP leg with
a wideband codec, or recorded audio, it meets its target. On an 8 kHz phone call it does
not, and no amount of fusion fixes that, because the channel has erased what the secondary
signals measure.

### The Phase 3 conclusion, stated plainly

Every secondary signal is weak on telephony-degraded, cross-corpus audio:

| signal | In-the-Wild clean | In-the-Wild codec_unseen |
| --- | --- | --- |
| artifact model (Phase 2) | 25.44% | **34.12%** |
| prosody | 44.66% | 44.33% |
| speaker consistency | **35.55%** | 46.17% |
| fused (artifact + prosody) | — | **33.68%** |

Every secondary signal is weak on the corpus that resembles a real call. The reason is
the same each time, and it is not telephony: **ASVspoof's 2019-era attacks are easy in
ways modern clones are not.** Speaker consistency reaches 22.24% on ASVspoof under
held-out telephony and 46.17% on In-the-Wild under the identical condition, because
ASVspoof's spoofs often fail to reproduce the speaker while real-world clones succeed.
Prosody shows the same shape. Silence forensics shows it too, at 44.94% once its corpus
artefacts are removed.

### Attack age measured directly, and it is about half the gap

1,500 XTTS-v2 clones of **25 ASVspoof speakers**, generated locally. Same corpus, same
speakers, same recording chain — only the attack is modern, so the comparison isolates
attack age from everything else that separates ASVspoof from In-the-Wild.

| what the detector faces | clean | telephony (codec_unseen) |
| --- | --- | --- |
| ASVspoof 2019 attacks (A07–A19) | 6.38% | 12.12% |
| **XTTS-v2 clones, same speakers** | **17.07%** | **23.33%** |
| In-the-Wild (modern clones, different corpus) | 25.44% | 34.12% |

**Modern clones roughly double the EER**, and the decomposition is clean:

| source of difficulty | telephony EER cost |
| --- | --- |
| baseline, 2019 attacks in-domain | 12.12% |
| + attack age (2019 → 2024, all else fixed) | **+11.2 pts** → 23.33% |
| + corpus, speakers, recording conditions | +10.8 pts → 34.12% |

Attack age accounts for **about half** of the 22-point gap between the in-domain number
and the real-world one. That was the hypothesis; it is now measured rather than argued.

**The resampling confound was tested, not assumed away.** XTTS writes 24 kHz resampled to
16 kHz while genuine audio is native 16 kHz, so a detector could separate on provenance.
Scoring genuine audio through the *identical* round trip gives 15.85% / 22.79% against
17.07% / 23.33% — essentially unchanged. Had provenance been driving it, the control would
have collapsed toward chance. It measures synthesis.

The detector is **degraded, not defeated**: 23.33% is far from the 50% of a coin flip.

### A prediction recorded before the training run

Modern spoofs will be **~10% of the spoof class** (2,500 XTTS against 22,800 A01–A06),
because that is what one generation run affords. That may be too thin a slice to move a
model trained overwhelmingly on 2019 attacks. Written down before measuring so the result
can contradict it: if the gain against XTTS is small, the fraction is the first thing to
suspect and more modern data the obvious lever — not the approach.

Deliberately *not* mitigated by oversampling the modern rows or reweighting them. Either
would change the recipe and confound the comparison against `codec_augmented`, which is
the whole point of holding every other hyperparameter fixed.

### Every clone set shares the same 16 sentences, training included

Also found before the result. `generate_spoofs.py` defines 16 sentences and cycles them;
`generate_spoofs_f5.py` imports the same list. Measured on the metadata: train, dev and
test clone sets each use exactly those 16, and the overlap between train and test is
**16 of 16**. Speakers are disjoint (verified: 20/20/25, all pairwise intersections empty)
— the text is not.

Two consequences, and the second is the one that could produce a wrong headline.

**Within the modern-spoof eval set, text correlates perfectly with class.** Spoof rows say
one of 16 fixed sentences; the genuine ASVspoof rows say arbitrary other things. XLS-R
features are phonetically rich, so "recognise the 16 sentences" is an available shortcut
to a low EER that has nothing to do with synthesis.

**`codec_modern` trained on XTTS renderings of the very sentences it is evaluated on.**
`codec_augmented` did not, so the comparison is not symmetric in the way "same recipe,
different data" implies. Its 23.33% on XTTS stands unaffected — it never saw the
sentences — but any gain `codec_modern` shows there is inflated by an unknown amount.

The design already carries the controls; they just have to be read in order:

| eval set | generator | text | speakers | corpus |
| --- | --- | --- | --- | --- |
| XTTS clones | **seen** | **seen** | unseen | seen |
| F5 clones | unseen | **seen** | unseen | seen |
| 2019 attacks (A07–A19) | unseen | unseen | unseen | seen |
| In-the-Wild | unseen | unseen | unseen | unseen |

**How to read the result.** A gain concentrated on XTTS that shrinks on F5 and vanishes on
In-the-Wild is memorisation of generator-and-text, not progress against modern cloning.
A gain that holds across F5 and In-the-Wild is real. Quote In-the-Wild as the honest
figure; it is the only row sharing nothing with training.

Fixing it properly means a larger, disjoint sentence pool split by split — a regeneration,
not a patch, and a decision for Avi rather than something to do silently mid-experiment.

### The F5 clean number is confounded by clipping; the codec number is not

Found before the F5 result existed, so it cannot be a post-hoc excuse. F5-TTS returns
samples above full scale — the smoke inference peaked at **1.361** — and `sf.write` clamps
them to PCM_16, so the written clips carry genuine hard clipping: **0.036% of samples
pinned at full scale in flat-topped runs of 3–11**, against genuine ASVspoof's 0.002% in
runs of 1–2. Genuine audio is *peak-normalised*, which looks identical on a peak meter and
is not a distortion; F5's is.

That matters because clipping is a change of **shape**, and the SSL front-end normalises
only **scale** (per-utterance zero mean, unit variance). Measured on 250 files per class:

| feature | F5 vs genuine | XTTS vs genuine |
| --- | --- | --- |
| fraction of samples at full scale | **AUC 0.891** | 0.034 |
| longest full-scale run | **AUC 0.879** | 0.030 |

0.891 is trap-14 territory — as strong as the `speech_ratio` corpus artefact, and about how
the file was written rather than how the audio was produced. XTTS's 0.034 is the same
feature inverted and is pure loudness (peak 0.845 vs 1.000), which the front-end removes,
so **the existing XTTS numbers are unaffected**.

**Measured resolution: the telephony chain destroys it.** Passing both classes through the
`codec_unseen` pool takes the AUC from 0.894 to **0.500 — exactly chance** — and the
full-scale fraction to 0.0000% on both sides.

- Quote the **`codec_unseen`** F5 number. It is uncontaminated, and it is the condition the
  SIH demo actually is.
- Do **not** headline the **clean** F5 number.
- Regeneration was considered and is unnecessary. The generator should still be made to
  scale below full scale before writing, but not mid-run: the second half of the set would
  then differ from the first.

### THE RESULT — modern-attack training helps in-domain and hurts cross-corpus

Run 2026-08-29, `codec_modern` (epoch 17) against `codec_augmented` (epoch 9), same recipe,
same seed, same pool, different training data. Reports in
`models_store/reports/compare_{asvspoof,modern_spoofs,modern_spoofs_f5,in_the_wild}/`.

**Determinism first.** `codec_augmented` reproduced its recorded numbers to the digit on
ASVspoof (6.38% / 12.12%), In-the-Wild (25.44% / 34.12%) and XTTS clean (17.07%). One cell
moved: XTTS `codec_unseen` gave 23.40% against 23.33% on record — a single trial out of
1,500 flipping, consistent with AMP/cuDNN algorithm selection under a different batch
composition. It is inside the CI and changes nothing, but it is not the digit-exact
reproduction Phase 2 achieved and is recorded rather than glossed.

Telephony column (`codec_unseen`), which is the one that matters:

| eval set | shares with training | codec_augmented | codec_modern | change |
| --- | --- | --- | --- | --- |
| XTTS clones | generator + text + corpus | 23.40% | **5.27%** | −77% |
| F5 clones | text + corpus | 20.00% | **12.60%** | −37% |
| 2019 attacks A07–A19 | corpus only | 12.12% | **9.15%** | −24% |
| **In-the-Wild** | **nothing** | **34.12%** | **37.24%** | **+9% WORSE** |

Full cells with 95% bootstrap CIs:

| set | condition | codec_augmented | codec_modern |
| --- | --- | --- | --- |
| ASVspoof (71,237) | clean | 6.38% [6.17–6.61] | 2.80% [2.60–2.96] |
| ASVspoof | codec_unseen | 12.12% [11.72–12.52] | 9.15% [8.82–9.57] |
| XTTS (3,000) | clean | 17.07% [15.73–18.47] | 0.47% [0.20–0.67] |
| XTTS | codec_unseen | 23.40% [21.83–24.90] | 5.27% [4.60–6.27] |
| F5 (3,000) | clean *(confounded)* | 4.33% [3.63–5.20] | 0.80% [0.53–1.20] |
| F5 | codec_unseen | 20.00% [18.57–21.47] | 12.60% [11.40–13.73] |
| In-the-Wild (31,779) | clean | 25.44% [24.91–25.84] | 29.09% [28.60–29.58] |
| In-the-Wild | codec_unseen | 34.12% [33.57–34.63] | 37.24% [36.63–37.68] |

**The gain is monotonic in how much each set shares with training, and the sign flips at
the corpus boundary.** That is the whole finding. An earlier reading of this session called
it overfitting to XTTS and the 16 sentences; the 2019-attack row refutes that, because
A07–A19 share neither generator nor text and still improved by 24%. What the three improved
sets have in common is the **ASVspoof recording chain**. Adding 2,500 modern clones made the
model a better discriminator inside that chain — unseen attacks and an unseen generator
included — by leaning harder on cues that do not survive a change of corpus.

**Against the prediction.** The prediction was that ~10% modern spoofs would be too thin to
move the model, and that a small gain should indict the fraction rather than the approach.
Neither branch fits. The gain was large everywhere in-domain and negative out-of-corpus, so
the lever the prediction pointed at — more modern data from the same source — is the wrong
one. More clones of the same 25 speakers, one generator and 16 sentences would deepen the
corpus specialisation that just cost 3.12 points.

**Decision: `codec_augmented` stays the production checkpoint.** The SIH demo is a cloned
voice over a phone path, on audio from neither corpus — that is the 34.12% cell, and
`codec_modern` loses it at 37.24% with non-overlapping CIs. `codec_modern` is kept and
reported, not deleted: 12.12% → 9.15% in-domain and 20.00% → 12.60% against a generator it
never trained on are real measured gains, and they say something true about what modern
training data buys and where it stops.

**What the evidence actually argues for**, if this is picked up again: diversity across
*corpora and recording chains*, not volume from one. That means clones built on top of
varied source audio, not 6,300 more clips of the same 45 ASVspoof speakers.

### So the next work, in order

1. ~~Train on the modern spoofs.~~ **DONE, and the answer is above.** Helps in-domain
   (12.12% → 9.15%), hurts cross-corpus (34.12% → 37.24%). `codec_augmented` stays.
2. ~~Generate a second modern system so "modern" is not synonymous with XTTS-v2.~~
   **DONE** — 1,500 F5-TTS clones, architecturally unrelated (flow-matching, not
   autoregressive). It earned its keep immediately: it is the only reason we know the
   XTTS gain was 77% and the held-out-generator gain only 37%.
3. **Time-to-detection, measured.** Harness built and tested, never run. Use
   `codec_augmented` on In-the-Wild's 3,481 files of 8 s or more. Headline metric.
4. **Phase 10 — demo harness and eval report.** The SIH deliverable, still unbuilt, and
   the head of the critical path. Everything above is measurement; this is the thing
   being delivered.
5. **Codec-adapt the speaker embedding.** Still the strongest remaining idea for the
   cross-dataset number, and untouched. Speaker consistency is the one secondary signal
   that transfers across corpora (35.55% on In-the-Wild) and it dies on telephony
   (46.17%) — the same shape of gap Phase 2 closed for the artifact model by training
   through the degradation chain.

### Task 1b result — the honest telephony number is 12.12%, not 4.88%

Measured over all 71,237 eval utterances, 2 models x 4 conditions, ~5.2 min per pass.
`models_store/` is gitignored, so the numbers live here; the report itself is at
`models_store/reports/eval_test.md`.

| trained on \ evaluated on | clean | codec (matched) | codec_unseen | codec_unseen_b |
| --- | --- | --- | --- | --- |
| clean | 4.02% [3.82–4.22] | 32.06% [31.39–32.77] | 36.55% [35.98–37.16] | 23.03% [22.47–23.66] |
| codec_augmented | 6.38% [6.17–6.61] | **4.88%** [4.68–5.06] | **12.12%** [11.72–12.52] | **6.03%** [5.76–6.31] |

All six cells that overlap with the Phase 2 matrix reproduced **to the digit**, which is
the check that eval determinism survived the refactor of `score_model`.

**Quote 12.12%** — worst held-out pool — as the telephony EER, or the 6.03–12.12% range
across held-out channel mixes. Do not quote 4.88%: that is matched-channel. Note 12.12%
lands at the top of CLAUDE.md's realistic 6–12% band, where 4.88% sat implausibly below
it. The build rule that a suspiciously good number means leakage until proven otherwise
was correct here.

**The gap is real generalisation failure, not a harder pool.** Normalising each held-out
EER by the clean-trained model on the *same* pool — that model never saw any augmentation
pool, so it measures only absolute channel difficulty:

| pool | codec EER | control | ratio | vs matched | EER if generalisation were perfect |
| --- | --- | --- | --- | --- | --- |
| codec (matched, seed 1234) | 4.88% | 32.06% | 0.152 | 1.00x | 4.88% |
| codec_unseen (seed 20260827) | 12.12% | 36.55% | 0.332 | **2.18x** | 5.56% |
| codec_unseen_b (seed 4242) | 6.03% | 23.03% | 0.262 | **1.72x** | 3.51% |

The cleanest single piece of evidence is `codec_unseen_b`: it is *easier* than the
training pool for a model that never saw any pool (23.03% vs 32.06%), yet the codec model
scores **worse** on it (6.03% vs 4.88%). Difficulty cannot explain that.

**The central hypothesis survives intact.** Codec augmentation still cuts EER by 67% on
`codec_unseen` and 74% on `codec_unseen_b`, with non-overlapping CIs. It is a large,
real effect that simply costs more on channels it has not seen. A10 remains the hardest
attack everywhere (28.5% for the codec model on `codec_unseen`).

Reproduce with (everything cached, ~45 min, GPU-bound only):

```powershell
uv run python scripts/evaluate.py `
  --checkpoint clean=models_store/clean/best.pt `
  --checkpoint codec_augmented=models_store/codec_augmented/best.pt `
  --conditions clean codec codec_unseen codec_unseen_b
```

The Phase 2 report is preserved at `models_store/reports/eval_test.phase2.md.bak` and
`.phase2.json.bak` — that command overwrites `eval_test.md`.

### What was done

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
- [x] **1b-result.** Measured and recorded above.

### Pool composition — needed to read the result honestly

| pool | seed | codec mix | mean SNR | mean loss | measured difficulty |
| --- | --- | --- | --- | --- | --- |
| `codec` (training) | 1234 | g711×4, opus×2, gsm×1, amr×1 | 29.3 dB | 2.0% | 32.06% |
| `codec_unseen` | 20260827 | amr×4, opus×2, gsm×1, g711×1 | 20.2 dB | 2.8% | 36.55% |
| `codec_unseen_b` | 4242 | g711×5, amr×2, opus×1 | 28.3 dB | 1.8% | 23.03% |

"Measured difficulty" is the clean-trained model's EER on that pool — the only difficulty
figure worth trusting, because that model never saw any augmentation pool.

**Mean SNR is a bad difficulty proxy — do not repeat this mistake.** From the pool
statistics alone, `codec_unseen_b` (28.3 dB) looked difficulty-matched to the training
pool (29.3 dB), and that is what this file claimed before the run. The control says it is
substantially *easier*: 23.03% vs 32.06%. The two held-out pools **bracket** the training
pool rather than sitting beside it, which is a better experiment than the one intended,
but it happened by luck. If a third pool is ever added, pick it by measuring the
clean-trained EER, not by eyeballing SNR.

A held-out pool differs in channel *configuration* (bitrate, loss, burst, concealment,
SNR, hum), not in codec *family* — there are only six real telephony families and both
pools sample from them. This measures generalisation to unseen channel conditions, not
to an unseen codec. Say that out loud rather than implying more.

**Why this was first:** the headline codec number (4.88% EER) was measured on the *same*
8 telephony paths the model trained on — verified `IDENTICAL POOL: True`, recorded as
Trap 7 in HANDOFF.md. It also beat CLAUDE.md's own "realistic" target of 6–12%, and the
build rules say a suspiciously good number means leakage until proven otherwise. It did:
the honest figure is 12.12%.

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

## Task 2 — cross-dataset EER (In-the-Wild) — DONE, and it is bad news

- [x] Downloaded In-the-Wild (7.6 GB, `mueller91/In-The-Wild`, CC-BY-SA-4.0).
- [x] Manifest at `data/processed/in_the_wild/manifest.csv`, own schema-compatible file.
- [x] Scored both checkpoints, all four conditions, over all 31,779 utterances.

| trained on \ evaluated on | clean | codec (matched) | codec_unseen | codec_unseen_b |
| --- | --- | --- | --- | --- |
| clean | 17.69% [17.25–18.08] | 34.53% [33.95–35.03] | 40.70% [40.14–41.24] | 28.94% [28.45–29.43] |
| codec_augmented | 25.44% [24.91–25.84] | **27.47%** [27.01–27.91] | **34.12%** [33.57–34.63] | **26.58%** [26.10–27.08] |

### The three findings, stated plainly

**1. Kavach misses its own cross-dataset target on telephony.** CLAUDE.md asks for
12–25% EER on an unseen synthesiser. On unseen telephony the codec model gets
**26.58–34.12%**, above the band on every pool. The only cell inside the band is the
*clean-trained* model on *clean* In-the-Wild audio, 17.69%. Report the miss; do not
quote the in-domain figure and let a reader assume it transfers.

**2. Codec augmentation's advantage mostly evaporates cross-dataset.** Relative EER
reduction versus the clean-trained model on the same condition:

| condition | ASVspoof | In-the-Wild |
| --- | --- | --- |
| codec (matched) | 85% | **20%** |
| codec_unseen | 67% | **16%** |
| codec_unseen_b | 74% | **8%** |

It still helps everywhere, and the CIs do not overlap, so the effect is real. But
"85% relative reduction" is an in-domain statement, and saying it unqualified about
real calls would be false.

**3. The clean-audio trade-off is worse cross-dataset.** On ASVspoof, codec training
costs 2.36 points on clean audio (4.02% → 6.38%). On In-the-Wild it costs 7.75 points
(17.69% → 25.44%). If the incoming audio is *not* telephony, the codec model is the
wrong one to use.

### What this means for the SIH demo

The judge demo — a judge speaks, then a clone of their voice speaks over a phone path —
is an **unseen synthesiser on unseen telephony**. That is the 34.12% cell, not the 4.88%
one. A single-model system is not good enough for the demo claim, which is precisely what
Phases 3–4 exist to fix: prosody, silence forensics and ECAPA give independent evidence,
and calibrated fusion is where the combined number has to come from. Treat 34.12% as the
**baseline Phase 4 must beat**, and measure fusion against it on this same corpus.

### Corpus notes, needed to read the numbers honestly

- 31,779 utterances, 37.9 h, 16 kHz mono, matching the published figures exactly.
  20.76 h bonafide / 17.09 h spoof against a published 20.7 / 17.2.
- **All 54 speakers appear in both classes**, so EER cannot be inflated by the model
  learning that a given speaker is always fake.
- The release carries 54 distinct speaker names where the paper says 58. Counts and
  duration match exactly, so this is a naming difference, not missing data.
- **The audio is already lossy** — it was scraped from public video. Its `clean` column
  is *not* comparable to ASVspoof's pristine `clean` column, and telephony degradation is
  applied on top of existing compression. That is realistic for a call, but do not read
  the two corpora's clean columns against each other.
- The corpus does not identify the synthesiser, so `system_id` is a flat `itw_spoof` and
  there is no per-attack breakdown. It is deliberately not an ASVspoof A-code.

Reproduce (~50 min; the three codec caches are now warm under `data/cache/in_the_wild/`):

```powershell
uv run python scripts/prepare_in_the_wild.py
uv run python scripts/evaluate.py `
  --manifest data/processed/in_the_wild/manifest.csv `
  --checkpoint clean=models_store/clean/best.pt `
  --checkpoint codec_augmented=models_store/codec_augmented/best.pt `
  --conditions clean codec codec_unseen codec_unseen_b `
  --cache-root data/cache/in_the_wild `
  --out-dir models_store/reports/in_the_wild
```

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

- [x] **Prosody scorer — built, trained, measured. Real but weak, and it does not
      transfer.** 27 features (F0, perturbation, energy, pause) → class-weighted
      gradient boosting. `src/kavach/signals/prosody.py`, `models_store/signals/`.

  | evaluation | EER (all features) | EER (leaky family dropped) |
  | --- | --- | --- |
  | ASVspoof clean | 16.68% | 24.89% |
  | ASVspoof codec | 17.74% | 24.65% |
  | ASVspoof codec_unseen | 18.42% | 26.51% |
  | In-the-Wild clean | 44.66% | 44.43% |
  | In-the-Wild codec_unseen | 44.33% | 44.03% |

  **Roughly half the in-domain skill was the ASVspoof silence artefact.** Dropping
  `speech_ratio`, `voiced_ratio` and `voiced_prob_*` costs 8 points in-domain
  (16.68% → 24.89%) and *improves* cross-dataset slightly. Quote the no-leak column;
  `models_store/signals/prosody_noleak.joblib` is the honest model.

  Notably **codec-robust** (24.89% → 26.51% across unseen telephony) but near-chance
  cross-corpus (AUC 0.59). Prosody as built measures something ASVspoof-specific.

- [x] **Is prosody decorrelated from the artifact model?** Yes, and it still is not
      enough. Joined per-utterance on `utt_id`, condition `codec_unseen`:

  | | ASVspoof | In-the-Wild |
  | --- | --- | --- |
  | artifact model alone | 12.12% | 34.12% |
  | prosody alone | 26.51% | 44.03% |
  | Spearman rho | +0.219 | +0.134 |
  | naive rank-mean fusion | **9.91%** | **33.80%** |

  Low correlation is real, so fusion is worth doing: in-domain it buys 2.2 EER points.
  Cross-dataset it buys 0.3, which is inside the noise. **The 9.91% is an optimistic
  upper bound** - the fusion weight was scanned on the same set it is reported on. Phase 4
  must fit fusion weights on validation and re-measure. Reproduce with
  `--save-scores` on `scripts/evaluate.py`.
- [x] **Silence forensics — built, gated, trained. Almost nothing survives on telephony.**
      `src/kavach/signals/silence.py`. Describes the *character* of the noise floor —
      level, drift, stationarity, spectral shape, digital-zero fraction — and never how
      much silence there is.

  Two artefacts had to be removed before it could be measured honestly, and both were
  caught by measurement rather than reasoning:
  - **Availability is itself a class signal.** ASVspoof bonafide files have usable
    non-speech 100% of the time against 44.6% for spoof, AUC 0.78 from that alone. The
    scorer is therefore trained and evaluated only on rows where it can answer (83.1% of
    train), and availability is never a feature.
  - **`silence_frames` was duration in disguise**, and was the strongest feature at AUC
    0.662. Now a diagnostic. The guarding test banned "duration" and "pause" by name and a
    frame count walked past it; the ban now covers counts, frames, seconds and lengths.

  **On clean audio it is the strongest cross-dataset secondary signal we have. Telephony
  annihilates it.** The clean-condition comparison was run to test that rather than assert
  it:

  | evaluation | clean | codec_unseen |
  | --- | --- | --- |
  | ASVspoof validation | **14.05%** (AUC 0.941) | 44.94% (AUC 0.577) |
  | ASVspoof test | 28.36% (AUC 0.794) | 43.27% (AUC 0.606) |
  | **In-the-Wild test** | **33.28%** (AUC 0.719) | 47.98% (AUC 0.532) |

  33.28% cross-dataset beats speaker consistency (35.55%) and buries prosody (44.66%).
  The hypothesis it was built on — real rooms have structured noise floors, generators do
  not — holds, and holds *across corpora*, which nothing else here manages.

  **Why telephony destroys it, measured on real audio.** The degradation chain replaces the
  source's noise floor with the channel's. On one utterance the non-speech floor moved from
  −45.6 dBFS to −36.3 dBFS through the harsher path (12 dB SNR added) and barely moved
  through a gentler one (21 dB). Between the added line noise and the codec's own
  bandlimiting, the room tone the scorer keys on is largely gone.

  **This is most likely a real-world limit, not a simulation artefact** — a genuine phone
  call's silence also carries line noise rather than the speaker's room tone. Stated as
  inference, not measurement: confirming it needs real call recordings. If it holds, silence
  forensics belongs to a wideband deployment (an app, a VoIP leg with a wideband codec) and
  not to the 8 kHz telephony case, and no amount of codec-augmented training recovers
  information the channel has erased.
- [x] **ECAPA-TDNN speaker consistency — built and measured. The first secondary signal
      that survives a change of corpus.** `src/kavach/signals/speaker.py`.
      Returns `null` with status `no_enrollment` when nothing is enrolled, and refuses an
      unknown speaker rather than scoring them against the nearest enrollment.

  Measured on In-the-Wild, which suits it uniquely: all 54 speakers appear in *both*
  classes, so each is enrolled on 5 genuine clips and asked whether their **own** fakes
  score lower. Enrollment utterances are excluded from trials and the exclusion is
  asserted.

  | condition | EER | mean cosine (bonafide / spoof) | gap |
  | --- | --- | --- | --- |
  | clean | **35.55%** [35.04–36.08] | 0.601 / 0.524 | 0.077 |
  | codec | 42.46% [41.82–43.03] | 0.583 / 0.546 | 0.037 |
  | codec_unseen | **46.17%** [45.63–46.73] | 0.566 / 0.547 | 0.019 |

  52 of 54 speakers enrolled, 31,462 trials each.

  On ASVspoof, under the *same* held-out telephony condition:

  | split | speakers | EER | mean cosine (bonafide / spoof) | gap |
  | --- | --- | --- | --- | --- |
  | validation (attacks A01–A06) | 20 | 20.18% | 0.662 / 0.466 | 0.196 |
  | test (unseen A07–A19) | 67 | **22.24%** [21.74–22.73] | 0.657 / 0.489 | 0.168 |

  **Correction to an earlier reading in this file.** Seeing 35.55% → 46.17% within
  In-the-Wild, I attributed the collapse to telephony. The ASVspoof numbers refute that as
  the main cause: under *identical* telephony, ASVspoof test reaches 22.24% with a cosine
  gap of 0.168, while In-the-Wild reaches 46.17% with a gap of 0.019. Telephony does hurt
  — 35.55% → 46.17% within one corpus is real — but the corpus difference is far larger.

  **The actual finding, and it matters for the demo.** ASVspoof's 2019-era TTS and VC
  attacks often do *not* reproduce the target speaker's identity, so an off-the-shelf
  speaker embedding catches them easily. In-the-Wild's fakes are modern, real-world clones
  of public figures, and they *do* reproduce identity — the cosine gap is 0.077 even on
  clean audio and 0.019 through a phone. **Speaker consistency exploits a weakness that
  current cloning has largely fixed.**

  The SIH demo uses a modern clone (XTTS-v2 / F5-TTS), so In-the-Wild is the number to
  plan against, not ASVspoof's. Expect speaker consistency to contribute little there.
  Codec-adapting the embedding is still worth doing, but it addresses the smaller of the
  two gaps.

### Avi's voice clips — DONE, room tone included

Re-recorded 2026-08-29 on the PC with Windows audio enhancements disabled, after two
earlier attempts were destroyed by noise suppression.

- [x] `avi_01.wav` 36.48 s, `avi_02.wav` 36.84 s, `avi_03.wav` 37.10 s — canonical
      PCM_16 / 16 kHz / mono at `data/samples/avi/`. 48 kHz AAC sources kept verbatim at
      `data/samples/avi/raw/avi_0N_source.wav`.
- [x] **Room tone present and verified.** 3.4–3.7 s of lead-in before VAD finds speech,
      6.6–8.2 s of non-speech per clip — more usable silence than ASVspoof bonafide
      averages (1.94 s). No clipping.

| | phone take (rejected) | PC take (accepted) | ASVspoof bonafide |
| --- | --- | --- | --- |
| exact zeros in lead-in | 97.4% | **0.3%** | 4.3% |
| noise floor | −91 dB | **−41 dB** | −59.8 dB |

**What went wrong twice, so it is not repeated.** Phone recorders gate the noise floor to
digital zero. The first re-take was measured at 97.4% exact zeros at −91 dB — the timing
was perfect, 3 s lead-in and all, but there was literally nothing to measure. Room tone is
the input to silence forensics, so a gate destroys precisely the signal being collected.
The fix was disabling Windows audio enhancements plus any vendor DSP (Realtek/Nahimic),
not changing the file format. **Verify a recording by measuring its noise floor, never by
trusting that the take followed instructions.**

Two caveats to carry into any number produced from these clips:

- **The floor is ~19 dB louder than ASVspoof's** (−41 vs −59.8 dB) because a hostel is not
  a studio. It is more realistic than the corpus, but the silence scorer sees a regime it
  was not trained on, and that scorer is already at 44.94% EER. Treat its output on this
  voice as unproven rather than trusted.
- **Still AAC-sourced**, at 203 kbps mono, which is near-transparent and preserved the
  −41 dB floor intact. Not worth re-recording, but if a clean-condition number on this
  voice ever looks suspiciously good, suspect this first — the same reasoning that made
  the F5 clean column unquotable.

---

## Phase 4 — calibrated fusion + streaming risk engine

- [x] **Logistic regression over sub-scores, fitted on validation.**
      `src/kavach/fusion/calibrate.py`. First honest fused result, condition
      `codec_unseen`, weights from ASVspoof validation and reported on splits that took no
      part in fitting:

  | set | prior | artifact alone | fused | delta | ECE at true prior |
  | --- | --- | --- | --- | --- | --- |
  | asvspoof2019:test | 0.103 | 12.12% | **7.90%** | −4.22 | 0.0595 |
  | in_the_wild:test | 0.628 | 34.12% | **33.95%** | −0.17 | 0.2820 |

  Signal ablation, all four fitted on validation:

  | signals | ASVspoof | In-the-Wild |
  | --- | --- | --- |
  | artifact only | 12.12% | 34.12% |
  | + speaker | 10.08% | 34.34% |
  | + prosody | **7.90%** | **33.95%** |
  | + silence | 7.90% (score adds ~0) | 33.95% |

  Artifact-only fusion reproduces 12.12% / 34.12% exactly, which is the monotone
  invariant holding on real data rather than only in tests.

  ### A leak found in fusion's own missing-value design

  The first four-signal run reported **5.00%** on ASVspoof. It was not real. Ablation:

  | variant | ASVspoof | In-the-Wild |
  | --- | --- | --- |
  | as first measured | 5.00% | 33.13% |
  | silence *presence* neutralised, scores kept | 7.79% | 33.95% |
  | silence *scores* destroyed, presence kept | **5.04%** | **33.13%** |

  Destroying the silence scores changed nothing. The entire contribution came from the
  **presence indicator** — the fusion layer had rediscovered "ASVspoof bonafide files
  contain silence" (availability AUC 0.78) through the very mechanism built to handle
  honest absence. `ScoreFusion` now takes `presence_signals`, silence is denied one, and
  two tests pin it, including one with a synthetic signal whose absence perfectly encodes
  the label.

  **Quote 7.90% / 33.95%, never 5.00%.**

  ### Clean-condition fusion, and a prediction that was wrong

  | set | prior | artifact alone | fused | delta | ECE at true prior |
  | --- | --- | --- | --- | --- | --- |
  | asvspoof2019:test | 0.103 | 6.38% | **3.37%** | −3.01 | 0.0996 |
  | in_the_wild:test | 0.628 | 25.44% | **23.03%** | −2.41 | 0.1969 |

  Coefficients: artifact 7.04, speaker 1.18, silence 0.87, prosody 0.79 — every signal
  earning a positive weight, unlike the telephony case where only the artifact model
  mattered.

  **A prediction recorded and then falsified.** The artifact model reaches 0.24% EER on
  ASVspoof validation clean (trap 3: LA dev reuses training attacks A01–A06), and this file
  predicted the fit would be degenerate — one near-perfect signal leaving nothing to learn.
  It was not. The *other* signals still carried information on that split, so the weights
  came out sensible and fusion helped on both corpora. `--fit-holdout` was built to work
  around the problem and turned out not to be needed here; it is kept because the sanity
  check it enabled found something else (below).

  ### In-corpus fitting can hurt

  `--fit-holdout 0.4` refits per corpus on a speaker-disjoint fraction. On `codec_unseen`:
  ASVspoof 12.23% → 7.37% as expected, but In-the-Wild 33.26% → **37.87%**, worse. Fitted on
  22 of its own speakers, the fusion picks up speaker-specific noise that does not survive
  to the disjoint half. The secondary signals are close enough to chance on telephony that
  in-corpus fitting actively harms — another way of measuring the same conclusion.

- [x] **Missing-sub-score handling.** Each signal contributes a value column and a
      presence column; absent contributes zero to both, so the model learns a distinct
      response to absence rather than being told a measurement of 0.5 occurred.
- [x] **Prior correction.** A probability means nothing without a base rate, and ours
      differ sixfold (ASVspoof eval 10.3% bonafide, In-the-Wild 62.8%). `predict_proba`
      takes an explicit deployment prior and shifts the log-odds; ECE falls 0.2026 → 0.0701
      on ASVspoof, EER unchanged to 12 decimal places. It is an argument, not a constant,
      because the base rate is a property of the call stream.
- [ ] **Calibration under domain shift is still poor.** In-the-Wild stays at ECE 0.26 even
      at its true prior. Prior correction fixes a base-rate mismatch; it does not fix
      domain shift, and 0.26 is the honest size of what remains. Needed before any
      operator-facing probability is shown.
- [ ] Add the speaker signal to fusion once ASVspoof speaker trials finish; it is the only
      secondary signal that transfers, so it is the one most likely to move the
      cross-dataset number.
- [x] **EMA temporal aggregation — built and tested**, `src/kavach/fusion/streaming.py`,
      37 tests. Bias-corrected exponential moving average of per-chunk risk, in log-odds,
      clocked in speech seconds. Three decisions, each with a plausible wrong version:
      it **averages rather than accumulates** (windows overlap 50%, so summing log-odds
      as independent evidence would walk a steady 0.7 up to certainty on call length
      alone — pinned by a test); it averages **in log-odds, not probability**; and a
      VAD-rejected window never reaches it, so a caller who pauses does not drift toward
      bonafide for pausing. Detection is timestamped when the dwell *completes*, not when
      the run of high scores began — the earlier stamp flatters the metric by claiming a
      decision the system had not yet made.
- [~] **Time-to-detection — metric and harness built, not yet measured.**
      `time_to_detection()` plus `scripts/measure_time_to_detection.py` (17 more tests).
      Undetected calls are censored rather than dropped: a median over the successes alone
      *improves* as the detector gets worse, because the slow calls fall out. The bonafide
      false-alarm rate is returned in the same object, since any threshold detects
      instantly if it will flag everybody.
      - **It cannot be measured on ASVspoof utterances, and this was measured not assumed.**
        Eval split median duration **2.82 s**, p90 5.06 s, 0.9% of files reach 8 s. At a
        2 s window on a 1 s hop that is one or two chunks, so "did it cross within 3 s"
        would be answering "was the file longer than 3 s".
      - Measured on **In-the-Wild, 3,481 files ≥ 8 s, 54 speakers, 686 min** — real
        continuous audio, not utterances spliced end to end, which would put a synthetic
        discontinuity into the exact signal the detector reads.
      - Calibration is fitted on half the speakers and reported on the other half, so the
        0.9 threshold means something. Chunk-level EER at the chosen window is printed
        beside the latency: the head trained on 4 s crops, and a fast detection from a
        detector pushed off its training distribution is not a result.
      - **Blocked on the GPU**, which is running codec_modern training and F5 generation.
- [x] **Time-to-detection — MEASURED. Latency is nearly fine; the detection rate is not.**
      `codec_augmented` on In-the-Wild, 3,481 calls >= 8 s, 54 speakers, 4 s window on a
      1 s hop, calibration fitted on half the speakers and reported on the other half.

      | condition | chunk EER | p>=0.80 | p>=0.90 | p>=0.95 |
      | --- | --- | --- | --- | --- |
      | clean | 20.51% | 4.71 s / 27.7% det / 2.1% FA | **4.77 s / 15.8% / 1.0%** | 4.81 s / 8.7% / 0.3% |
      | codec_unseen | 30.04% | 4.74 s / 9.8% / 3.4% | **6.42 s / 1.0% / 0.2%** | never / 0% / 0% |

      **Supersedes an earlier wrong figure.** A first run reported 15.12 s at 90% on
      telephony. The speech clock summed each window's whole content, but windows overlap
      by `window - hop`, so at 4 s on a 1 s hop every second was counted about four times.
      The demo exposed it - a 37 s clip reported 116.96 s of speech. Each window is now
      charged only for the audio it adds, pinned by three tests including one asserting
      summed speech can never exceed the clip duration. Two existing tests failed on the
      change and deserved to; they had encoded the bug. The **detection rate was never
      affected** - whether a call crosses does not depend on the clock's units.

      **Every median sits at the floor, and that is the finding.** The first window is
      charged ~4 s and each later one ~1 s, so with a dwell of 2 the earliest possible
      declaration is ~5 s. Medians of 4.71-4.81 s across every threshold mean detection,
      when it happens, happens in the first two windows. **The system is confident
      immediately or never; it does not accumulate confidence over a call.** So latency
      was never the interesting number - the detection rate is: 15.8% clean, **1.0% on
      telephony**.

      **The 4 s window is the latency floor**, which makes CLAUDE.md's 2-4 s target barely
      reachable by construction. Getting under it needs a 2 s window, which pushes the
      model off the 4 s crops it trained on and would likely worsen chunk EER. That is a
      trade to measure, not a knob to turn.

- [ ] Run `peer-review` against this design. A subtly wrong probability here poisons every
      downstream number.

## Phase 5 — FastAPI serving — CORE DONE

- [x] **`WS /stream`, `POST /analyze`, `GET /health`** — `src/kavach/serving/app.py`,
      driven by `StreamingSession` in `serving/engine.py`, which both routes share so a
      dropped file and a live microphone cannot diverge. Run it with
      `uv run uvicorn kavach.serving.app:app --port 8100`.
- [x] **Verified against the real checkpoint**: the genuine call peaks 0.343 → NO ACTION,
      the 25 s cloned call peaks 0.862 → ELEVATED, matching the offline harness through a
      separate code path.
- [x] **Raw audio is never written to disk.** Uploads decode in memory and are discarded;
      the socket keeps only the chunker's ring buffer.
- [x] **No checkpoint or no calibrator ⇒ `model_not_trained`**, and `StreamingSession`
      refuses to construct at all.
- [ ] `POST /enroll` and `GET /call/{id}/report` — the speaker signal is wired into the
      offline demo but not the API.
- [x] **Latency p50/p95 per chunk — MEASURED, and the target is met with ~6x margin.**
      `scripts/benchmark_latency.py`, RTX 4070 SUPER, end to end per window (VAD, XLS-R,
      AASIST, calibration, aggregation) with `torch.cuda.synchronize()` around every
      interval — without it CUDA's asynchrony reports figures about 10x too good.
      **p95 45-50 ms against a 300 ms target**, peak VRAM 0.65 GB, so compute is the
      constraint and not memory. Cold start ~700-1500 ms once per process.
      **Capacity is roughly 8-20 concurrent calls per GPU**, deliberately quoted as a
      range: the crossing is noisy, mean per-window latency wanders 44-65 ms across repeat
      runs at the same concurrency, and 16 came back OVERLOADED in a sweep where 20 passed.
      Tens of calls per GPU, not hundreds.
- [ ] ONNX export. Not attempted; the PyTorch path already clears the target so this is
      an optimisation, not a requirement.
- [ ] SQLite persistence. Currently nothing is stored between calls at all.

## Live calls — WebRTC, because PSTN costs money

- [x] **The call warns the person being called.** Once the incoming voice sustains
      ELEVATED or higher, `/call` raises a full-width banner naming what happened, the
      peak score, and three concrete things to do — do not act on the request, hang up and
      call back on a number you already have, ask something only the real person knows.
      Plus a short two-tone chime, deliberately not a siren: this is advice to someone
      mid-call, and a frightening noise pushes people to hang up on a relative rather than
      calmly verify. A **Test alert** button exists so the sound is known to work before
      anyone relies on it.
- [x] **The alert sticks once raised.** The risk score is recency-weighted, so a caller
      who says one incriminating thing and then chats normally would otherwise watch the
      warning quietly vanish at exactly the moment it mattered.
- [x] **The banner states that Kavach can be wrong**, names the 34% cross-dataset error
      and the wideband-Opus false-positive regime, and calls itself a prompt to verify
      rather than an accusation. A real person can fail it.
- [x] **PC-to-phone joining made survivable.** `GET /net` reports the address the OS would
      actually route from — filtering loopback, link-local and VirtualBox adapters, which
      is how a dead address got typed into a phone once — and the page shows it as a join
      URL with a QR code. The QR degrades to a printed URL offline.
- [x] **Connection failures are legible.** ICE state is displayed, and a failed connection
      says "peer-to-peer blocked — try a phone hotspot instead of shared wifi" rather than
      "not connected", because that is the actual cause on hostel and venue networks.


- [x] **`/call` scores a real two-party call**, `docs/call.html` plus `WS /rtc/{room}`
      signalling, 7 tests. Two devices, real network, Opus, real jitter. It scores the
      **incoming** leg, because whether *you* are real is not the question.
- [x] **Media never touches the server.** Signalling relays SDP and ICE as text and
      nothing else; a test asserts there is no binary path in that handler. Routing call
      audio through a process whose storage rule is "features and scores, never raw audio"
      would contradict the rule at its source.
- [x] Second peer makes the offer, a third caller is refused rather than silently joining,
      hanging up notifies the other side, rooms are cleaned up.
- **What this is not.** A **wideband VoIP leg, not an 8 kHz PSTN line.** That is the
  regime Kavach is strongest in — 23.03% cross-dataset against 34.12% through a phone —
  so a call demo shows the good case and must be described as such. Real PSTN needs a paid
  account with KYC, which the Rs 0 budget rules out; the telephony *channel* is instead
  simulated and measured over 71,237 utterances and eight held-out configurations, which
  is the more rigorous half anyway.
- Serve with `--host 0.0.0.0` so a second device can reach it, and use the LAN address.

## Phase 6 — dashboard — DONE

- [x] `docs/live.html` — mic capture and drag-drop upload against the live API, drawing
      the trajectory as it arrives. Dark operator console, recommends verification and
      never rejects.
- [x] `docs/console.html` — the presentation console for judges: the demo trajectories
      wideband against telephony, the 2×2 collapse, what each signal is worth, and a
      "what we cannot yet claim" panel. Published as an artifact.
- [x] **The operator console — BUILT.** `docs/ops.html` at `/ops`: recent calls with
      band tallies, one call's **three signals side by side** (voice artifacts, live
      verification, what was asked for), the evidence phrases that justify a flag, and the
      pending-transfer decision screen CLAUDE.md asks for.
- [x] **The transfer screen recommends verification and has no reject button**, which is
      the point rather than an omission — 34.12% cross-dataset error means a confident
      automatic block would be wrong often, and being wrong means refusing a real person
      over their own voice. Requesting verification holds the transfer without accusing
      anyone; approving records that the recommendation was overridden, which is the
      outcome worth measuring.
- [x] **A signal that did not run is shown as absent, never as reassurance.** The
      recommendation names what was not run, because "no challenge issued" is not the same
      as "the caller passed".
- [x] **Persistence, which Phase 5 had left undone.** `src/kavach/serving/store.py` plus
      `GET /calls` and `GET /call/{id}/report`, 12 tests. Features and scores only: there
      is no audio column at all, and the transcript is dropped by default while the
      evidence phrases survive, because a recommendation an operator cannot audit is worse
      than no recommendation. Retention is a recorded choice, so a later reader knows which
      policy was in force.



## Phase 10 — eval report — DONE

- [x] **`models_store/reports/EVALUATION.md`**, generated by
      `scripts/build_eval_report.py` rather than written by hand, so it cannot drift from
      the runs it describes. Ten sections; **it leads with what fails**, because a reader
      who meets the limitations last wonders what else was buried.
- [x] Every number is read from `models_store/reports/` JSON, or declared once in
      `MEASURED` with the run that produced it named beside it.
- [x] Regenerate with `uv run python scripts/build_eval_report.py` after any new run.

## Phases 7–10

- [x] **7 — active challenge-response — BUILT.** `src/kavach/challenge/`, 40 tests, plus
      `POST /challenge` and `POST /challenge/verify`. This exists because passive
      detection is weak exactly where it matters: if the audio will not tell us, make the
      caller do something.

      **Threat model, because the value depends entirely on it.** A *pre-rendered* clone
      cannot answer an unpredictable question at all, so content defeats it. A *live
      synthesis pipeline* can answer correctly but has to accept text, run inference and
      play the result, which shows in response latency. **Real-time voice conversion
      answers correctly and quickly, and challenge-response does not defeat it** — only
      the passive score speaks to that case, and it is weak on telephony. This narrows the
      gap; it does not close it.

      Three measurements, reported separately: content (Whisper transcript against the
      expected sequence), onset latency (VAD, 0.15–2.5 s is the human window), and passive
      risk on the response audio. **No calibrated probability**, because fitting one needs
      a labelled corpus of genuine and attacked responses and Kavach has none — the
      verdict is a documented rule and is labelled as one.

      Two security properties pinned by tests: the expected answer never reaches the
      client, and a challenge is single-use, because replaying a recording of a correct
      answer is the attack this defends against.

      **One real flaw found on real audio and fixed:** matching was anchored, so a caller
      prefacing their answer ("sure, it's four seven two nine one") failed. `normalise`
      maps spoken homophones, so 20 s of unrelated prose measured on Avi's voice
      normalised to "24" purely from *for* and *to*. Matching is now free-start/free-end
      approximate substring, with tests that it still rejects a wrong answer.
- [x] **8b — India-specific scam intelligence in S3 — BUILT.** `src/kavach/semantic/india.py`,
      83 new tests. Eight Indian playbooks (digital arrest, fake KYC, courier/customs,
      OTP/UPI credential extraction, refund/cashback, investment, loan advance-fee,
      family emergency) in English and Hinglish, reported as `scam_patterns` on
      `POST /semantic`. **Not a fourth signal** — it is S3 given local vocabulary, and it
      still describes the request rather than the voice. A hook fires only with independent
      corroboration, and awareness/refusal contexts are capped, because the failure that
      would make this useless in India is flagging the ordinary words of Indian banking.
      No EER and no percentage: there is still no labelled corpus of genuine and fraudulent
      Indian transcripts. The generic seven families are byte-identical to before.

- [x] **8 — Ollama semantic layer — BUILT.** `src/kavach/semantic/`, 28 tests, plus
      `POST /semantic` taking a transcript or audio. **The one signal a telephony codec
      cannot degrade**: compression destroys the vocoder artifacts the detector reads and
      leaves meaning intact — which matters because telephony is exactly where the
      artifact model is weakest.

      Two layers, reported side by side. A **deterministic marker layer** over seven
      families of social-engineering pressure (payment, urgency, secrecy, credentials,
      authority, distress, avoiding verification), dependency-free and unit-testable, which
      always answers. And **Qwen2.5 7B via local Ollama** for what patterns cannot see. The
      higher of the two is shown and disagreement is surfaced, never averaged: they look
      for different things, so a hit from either is a reason to verify.

      **Measured on live Qwen, and the subtle case is the justification.** *"Could you do
      the same again today, and maybe not mention it to Dad"* — no keywords at all,
      patterns saw nothing, the model returned `notable`. Meanwhile a **genuine emergency**
      came back `notable` rather than `high`, with a plausible innocent reading attached.
      Steady-state latency 0.8–3.0 s; the first call pays ~4.7 GB of VRAM load, which is
      why the timeout is 120 s.

      **It describes the request, never the voice**, and a caveat saying so travels with
      every result. A frightened relative asking urgently for money trips every marker
      here — so this raises the value of verifying who is calling, and is never evidence
      that a voice is synthetic. No probability and no EER: there is no labelled corpus of
      genuine and fraudulent transcripts, so the level is a documented rule.

      Ollama was already installed and `qwen2.5:7b-instruct` already pulled. The home
      Ubuntu
      server is not always to hand, and it was never required: Ollama runs on the 4070
      SUPER, where Qwen2.5 7B at Q4 (~4.5 GB) and the detector (2.2 GB) fit in 12 GB
      together. Same locked stack, different host, so no ASK AVI needed. Use the server
      when it is available, localhost otherwise.
- [ ] **9** — Indic spoof dataset. **Not blocked; that note was an assumption nobody
      checked.** There is no institutional request form. `ai4bharat/IndicF5` is a
      HuggingFace *gated* repo — one click to accept terms — MIT licensed, 11 Indian
      languages, and it clones from **a reference clip plus its transcript**, which is the
      identical interface to the F5-TTS already working in `.venv-f5`. Indic generation is
      therefore a checkpoint swap in `generate_spoofs_f5.py`, not a new pipeline.
      Access verified 2026-08-30 with `HF_TOKEN` in `.env` (untracked).

      **UPDATE — it works, via the checkpoint rather than their wrapper.**
      `scripts/generate_spoofs_indic.py` loads IndicF5's weights into a plain f5_tts DiT
      and skips `INF5Model` entirely. Two fixes were needed and both were silent failures:
      strip the `_orig_mod.` that `torch.compile` bakes into saved keys, and **force
      float32** — f5_tts casts to float16 on any CUDA device of capability 7+, IndicF5's
      weights go to NaN there, and `sf.write` clamps NaN to a valid wav full of
      full-scale noise. Measured: fp16 gives rms NaN / peak NaN / all-finite False; fp32
      gives rms −22.2 dB / peak 0.618. The script now refuses to write non-finite samples.

      **First cross-lingual result, and it is not a measurement.** 12 Hindi clones of Avi
      (cross-lingual: English reference, Hindi output) against genuine human Indic speech:

      | audio | risk |
      | --- | --- |
      | genuine Punjabi, human | 0.011 |
      | genuine Marathi, human | 0.305 |
      | Hindi clones of Avi, IndicF5 | **1.000, all 12** |

      The reassuring part: the detector is **not** simply flagging Indic language, which
      was the failure to fear — genuine Indic speech scores low, and a model that flagged
      every Hindi speaker would be the accent-false-positive harm CLAUDE.md names.

      The unreassuring part: **1.000 exactly, twelve times, is saturation, not skill.**
      n=2 genuine against n=12 spoof, different speakers, different languages, different
      recording chains, one generator — that is suggestive and it is not an EER. A real
      number needs genuine Hindi from the same chain as the clones, in quantity, and a
      check that IndicF5 leaves no trivially separable artefact of its own, the way F5's
      clipping did. Do not quote 1.000.
      **Not** `ai4bharat/indic-parler-tts`: 21 languages and Apache 2.0, but it is
      *described-voice* synthesis and cannot clone a specific person, which is the whole
      attack. IndicF5's terms require cloning only voices you have permission for, so keep
      this scoped to Avi's voice and public corpora.

      **Attempted 2026-08-30 and it does not load on this machine.** Correcting an earlier
      claim in this file that it was "a checkpoint swap, not a new pipeline" - that was
      wrong, and access being easy is not the same as integration being easy. Two
      independent blockers, both in IndicF5's own remote code:

      1. Its `__init__` wraps the vocoder and the DiT in `torch.compile`, which needs
         Triton. Triton is **not installed and not officially supported on Windows** -
         confirmed directly: `torch.compile` on a trivial lambda raises `TritonMissing`.
      2. That `__init__` also builds on CUDA *inside* transformers' meta-device init, so
         loading dies with "Cannot copy out of meta tensor". Neutralising `torch.compile`
         to identity does not help, because this failure is independent of it, and neither
         does `low_cpu_mem_usage=False`, `_fast_init=False`, `device_map="cpu"`, nor an
         explicit `torch.device("cpu")` context. Tried under transformers 5.16.1 and
         4.57.6 both.

      Not abandoned, just not cheap. The remote code is cached under
      `data/cache/huggingface/modules/transformers_modules/ai4bharat/IndicF5/` and could
      be patched locally to drop `torch.compile` and construct on CPU, or the checkpoint
      loaded into a plain F5-TTS `DiT` by hand. Budget an afternoon, not ten minutes.

      Side effect of the attempt, and it is a safe one: `.venv-f5` now has
      **transformers 4.57.6** rather than 5.16.1. F5-TTS was re-verified loading under it,
      so the working generator is unaffected.
- [ ] **10** — demo harness + eval report. The SIH deliverable. Needs the clips (have them).

---

## Open ASK AVI items

| Item | Blocking? | Note |
| --- | --- | --- |
| Room-tone re-record | no | See Phase 3 above. Everything proceeds without it. |
| Ollama LAN IP | no, until Phase 8 | |
| ~~AI4Bharat / IndicTTS access~~ | **resolved** | Gated HF repo, one click; token in `.env`. Never needed a request form. |
| Supabase project | no | Only when SQLite is outgrown |

---

## Environment snapshot (2026-08-27)

- `uv run python scripts/doctor.py` → **8/8**, 0 warnings (last checked 2026-08-24).
- **311 tests** passing, ruff clean (was 140 at the Phase 2 checkpoint; Phase 3-4
  signals and fusion added most of the rest, +58 for streaming, time-to-detection and
  the generator-name guard).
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
