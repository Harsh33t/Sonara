# SONARA — Comprehensive System Architecture & Master Specification
> **Document Purpose**: Complete technical, algorithmic, and architectural blueprint of the **Sonara** platform. This document serves as the single source of truth for engineering teams and AI models to understand, extend, debug, and reference every aspect of the project.

---

## Table of Contents
1. [Executive Summary & System Vision](#1-executive-summary--system-vision)
2. [Threat Model & The Telephony Codec Trap](#2-threat-model--the-telephony-codec-trap)
3. [Three-Signal Orthogonal Defense Architecture](#3-three-signal-orthogonal-defense-architecture)
   - [Signal 1: Acoustic Artifact Detection (AASIST + XLS-R)](#signal-1-acoustic-artifact-detection-s1)
   - [Signal 2: Live Challenge-Response Verification](#signal-2-live-challenge-response-verification-s2)
   - [Signal 3: Semantic Intent & Social Engineering Analysis](#signal-3-semantic-intent--social-engineering-analysis-s3)
4. [Signal Fusion, Calibration & Temporal Decision Engine](#4-signal-fusion-calibration--temporal-decision-engine)
5. [End-to-End Audio Pipeline & Streaming Mechanics](#5-end-to-end-audio-pipeline--streaming-mechanics)
6. [Complete Technology Stack & Dependencies](#6-complete-technology-stack--dependencies)
7. [Repository Topology & File Map](#7-repository-topology--file-map)
8. [Workspaces & Feature Breakdown (Page-by-Page)](#8-workspaces--feature-breakdown-page-by-page)
   - [Live Voice Protection (`/live`)](#81-live-voice-protection-live)
   - [Operator Console (`/ops`, `/operator`)](#82-operator-console-ops-operator)
   - [Presentation Evidence Console (`/evidence`, `/console`)](#83-presentation-evidence-console-evidence-console)
   - [Two-Party WebRTC Call Defense (`/call`)](#84-two-party-webrtc-call-defense-call)
   - [Call History & Audit Ledger (`/history`)](#85-call-history--audit-ledger-history)
   - [Cryptographic Evidence Report (`/report/:id`)](#86-cryptographic-evidence-report-reportid)
   - [Settings & Threshold Tuner (`/settings`)](#87-settings--threshold-tuner-settings)
   - [Global Command Hub (`⌘K` / `Ctrl+K`)](#88-global-command-hub)
9. [Empirical Benchmarks & Validation Metrics](#9-empirical-benchmarks--validation-metrics)
10. [Ethical Guardrails & Privacy Architecture](#10-ethical-guardrails--privacy-architecture)
11. [Future Roadmap & Planned Implementations](#11-future-roadmap--planned-implementations)
12. [AI System Prompt Context (How Other LLMs Should Use This Document)](#12-ai-system-prompt-context)

---

## 1. Executive Summary & System Vision

**Sonara** is an enterprise-grade, real-time voice defense system designed to intercept generative voice cloning and synthetic impersonation attacks during high-stakes telephony calls and financial authorization workflows.

### The Attack Landscape
Modern zero-shot text-to-speech (TTS) and voice conversion (VC) architectures—such as **ElevenLabs, F5-TTS, StyleTTS2, XTTS-v2, and CosyVoice**—can clone an arbitrary target voice with less than 3 seconds of reference audio harvested from social media, public speeches, or voicemail greetings. 

Adversaries leverage these clones to execute:
* **CEO / Executive Fraud**: Authorized wire transfer instructions issued over corporate VoIP or cellular lines.
* **Family Emergency / Grandparent Scams**: Distress calls claiming urgent medical or legal bail requiring immediate transfer (e.g., ₹50,000 via UPI/IMPS).
* **Call Center Social Engineering**: Bypassing traditional Interactive Voice Response (IVR) and conversational KYC agents to hijack customer accounts.

### The Sonara Mission
Sonara operates on live audio streams to output **continuous, calibrated authenticity risk assessments within ~46 ms**, fusing acoustic vocoder artifact detection, live phonetic challenge-response verification, and semantic intent classification into an attested advisory recommendation.

---

## 2. Threat Model & The Telephony Codec Trap

### The Academic Illusion (>98% Benchmark Fallacy)
Virtually all published deepfake detection literature (e.g., standard ASVspoof clean evaluations) tests models against uncompressed, 48 kHz / 16 kHz studio-quality audio. Under these laboratory conditions, simple CNNs and raw waveform classifiers easily attain **>98% accuracy** by latching onto high-frequency phase inconsistencies, ultrasonic vocoder artifacts, and spectral harmonic cutoffs above 4 kHz.

### The Real-World Telephony Trap
In commercial telecommunications (PSTN, cellular 3G/4G, low-bitrate VoIP):
1. **Narrowband Filtering**: Codecs like **G.711 (A-law/μ-law), AMR-NB, and GSM 06.10** strictly band-pass audio between **300 Hz and 3,400 Hz (8 kHz sampling rate)**.
2. **Phase Erasure**: Telephony codecs discard phase information entirely, reconstructing speech using algebraic code-excited linear prediction (ACELP). This process actively strips the physical phase artifacts that naive detectors depend on.
3. **Transmission Impairments**: Packet jitter, frame drops, and lossy compression masquerade as synthetic speech artifacts, generating massive false-positive spikes.
4. **Catastrophic Generalization Collapse**: Academic models deployed on real telephony collapse from >98% to **60–70% accuracy (close to a coin flip)**.

### Sonara's Counter-Measure: In-the-Loop Degradation Training
Sonara treats codec compression as the **primary threat environment**, not an edge case:
* Trained through an 8-preset telephony degradation pipeline simulating G.711, AMR-NB, GSM, Opus wideband, and random frame dropping.
* Employs self-supervised representations from deep SSL layers that capture linguistic and formant structures invariant to codec compression.
* Evaluated against **In-the-Wild** (31,779 utterances) across generators completely absent from the training set.

---

## 3. Three-Signal Orthogonal Defense Architecture

Sonara decouples voice authentication into three independent, orthogonal signal layers. An attacker capable of spoofing one layer inevitably trips the remaining two.

```
Incoming Stream ──► [S1: Acoustic Artifacts] ──► P(Artifact | Waveform)  ─┐
                ──► [S2: Live Challenge]     ──► P(Authentic | Phonetics)─┼─► Fused Score &
                ──► [S3: Semantic Intent]    ──► Coercion / Urgency Level─┘   Recommendation
```

---

### Signal 1: Acoustic Artifact Detection (S1)
* **Goal**: Detect vocoder artifacts, phase discontinuities, and formant inconsistencies in the raw waveform.
* **Model Backbone**: Frozen Facebook `wav2vec2-xls-r-300m` (300 million parameters, trained across 436,000 hours of speech in 128 languages). The backbone is frozen to preserve cross-lingual phonetic feature representations.
* **Classifier Head**: **AASIST** (Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks).
  - Trainable parameters: **~430,000** (compact 5.11 MB checkpoint).
  - Structure: Heterogeneous graph attention network modeling relationships across spectral frequency subbands and temporal frames.
* **Temporal Aggregator**:
  - Window size: **4.0 seconds** (matching model receptive crop).
  - Hop step: **0.5 seconds** (producing 2 updates per second).
  - Aggregator type: Exponential Moving Average (EMA) with half-life of 1.5 seconds.
  - Sticky Verdict / Hysteresis: Dwell time of 2 windows prevents transient blips from clearing high risk.

---

### Signal 2: Live Challenge-Response Verification (S2)
* **Goal**: Defeat pre-recorded voice clips, physical soundboards, and slow generative pipelines.
* **Mechanism**:
  1. The operator console or IVR mints a dynamic, phonetically balanced challenge (e.g., *"Repeat digits: 9 3 1 7 4"* or a localized phrase).
  2. The server keeps the expected token sequence server-side; the client only receives the prompt string.
  3. The caller's vocal answer is captured immediately following prompt termination.
* **Three Independent Verifications**:
  1. **Content Matching**: Local speech-to-text transcribes the audio and compares against expected tokens (Levenshtein distance & exact token hit).
  2. **Latency & Onset Analysis**: Measures vocal onset latency (<2.4s). Soundboard operators searching for clips and zero-shot neural models generating audio in the cloud trip this latency ceiling.
  3. **Simultaneous Passive Scoring**: Signal 1 runs concurrently on the answer audio to catch real-time voice conversion (VC) disguises.

---

### Signal 3: Semantic Intent & Social Engineering Analysis (S3)
* **Goal**: Assess the caller's request, financial demands, and psychological coercion markers.
* **Why It Is Essential**: **Codecs destroy vocoder artifacts, but they leave meaning 100% intact.**
* **Pipeline**:
  1. Audio is transcribed via local `faster-whisper` (large-v3 or base/small depending on GPU allocation).
  2. Text is evaluated against dual semantic engines:
     - **Deterministic Pattern Assessor**: High-precision regex pattern matchers scanning 6 threat families:
       - *Urgency / Immediacy*: *"Immediately"*, *"Right now"*, *"Do not hang up"*.
       - *Institutional Coercion*: *"Internal audit"*, *"Reserve Bank"*, *"Police cyber cell"*.
       - *Channel Secrecy*: *"Keep this confidential"*, *"Do not tell anyone"*.
       - *Account Manipulation*: *"Move to safe account"*, *"Unfreeze"*.
       - *Financial Redirection*: *"Wire to Rahul Sharma"*, *"₹50,000"*, *"IFSC code"*.
       - *Credential Extraction*: *"Read back the OTP"*, *"Password verification"*.
     - **Local LLM Intent Reasoner**: Fast local Qwen2.5 7B / Llama-3 8B evaluating psychological coercion nuance.
  3. **India-Specific Scam Taxonomy**: A third deterministic pass over eight recognised Indian playbooks — `digital_arrest`, `fake_kyc`, `courier_customs`, `credential_upi`, `refund_cashback`, `investment`, `loan_banking`, `family_emergency` — in English and Hinglish. A playbook hook scores nothing on its own; it fires only alongside independent pressure axes (threat, isolation, remote access, verification pretext, local urgency, payment mechanics, plus the seven generic families). Awareness, teaching and refusal contexts are capped, because a bank's own "never share your OTP" advice contains the request verbatim and means its opposite. Reported as `scam_patterns` beside the existing `patterns` and `language_model` blocks; there is no probability, for the same reason the rest of S3 has none.
  4. **Ethical Isolation**: S3 strictly describes the *request*, never the *voice*. A legitimate caller in a genuine family emergency will produce urgent language; thus, S3 escalates the requirement for identity verification without falsely declaring the caller's physical voice to be synthetic.

---

## 4. Signal Fusion, Calibration & Temporal Decision Engine

### Isotonic Probability Calibration
Raw model logits do not represent true probabilities. In Sonara, raw logits $z$ are passed through an Isotonic Calibrator fitted on held-out wideband chunks (`chunk_clean_wideband.joblib`):
$$\hat{P}(\text{bonafide}) = \text{Calibrator}(z), \quad \text{Risk} = 1.0 - \hat{P}(\text{bonafide})$$
* In-Domain Expected Calibration Error (ECE): **0.061**
* Cross-Dataset ECE on In-the-Wild: **0.26**

### Decision Bands & Guardrail Posture
| Risk Score Range | Decision Band | Recommended System Action |
| :---: | :---: | :--- |
| **0.00 – 0.49** | **NO ACTION** | Normal transaction flow; baseline confidence. |
| **0.50 – 0.69** | **ELEVATED** | Passive visual alert on operator dashboard; increased monitoring. |
| **0.70 – 1.00** | **RECOMMEND VERIFICATION** | Triggers challenge modal or secondary channel verification (out-of-band SMS/App push). **Never autonomously terminates calls.** |

---

## 5. End-to-End Audio Pipeline & Streaming Mechanics

### WebSocket Streaming Protocol (`/stream`)
1. **Client Handshake**:
   - Client connects via `wss://<host>:8443/stream`.
   - Server returns readiness payload with model checkpoint metadata.
2. **Configuration Handshake**:
   - Client emits JSON: `{"type": "config", "sample_rate": 44100}`.
   - Server configures an internal resampler to convert incoming float32 PCM stream to target **16,000 Hz**.
3. **Binary Frame Streaming**:
   - Client streams binary float32 PCM frames every 100–250ms.
   - Server pushes audio into `StreamingSession` circular buffer.
   - `SileroVAD` evaluates speech presence. Silence chunks are recorded without inflating the active speech analysis clock.
4. **Incremental Scoring Chunks**:
   - Every completed 4.0s window (with 0.5s hop) triggers head inference.
   - Server emits JSON:
     ```json
     {
       "status": "chunk",
       "index": 4,
       "end_s": 5.5,
       "speech_s": 4.0,
       "instant": 0.884,
       "smoothed": 0.862,
       "peak": 0.862,
       "band": "RECOMMEND VERIFICATION",
       "declared_at": 5.0
     }
     ```
5. **Warmup Window Handling**:
   - Windows < 4.0s are zero-padded so UI visual scrubbers activate instantly (`warmup_emit=True`), but warmup windows are strictly excluded from the sticky verdict aggregator to prevent zero-padding silence from diluting attack detection.
6. **Stream Termination**:
   - Client emits `{"type": "end"}`.
   - Server flushes trailing buffer, issues summary report, and persists feature audit log in SQLite.

---

## 6. Complete Technology Stack & Dependencies

### Core Machine Learning & Backend
* **Python**: `3.11.x`
* **Package & Dependency Manager**: Astral `uv`
* **Deep Learning Framework**: PyTorch `2.6.0+cu126`, Torchaudio `2.6.0+cu126`
* **Feature Extraction**: Hugging Face `transformers>=4.48`, `wav2vec2-xls-r-300m`
* **Voice Activity Detection**: `silero-vad>=5.1`
* **Speech-to-Text**: `faster-whisper>=1.2.1` (CTranslate2 backend)
* **DSP & Audio Resampling**: `soxr>=0.3.7`, `librosa>=0.10`, `soundfile>=0.12`, `scipy>=1.11`
* **Statistical Calibration**: `scikit-learn`, `joblib`
* **Web Server & Concurrency**: `fastapi>=0.141`, `uvicorn[standard]>=0.52`, `python-multipart`
* **Data Storage**: SQLite (`calls.db`), Pandas, PyArrow

### Frontend Architecture & Design System
* **Core Framework**: React `19.2.x` + TypeScript `5.8.x`
* **Bundler & Build Tool**: Vite `8.2.x` (`@vitejs/plugin-react`)
* **Styling**: Vanilla CSS tokens (`tokens.css`) + Tailwind CSS `v4.3`
* **Design Philosophy**: Apple Human Interface Guidelines (SF Pro typography, deep dark canvas `#000000`/`#0A0A0E`, light `#F5F5F7`, frosted glass navigation, hairline border tokens).
* **Animations & Micro-interactions**: `motion` (Framer Motion v13.x)
* **Iconography**: `lucide-react`, `@tabler/icons-react`
* **Audio Synthesis Feedback**: Custom Web Audio API procedural synthesizer (`soundEngine.ts`) synthesizing crystalline verification chords (C5/E5/C6) and sub-bass threat pulses (65 Hz sawtooth).

---

## 7. Repository Topology & File Map

```
d:\kavach\
├── .env                              # Active deployment environment configuration
├── .gitignore                        # Precise inclusion rules (commits 5MB model, ignores raw data)
├── pyproject.toml                    # Python project manifest and dependency pins
├── README.md                         # Executive presentation and setup documentation
├── SONARA_MASTER_SPEC.md             # This document (Master Technical Blueprint)
├── certs/                            # Local self-signed TLS certificates for secure WebRTC
│   ├── cert.pem                      # Public X.509 certificate
│   ├── key.pem                       # Private RSA key
│   └── openssl.cnf                   # SAN-enabled certificate configuration
├── configs/                          # Experiment configs and audio degradation parameters
├── data/                             # SQLite audit storage (calls.db) and test audio fixtures
├── docs/                             # Legacy standalone HTML presentation files
│   ├── app.html                      # Standalone complete SPA prototype
│   ├── ops.html                      # Standalone operator console
│   ├── console.html                  # Standalone benchmark presentation console
│   └── call.html                     # Standalone WebRTC two-party call prototype
├── frontend/                         # Modern React 19 Apple UI web application
│   ├── index.html                    # Root HTML with dynamic theme bootstrapper
│   ├── package.json                  # Frontend dependencies and Vite build scripts
│   ├── src/
│   │   ├── app/
│   │   │   ├── App.tsx               # Root component with error boundary
│   │   │   ├── providers.tsx         # AppContext (theme, toast system, server health polling)
│   │   │   └── router.tsx            # React Router v7 hierarchy
│   │   ├── components/
│   │   │   ├── audio/                # Waveform scrubbers and waterfall visualizers
│   │   │   ├── buttons/              # GlassButton (primary, secondary, icon, danger)
│   │   │   ├── charts/               # SVG risk trajectories and probability gauges
│   │   │   ├── feedback/             # SignalBadge, EngineBanner, Toast notifications
│   │   │   ├── layout/               # AppShell (navbar, command hub, content canvas, footer)
│   │   │   ├── navigation/           # TopNav (frosted pill header), CommandPalette (Cmd+K)
│   │   │   ├── protected-action/     # Transfer authorization action bars
│   │   │   ├── signals/              # Biometric radar, semantic markers, overview cards
│   │   │   ├── ui/                   # BorderGlow, animated-theme-toggler
│   │   │   └── verification/         # ActiveChallengeModal (digit & phrase challenge runner)
│   │   ├── lib/
│   │   │   ├── api.ts                # Typed REST client for FastAPI endpoints
│   │   │   ├── formatters.ts         # Probabilities, dates, timestamps, durations
│   │   │   ├── soundEngine.ts        # Procedural Web Audio tactile sound generator
│   │   │   ├── webrtc.ts             # WebRTCCallClient (signalling, audio leg management)
│   │   │   └── websocket.ts          # StreamingClient for live binary microphone analysis
│   │   ├── pages/
│   │   │   ├── CallDemoPage.tsx      # Two-party WebRTC incoming call scoring workspace
│   │   │   ├── CallHistoryPage.tsx   # Audit ledger with filtering and call inspector
│   │   │   ├── EvidenceReportPage.tsx# Cryptographic attestation generator & deep dive
│   │   │   ├── LiveProtectionPage.tsx# Live microphone stream & file drop workspace
│   │   │   ├── NotFoundPage.tsx      # Apple-styled 404 handler
│   │   │   ├── OperatorConsolePage.tsx# Enterprise 50-call queue & ₹50k transfer gate
│   │   │   ├── PresentationConsolePage.tsx # Trajectory scrubber & 2x2 robustness matrix
│   │   │   └── SettingsPage.tsx      # System posture, calibrators, and threshold tuners
│   │   ├── styles/
│   │   │   ├── index.css             # Tailwind v4 directives and Apple utility classes
│   │   │   └── tokens.css            # Hardware-accelerated Apple light/dark CSS variables
│   │   └── types/
│   │       ├── sonara.ts             # Canonical TypeScript interfaces for all data structures
│   │       └── kavach.ts             # Backward-compatibility alias re-exporting from sonara.ts
├── models_store/                     # Trained models & calibration artifacts
│   ├── codec_wideband/
│   │   └── best.pt                   # Production 299k-param AASIST head checkpoint (5.11 MB)
│   └── calibrators/
│       ├── chunk_clean_wideband.joblib # Production isotonic calibrator
│       └── chunk_clean_wideband.json   # Calibration parameters & metadata
├── src/kavach/                       # Core Python backend engine
│   ├── audio/                        # Chunking, VAD, sample-rate handling, codecs
│   ├── challenge/                    # Phonetic challenge generation & transcription verification
│   ├── features/                     # XLS-R SSL embedding extraction & prosody
│   ├── models/                       # AASIST GNN architecture implementation
│   ├── semantic/                     # Urgency, coercion, and heuristic intent detection
│   ├── serving/                      # FastAPI application, streaming sessions, SQLite store
│   │   ├── app.py                    # Main HTTP/WebSocket/WebRTC endpoints and SPA delivery
│   │   ├── engine.py                 # StreamingSession real-time audio chunk processor
│   │   └── store.py                  # CallStore SQLite persistence layer
│   └── utils/                        # Project paths, doctor checks, environment loaders
└── tests/                            # Pytest test suite (427 unit and serving regression tests)
```

---

## 8. Workspaces & Feature Breakdown (Page-by-Page)

### 8.1. Live Voice Protection (`/live`)
* **Primary Functions**: Real-time microphone capture and recorded audio file analysis.
* **Key Features**:
  - Micro-stream controller: Starts/stops live WebSocket PCM streaming.
  - Drag-and-Drop file analyzer: Accepts MP3, WAV, M4A, AAC, FLAC; decodes in memory and streams via chunker.
  - Biometric Signal Overview: Live indicators for Voice Artifacts, Challenge Verification, and Semantic Urgency.
  - Waveform Heatmap Scrubber: Visual temporal scrubber highlighting risk spikes across the audio duration.
  - Active Challenge Launcher: Dispatches on-demand numeric verification prompts directly to the active speaker.

### 8.2. Operator Console (`/ops`, `/operator`)
* **Target User**: Bank fraud operators, call center risk analysts, authorization managers.
* **Key Features**:
  - Live Tally Counters: Immediate visual status of Bonafide Authenticity, Elevated Caution, and Critical Verification Recommended.
  - 50-Call Audit Queue: Automatically polls recent transactions every 5 seconds; highlights active incoming calls.
  - 3-Signal Deep Dive: Displays Acoustic Formant Risk, Live Challenge Status, and Transcript Coercion flags side-by-side.
  - Simulated ₹50,000 Transfer Authorization Gate:
    - Simulates an emergency fund transfer requested over the phone to recipient *"Rahul Sharma - HDFC Bank"*.
    - Recommends verification based on fused signals.
    - Enables operator override with explicit compliance log attestation.

### 8.3. Presentation Evidence Console (`/evidence`, `/console`)
* **Target User**: Hackathon judges, compliance officers, machine learning researchers.
* **Key Features**:
  - Interactive Trajectory Comparison: Toggle dynamically between **Wideband Clean** and **Unseen 8 kHz Telephony Codec** to compare the risk trajectory of an authentic 37s call (Avi) vs a 25s F5-TTS synthetic voice attack.
  - 2x2 Telephony Robustness Matrix: Live interactive breakdown of all 71,237 evaluated calls across clean vs degraded permutations.
  - In-the-Wild Cross-Dataset Benchmark Table: Documents 31,779 utterances proving why `codec_wideband` (15.44% EER) outperforms competitors.
  - System Telemetry Strip: Real-time hardware footprint (VRAM: 2.21 GB, Latency: ~46 ms, Head params: 430k, Passing tests: 427).

### 8.4. Two-Party WebRTC Call Defense (`/call`)
* **Target User**: Live demonstration between two distinct physical devices (e.g., laptop operator and smartphone caller).
* **Key Features**:
  - Encrypted Signalling Relay: FastAPI acts as an SDP/ICE WebSocket relay; audio streams strictly peer-to-peer over WebRTC.
  - LAN/Hotspot Discovery: Detects viable network IP addresses and renders a high-resolution QR code for instant smartphone joining.
  - Incoming Leg Scoring: The local peer continuously resamples and scores incoming voice packets from the caller in real time.
  - Pinned Opus Bitrate: Enforces wideband transmission parameters (`maxaveragebitrate=48000, usedtx=0`) to prevent low-bitrate starvation artifacts.

### 8.5. Call History & Audit Ledger (`/history`)
* **Target User**: Forensic auditors, security compliance teams.
* **Key Features**:
  - Searchable audit database of all scored sessions.
  - Filters by risk band, date range, and duration.
  - Instant drawer preview showing window breakdown, peak risk, and declared timestamp.

### 8.6. Cryptographic Evidence Report (`/report/:id`)
* **Target User**: Legal, regulatory, and audit investigators.
* **Key Features**:
  - Deep-dive temporal breakdown of every 4.0s window scored during the call.
  - Transcript inspection (if enabled) with highlighted coercion markers.
  - One-Click Cryptographic Audit Attestation Download:
    - Generates a standalone JSON payload (`sonara-audit-<id>.json`) containing SHA-256 integrity seal, session metadata, peak scores, and zero raw audio retention verification.

### 8.7. Settings & Threshold Tuner (`/settings`)
* **Target User**: Security administrators and system integrators.
* **Key Features**:
  - Transparent Model Card: Checkpoint versions, training epochs, calibrator mappings, and ECE values.
  - Interactive Decision Threshold Tuners: Adjust elevated and verification recommended thresholds.
  - Audio Engine Preferences: Toggle procedural tactile acoustic feedback chimes.

### 8.8. Global Command Hub
* Accessible system-wide via `⌘K` (Mac) or `Ctrl+K` (Windows/Linux).
* Instant search across navigation targets, actions (start stream, drop file, launch challenge), and theme toggles.

---

## 9. Empirical Benchmarks & Validation Metrics

### Telephony Generalization Matrix (71,237 Utterances)
Evaluated across Clean studio audio, G.711, AMR-NB, GSM, and Opus codecs:

| Evaluation Channel | Clean Baseline Model EER | Modern Phone Arm EER | Sonara Codec-Augmented EER | Sonara Codec-Wideband (Served) |
| :--- | :---: | :---: | :---: | :---: |
| **Clean Passband** | **4.02%** | 8.12% | 6.38% | **0.48% (in-domain)** |
| **G.711 Telephony** | 32.06% | 14.22% | 4.88% | **5.12%** |
| **AMR Narrowband** | 36.55% | 18.04% | 12.12% | **11.45%** |
| **GSM 06.10** | 23.03% | 12.90% | 6.03% | **6.28%** |

### Cross-Dataset In-the-Wild Generalization (31,779 Utterances)
Completely unseen acoustic environment with zero training overlap:
* **Clean Baseline**: 40.70% EER *(Complete operational collapse)*
* **Modern Phone**: 29.79% EER *(High overfit to narrow presets)*
* **Sonara Codec-Augmented**: 25.44% EER
* **Sonara Codec-Wideband**: **15.44% EER [15.01% – 15.82%]** *(Production Standard)*

### Latency & Telemetry
* **Inference Pipeline Latency**: **~46 ms** per 4.0s analysis window on NVIDIA RTX 4070 SUPER.
* **VRAM Footprint**: **2.21 GB** total (Wav2Vec2-XLS-R backbone + AASIST GNN + VAD).
* **Test Suite Verification**: **427 unit and integration tests passing** with zero mock dependencies.

---

## 10. Ethical Guardrails & Privacy Architecture

### The "Never Autonomous Rejection" Rule
In high-stakes banking and emergency telephony, **false rejections carry severe human costs**:
* Locking an elderly customer out of their life savings due to rural line noise.
* Rejecting an authentic caller in distress due to a non-standard regional accent.
* Terminating an urgent wire transfer over a low-bitrate cell tower handoff.

**Sonara's Cardinal Principle:**
> **Sonara issues attested advisory recommendations. It NEVER autonomously drops calls or blocks transactions.**

High-risk scores elevate the requirement for multi-factor or human-supervised verification, providing an operator with actionable forensic evidence while preserving the ability to approve authentic transactions.

### Zero Raw Audio Retention Guarantee
* Audio streams are resampled and decoded in volatile RAM only.
* Raw PCM waveforms are permanently discarded as soon as the 4.0s analysis window finishes.
* The persistent audit database (`calls.db`) stores only mathematical feature vectors, calibration probabilities, and attestation timestamps.

---

## 11. Future Roadmap & Planned Implementations

1. **Wideband Opus Retraining**: Further optimize calibration against dynamic-bitrate Opus (6 kbps – 24 kbps) typical of modern mobile browser WebRTC calls.
2. **Multi-Speaker Diarization Fusion**: Integrate real-time diarization to isolate caller audio from background call center chatter or cross-talk.
3. **On-Device Mobile SDK**: Export AASIST head to CoreML (iOS) and TFLite (Android) for on-device call interception before cellular transmission.
4. **SIP Trunk PBX Connector**: Pre-built Docker container interfacing directly with Asterisk, FreeSWITCH, and Twilio Voice Webhooks via SIP audio forking.
5. **Real-Time Synthetic Watermark Detector**: Direct compatibility with emerging C2PA and SynthID audio watermarking standards.
6. **Enterprise SIEM Connectors**: Real-time Kafka / Splunk / Datadog streaming audit connectors for enterprise fraud monitoring hubs.

---

## 13. Cloud LPU Acceleration, OOB Verification & 1930 Cybercrime Dossier

### 13.1 Groq LPU Hardware Acceleration Engine
- **ASR Pipeline (`whisper-large-v3-turbo`)**: Sub-second speech-to-text (~150ms latency) handling mixed Hindi/English/Hinglish telephony speech with 400 RPM developer-tier throughput.
- **Semantic Scam Reasoning (`llama-3.3-70b-versatile`)**: 280 tokens/sec, 131k context window, JSON mode evaluating Indian fraud playbooks (Digital Arrest, Fake KYC, Customs, OTP extortion) in ~300ms.
- **Resilient Fallback Ladder**: Built-in circuit breaker monitoring HTTP 429 rate limits with 30s cooldown. Seamless failover to `llama-3.1-8b-instant`, local `faster-whisper`, and deterministic offline Indian playbooks.

### 13.2 Out-of-Band (OOB) Identity Challenge Verification
- **Dual Gateway Strategy**: Live carrier dispatch via Twilio Verify / SMS alongside an in-memory ₹0 Simulated Gateway for zero-credit offline demonstrations.
- **Cryptographic Security**: 6-digit cryptographic token (`secrets.randbelow(1_000_000)`), 180s TTL, single-use burn upon verification to defeat replay attacks.
- **Human-in-the-Loop Posture**: Dispatched strictly via operator intervention to prevent automated SMS flood attacks.

### 13.3 1930 Cybercrime Dossier & AI Police FIR Brief
- **Statutory Certification**: Complies with **Section 65B Indian Evidence Act / Section 63 Bharatiya Sakshya Adhiniyam (BSA) 2023**.
- **AI Legal Complaint Narrative**: Automated police complaint statement mapping offences to Bharatiya Nyaya Sanhita (BNS 2023) Sections 318(4), 319, and IT Act Sections 66C, 66D.
- **Forensic Seal**: Deterministic SHA-256 digital signature mathematically binding acoustic scores, PII-redacted linguistic spans, and intervention logs.
- **Isolated A4 Print Engine**: Standalone print engine preventing navbar bleeding, with direct HTML export.

---

## 14. AI System Prompt Context

> **Instructions for AI Assistants Reading This Document:**
> When asked to reason about, write code for, debug, or extend **Sonara**:
> 1. **Project Identity**: The project name is **Sonara** (formerly Kavach). Never use the legacy name in responses or new code.
> 2. **Architecture Focus**: Remember that Sonara uses **three signals**: S1 (Acoustic Artifacts via XLS-R + AASIST), S2 (Live Challenge-Response), and S3 (Semantic Intent via Whisper + LLM), augmented with Groq LPU acceleration and OOB verification.
> 3. **The Telephony Constraint**: Always consider codec degradation (8 kHz, G.711, AMR, Opus). Never assume studio 48 kHz uncompressed audio.
> 4. **Ethical Stance**: Adhere strictly to the non-rejection guardrail—Sonara recommends verification to human operators; it never autonomously rejects callers.
> 5. **Design System**: Frontend code must strictly match Apple Design Language tokens (frosted glass, dark canvas `#000000`, light `#F5F5F7`, SF Pro fonts, hairline borders).

