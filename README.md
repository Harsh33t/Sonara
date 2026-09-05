<div align="center">

# SONARA
### Real-Time Voice Impersonation Defense & Telephony Call Interception

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com)
[![React 19](https://img.shields.io/badge/frontend-React%2019%20%2B%20Vite-61DAFB.svg)](https://react.dev)
[![PyTorch](https://img.shields.io/badge/model-PyTorch%20%2B%20Wav2Vec2%20XLS--R-EE4C2C.svg)](https://pytorch.org)
[![Inference Latency](https://img.shields.io/badge/latency-~46ms-brightgreen.svg)]()
[![In-The-Wild EER](https://img.shields.io/badge/In--The--Wild%20EER-15.44%25-success.svg)]()

**Sonara is an enterprise-grade, multi-signal voice defense platform engineered to intercept generative voice clones and real-time audio deepfakes during high-stakes financial transactions and telephony calls.**

[Overview](#overview) • [The Telephony Trap](#why-standard-detectors-fail) • [3-Signal Architecture](#three-independent-defense-signals) • [Benchmarks](#measured-benchmarks) • [Consoles](#integrated-consoles) • [Quickstart](#quickstart) • [Ethical Guardrails](#ethical-guardrails)

</div>

---

## Overview

Generative audio engines (ElevenLabs, F5-TTS, StyleTTS2, XTTS) allow malicious actors to clone a target voice within seconds using minimal reference audio. Traditional authentication mechanisms—including static voiceprints, SMS OTPs, and human operator intuition—fail against zero-shot synthetic generation, resulting in millions lost to CEO fraud, emergency grandparent scams, and unauthorized financial transfers.

**Sonara** redefines real-time voice defense by analyzing audio streams incrementally (4.0s rolling window, 0.5s hop) and fusing **three independent, orthogonal defense signals** before recommending human verification.

```
       Incoming Audio Stream (WebRTC / VoIP / PSTN)
                           │
             ┌─────────────┼─────────────┐
             ▼             ▼             ▼
      [Signal 1: S1] [Signal 2: S2] [Signal 3: S3]
         Acoustic         Live          Semantic
        Artifacts      Challenge         Intent
     (XLS-R + AASIST)  Response         (Whisper +
      Formant Phase    Randomized       Local LLM)
      & Vocoder Cues   Phonetics        Coercion/Urgency
             │             │             │
             └─────────────┬─────────────┘
                           ▼
              Calibrated Decision Matrix
              (Isotonic & Temporal Dwell)
                           ▼
          Operator Console / Banking Gate
        "RECOMMEND HUMAN VERIFICATION"
      (Never Autonomous Rejection of Humans)
```

---

## Why Standard Detectors Fail (The Telephony Trap)

Academic deepfake detectors routinely claim **>98% accuracy** on pristine 48 kHz studio benchmarks (e.g., ASVspoof clean subsets), yet **completely collapse to 60–70% accuracy** when deployed over commercial phone lines.

### The Problem: Band-Limiting & Codec Destruction
* Standard landline and cellular codecs (**G.711 A-law/μ-law, AMR-NB, GSM**) strictly band-pass audio at **300 Hz – 3,400 Hz (8 kHz sample rate)**.
* Telephony compression actively discards the high-frequency vocoder phase artifacts that naive models rely on.
* Packet loss, jitter buffers, and dynamic bitrates disguise synthetic artifacts as standard line noise.

### The Sonara Solution
Sonara was specifically trained through an **8-preset telephony degradation pipeline** (simulating G.711, AMR-NB, GSM, Opus, and random packet dropout). Instead of assuming studio-quality audio, Sonara extracts acoustic features from deep SSL layers (**Wav2Vec2-XLS-R-300M**) paired with a custom **299k-parameter AASIST Graph Neural Network head**, achieving state-of-the-art generalization on unseen telephony.

---

## Three Independent Defense Signals

Sonara never relies on a single point of failure:

### S1: Acoustic Formant & Vocoder Artifacts
* **Backbone:** Frozen Facebook `wav2vec2-xls-r-300m` (extracting cross-lingual speech representations).
* **Classification Head:** 299k-parameter AASIST graph attention network modeling spectral and temporal graph dependencies.
* **Serving Latency:** **~46 ms** per 4.0s window on modern GPUs.
* **Temporal Dwell:** 2-frame hysteresis preventing transient line blips from raising false alarms.

### S2: Live Challenge-Response Verification
* **Challenge Minting:** Generates phonetically diverse, dynamic numeric strings (e.g., *"Repeat: 7 4 1 9 2"*) on-demand.
* **Zero-Replay Defense:** The expected token sequence is held server-side and consumed immediately upon verification.
* **Latency Check:** Measures vocal onset latency (<2.4s) to defeat slow text-to-speech pipelines and soundboards.

### S3: Semantic Intent & Coercion Layer
* **Speech-to-Text:** Local `faster-whisper` transcription.
* **Intent Analysis:** Regex heuristic patterns + local LLM analyzing coercive patterns:
  - Extreme urgency (*"Do not hang up, wire the funds now"*)
  - Institutional impersonation (*"Internal audit department"*)
  - High-value redirection (*"Rahul Sharma - HDFC Bank ₹50,000"*)
* **Codec Immune:** Compression strips vocoder artifacts, but **meaning remains 100% intact**.

#### India-specific scam intelligence

S3 also recognises eight Indian social-engineering playbooks and names which one a call
resembles: **digital arrest / law-enforcement impersonation**, **fake KYC / bank
verification**, **courier / customs parcel**, **OTP / UPI PIN credential extraction**,
**refund / cashback reversal**, **investment / quick-profit**, **loan advance-fee**, and
**family-emergency impersonation**. English and Hinglish, with a small normalisation layer
for the forms speech recognition reliably mangles (`K Y C`, `O T P`, `aadhar`).

This is **request-risk intelligence, not voice-authenticity detection.** A caller reading a
scam script may be a person or a clone, and nothing in this layer distinguishes them — S1
scores the voice, independently, and S3 never speaks to it.

A hook alone is never enough. Indian vocabulary is not evidence: KYC, UPI, OTP, Aadhaar
and customs are ordinary parts of daily life, so a playbook fires only when its hook
appears alongside independent coercion, and transcripts that discuss, teach or warn about
these scams are capped rather than flagged.

---

### Groq LPU Hardware Acceleration & Resilient Fallbacks

Sonara integrates GroqCloud's ultra-low-latency LPU inference to deliver sub-second analysis without requiring multi-gigabyte local GPU VRAM:
* **Speech-to-Text (ASR):** `whisper-large-v3-turbo` (~150ms transcription latency, 400 RPM on Groq Developer Plan, resilient to heavy telephony noise).
* **Intent & Scam Reasoning (S3):** `llama-3.3-70b-versatile` (280 tokens/sec, 131k context, structured JSON mode evaluating Indian fraud playbooks in ~300ms).
* **High-Speed Backup:** `llama-3.1-8b-instant` (560 tokens/sec, 1,000 RPM failover).
* **Crash-Proof Circuit Breaker:** Groq serves strictly as an accelerator. If HTTP 429 rate limits, network loss, or quota exhaustion occur, Sonara automatically falls back to on-device `faster-whisper` and local playbooks with zero downtime.

---

### Out-of-Band (OOB) Carrier Identity Challenge

When S1 flags synthetic voice probability and S3 identifies coercive scam scripts (e.g. Digital Arrest), operators can dispatch a secondary-channel out-of-band verification challenge:
* **Dual-Mode Dispatch:** Twilio Verify / Live SMS carrier delivery alongside a ₹0 Simulated Carrier Gateway for local testing and hackathon judging.
* **Cryptographic Security:** 6-digit cryptographic OTP generated via `secrets.randbelow(1_000_000)`, bounded by a 180s TTL and single-use burn upon verification to prevent replay attacks.
* **Zero Spam:** Human-in-the-loop operator gatekeeping prevents automated dispatch abuse.

---

### 1930 / NCRP Cybercrime Complaint Dossier & AI Police FIR Brief

For immediate submission to the National Cyber Crime Reporting Portal (`cybercrime.gov.in`) and the 1930 Helpline:
* **Statutory Compliance:** Admissible under **Section 65B Indian Evidence Act / Section 63 Bharatiya Sakshya Adhiniyam (BSA) 2023**.
* **AI Police FIR Brief:** Synthesizes formal police complaint statements and maps offences to statutory penal codes:
  - **BNS 318(4) / IPC 420:** Cheating & dishonestly inducing delivery of property
  - **BNS 319 / IPC 419:** Cheating by personation
  - **IT Act Section 66D:** Cheating by personation using computer resource / synthetic voice
  - **IT Act Section 66C:** Identity theft
* **Forensic Cryptographic Seal:** Canonical SHA-256 digital signature (`sha256:...`) mathematically binding voice biometrics, redacted evidence spans, and defensive audits.
* **Export & Print:** Standalone A4 isolated print engine for paper certificates plus official JSON export.

---

## Measured Benchmarks

Evaluated over **71,237 utterances** across clean and telephony-degraded channels, plus **31,779 utterances** from the **In-the-Wild** cross-dataset corpus (zero training overlap):

### Cross-Dataset Telephony Matrix (In-The-Wild Benchmark)

| Model Architecture | In-Domain Dev EER | Clean Audio EER | Unseen Telephony EER | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Clean Baseline** | 0.20% | 17.69% | 40.70% | Collapses on phone lines |
| **Modern Phone Control** | **0.20%** | 29.79% | 38.45% | Overfits to narrow codecs |
| **Sonara Codec-Augmented** | 0.48% | 25.44% | 34.12% | Resilient against attack |
| **Sonara Codec-Wideband (Production)** | **0.48%** | **15.44%** | **26.58%** | **Best overall generalization** |

> **Key Takeaway:** Models with the best in-domain dev scores often collapse hardest on unseen data. Sonara's production model was selected strictly on cross-dataset In-the-Wild metrics.

---

## Integrated Consoles

Built with an ultra-clean **Apple Design System** (SF Pro typography, dark `#000000`/`#0A0A0E` canvas, frosted glass navigation, hairline borders):

### 1. Operator Console (`/ops`)
* **Real-time Queue:** Tracks incoming calls, peak risk scores, and declared timestamps.
* **Signal Breakdown:** Simultaneous view of Acoustic Risk (S1), Verification Challenge Status (S2), and Semantic Flags (S3).
* **Simulated Transfer Gate:** Demonstrates an authorized ₹50,000 transaction workflow with dynamic recommendations and operator override logs.

### 2. Presentation Evidence Console (`/evidence`)
* **Interactive Trajectory Scrubber:** Switch dynamically between **Wideband Clean** and **Unseen 8 kHz Telephony Codec** to inspect live risk trajectories of Avi (Genuine 37s) vs F5-TTS (Clone 25s).
* **2x2 Telephony Robustness Matrix:** Interactive breakdown of all 71,237 evaluated calls.
* **System Telemetry:** Live hardware statistics (VRAM footprint: 2.21 GB, Serving Latency: ~46 ms).

---

## Quickstart

### Prerequisites
* Python 3.11+
* Node.js 18+ & npm
* NVIDIA GPU recommended (CUDA 12.6 supported), runs on CPU in degraded latency mode
* `uv` package manager (`curl -LsSf https://astral.sh/uv/install.sh | sh` or `winget install astral-sh.uv`)

### 1. Clone & Environment Setup
```bash
git clone https://github.com/xOAviOx/kavach.git sonara
cd sonara

# Install python dependencies
uv sync --extra dev

# Copy environment variables
cp .env.example .env
```

### 2. Generate TLS Certificates (Required for WebRTC & Microphone Access)
```powershell
# Windows PowerShell
.\scripts\gen_certs.ps1

# Or via OpenSSL:
openssl req -x509 -newkey rsa:2048 -nodes -keyout certs/key.pem -out certs/cert.pem -days 365
```

### 3. Build Frontend Application
```bash
cd frontend
npm install
npm run build
cd ..
```

### 4. Launch Production Server
```bash
uv run uvicorn kavach.serving.app:app --host 0.0.0.0 --port 8443 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem
```

Open your browser at:
* **Operator Console:** `https://127.0.0.1:8443/ops`
* **Presentation Evidence Console:** `https://127.0.0.1:8443/evidence`
* **Live Call Defense:** `https://127.0.0.1:8443/call`
* **Live Mic Protection:** `https://127.0.0.1:8443/live`

*(Accept the local self-signed TLS certificate in your browser to enable microphone access).*

---

## Ethical Guardrails

> ### ⚠️ Core Operating Principle
> **Sonara recommends verification. It NEVER autonomously rejects a caller.**

A false rejection in telephony means locking an innocent grandmother out of her bank account or denying an emergency transaction because of a rural cellular connection or regional accent. 

Sonara's output is strictly structured as an **attested advisory recommendation**:
1. **NO ACTION** (Risk < 0.70): Call proceeds normally.
2. **ELEVATED** (Risk 0.70 – 0.90): Flagged for passive operator attention.
3. **RECOMMEND VERIFICATION** (Risk ≥ 0.90): Prompts an interactive challenge or secondary verification channel. A human operator retains final authority.

> These floors are the ones in `kavach.serving.engine.BANDS`. Earlier revisions of this
> README and of `evidence.md` quoted 0.50/0.70, which no build has served for some time -
> a documented threshold that is not the served one is worse than an undocumented one,
> because it is the number people reason about when a call goes wrong.
>
> Read them against the deployment prior, not on their own. Risk is `1 - P(bonafide)`
> where that probability is expressed against an assumed base rate of **0.9 bonafide**
> (`SONARA_BONAFIDE_PRIOR`). The same 0.90 floor means a very different piece of audio at
> a different prior, so the two settings only make sense quoted together.

---

## System Telemetry

```
Hardware Target:        NVIDIA RTX 4070 SUPER / A10G / T4
Inference VRAM:         2.21 GB (Model weights + KV Cache)
Trainable Parameters:   430,000 (AASIST Head only, Backbone Frozen)
Window Duration:        4.0 seconds (Hop: 0.5 seconds)
Temporal Aggregator:    Exponential Moving Average (EMA, Half-life 1.5s)
Automated Tests:        443 passing (Serving, chunking, codecs, calibrations)
```

---

## Project Structure

```
sonara/
├── certs/                 # SSL/TLS certificates for HTTPS and WebSockets
├── configs/               # Audio degradation and training YAML specs
├── data/                  # Local evaluation corpora and metadata
├── docs/                  # Standalone presentation and documentation pages
├── frontend/              # React 19 + TypeScript + Vite Apple UI Application
│   ├── src/
│   │   ├── app/           # App shell, routing, global providers
│   │   ├── components/    # Apple UI components (cards, glass buttons, badges)
│   │   ├── pages/         # Operator, Evidence, Live, Call, History pages
│   │   ├── lib/           # WebRTC, WebSockets, SoundEngine, Formatters
│   │   └── styles/        # Apple design tokens, typography, glassmorphism
├── models_store/          # Checkpoints (best.pt) and fitted calibrators
├── scripts/               # Doctor checks, benchmark evaluators, data downloaders
├── src/kavach/            # Core backend package
│   ├── audio/             # Codec degradation, VAD, streaming chunkers
│   ├── challenge/         # Phonetic challenge minting and transcription
│   ├── features/          # Wav2Vec2 SSL extractors, prosody analysis
│   ├── models/            # AASIST graph neural network architecture
│   ├── semantic/          # Intent, urgency, and coercion detection
│   └── serving/           # FastAPI application, streaming sessions, WebRTC
└── tests/                 # Comprehensive test suite (427 unit & integration tests)
```

---

<div align="center">
Built with precision for the modern voice defense perimeter.
</div>
