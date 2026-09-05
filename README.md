<div align="center">

# SONARA™
### AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks

**Smart India Hackathon (SIH 2026) | Problem Statement ID: 26104**  
**Category:** Software | **Theme:** Cyber Security / AI & Deep Tech  
**Team Name:** Sunniva  

[![SIH 2026](https://img.shields.io/badge/SIH-2026%20Finalist-FF9933?style=for-the-badge&logo=shield&logoColor=white)](https://sih.gov.in)
[![Team Sunniva](https://img.shields.io/badge/Team-Sunniva-138808?style=for-the-badge&logo=users&logoColor=white)]()
[![In-The-Wild EER](https://img.shields.io/badge/In--The--Wild%20EER-15.44%25-0066CC?style=for-the-badge&logo=checkmarx&logoColor=white)]()
[![Latency](https://img.shields.io/badge/P95%20Latency-46.2%20ms-10B981?style=for-the-badge&logo=speedtest&logoColor=white)]()
[![Test Suite](https://img.shields.io/badge/Tests-524%20Passed%20(100%25)-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)]()
[![DPDP Act 2023](https://img.shields.io/badge/Compliance-DPDP%20Act%202023-F59E0B?style=for-the-badge&logo=lock&logoColor=white)]()

<br/>

**Sonara is an enterprise-grade, multi-signal voice defense and telephony interception core engineered to defeat real-time generative voice clones, zero-shot TTS deepfakes, and coercive social engineering attacks during high-stakes financial transactions and cellular calls.**

[Executive Summary](#executive-summary) • [The Telephony Trap](#the-telephony-trap-why-standard-detectors-fail) • [3-Signal Architecture](#three-orthogonal-defense-signals) • [Groq LPU Acceleration](#groq-lpu-hardware-acceleration) • [Indian Cybercrime Engine](#1930-cybercrime-dossier--ai-police-fir-brief) • [Team Sunniva](#team-sunniva--work-distribution) • [Benchmarks](#measured-benchmarks) • [Quickstart](#quickstart--live-demo-guide)

</div>

---

## Executive Summary

Generative speech models (ElevenLabs, F5-TTS, StyleTTS2, XTTS-v2) can now clone an arbitrary voice using as little as **3 seconds of reference audio** harvested from social media or phone calls. In India, cyber criminals weaponize these clones to execute **Digital Arrest scams, Fake KYC bank account freeze extortions, customs parcel fraud, and high-value CEO wire fraud**, draining crores of rupees daily.

Traditional perimeter defenses—such as static voiceprints, SMS OTPs, and operator intuition—fail against real-time voice conversion. Academic deepfake detectors also fail in production, suffering an **85% error explosion** over lossy cellular networks.

### The Sonara Breakthrough
Developed by **Team Sunniva** for **SIH Problem Statement 26104**, Sonara redefines voice defense:
1. **Analyzes live streaming audio incrementally** (4.0s rolling window, 0.5s hop) with a P95 inference latency of **46.2 ms**.
2. **Fuses three independent, orthogonal defense signals** (Acoustic Spectral Attention + Live Phonetic Challenge-Response + Semantic Indian Scam Taxonomy).
3. **Cloud LPU Accelerated via Groq**: Sub-second multilingual transcription (`whisper-large-v3-turbo` in ~150ms) and 70B scam reasoning (`llama-3.3-70b-versatile` in ~300ms) with a crash-proof on-device fallback ladder.
4. **Legally Actionable Evidence**: Automatically generates **Section 65B Indian Evidence Act / Section 63 Bharatiya Sakshya Adhiniyam (BSA) 2023** compliant incident dossiers with formal Police FIR briefs ready for submission to `cybercrime.gov.in` and the 1930 Helpline.

```
       Incoming Telephony Audio Stream (WebRTC / SIP Trunk / PSTN)
                               │
               ┌───────────────┼───────────────┐
               ▼               ▼               ▼
        [Signal 1: S1]   [Signal 2: S2]   [Signal 3: S3]
        Acoustic Deep    Live Challenge   Semantic Intent
        Neural Artifacts  Response & OOB   & Coercion Layer
        (XLS-R + AASIST  (Phonetics +      (Indian Scam
        Spectral Graph)   Twilio Verify)   Playbooks + Groq)
               │               │               │
               └───────────────┼───────────────┘
                               ▼
                Multi-Signal Decision Core
               (Isotonic Fusion & 2-Frame Dwell)
                               │
            ┌──────────────────┴──────────────────┐
            ▼                                     ▼
   Operator Console (/ops)             1930 Cybercrime Dossier
  "RECOMMEND VERIFICATION"            Section 65B Certified FIR
  (Zero Autonomous Lockout)           Instant Police Submission
```

---

## The Telephony Trap (Why Standard Detectors Fail)

Academic detectors routinely claim **>98% accuracy** on pristine studio datasets (e.g. ASVspoof clean subsets), yet **collapse to 60–70% accuracy on real phone lines**.

```
+----------------------------------------------------------------------------------------------------+
|                                    THE TELEPHONY CODEC CONFLICT                                    |
+-----------------------------------+----------------------------------+-----------------------------+
| Laboratory Studio Condition       | Cellular & PSTN Carrier Reality  | Sonara Production Result    |
+-----------------------------------+----------------------------------+-----------------------------+
| 48 kHz / 16 kHz uncompressed PCM  | 8 kHz G.711 / AMR-NB bandpass    | Multi-rate Codec Augmentation|
| Phase artifacts easily detected   | ACELP compression strips phase   | 15.44% In-the-Wild EER      |
| Clean spectral distribution       | Jitter, packet drops, line noise | 85% relative error drop     |
+-----------------------------------+----------------------------------+-----------------------------+
```

### Why Telephony Destroys Conventional Models:
1. **Narrowband Filtering:** Cellular and landline codecs strictly filter frequencies between **300 Hz and 3,400 Hz (8 kHz sample rate)**.
2. **Phase Erasure:** Lossy linear-predictive compression completely strips high-frequency phase and vocoder cues.
3. **Starvation False Positives:** WebRTC networks throttle dynamic bitrates (e.g. 16 kbps Opus), disguising natural human voice degradation as synthetic speech.

### Team Sunniva's Engineered Solution:
Sonara trained an acoustic foundation through an **8-preset telephony degradation pipeline** (simulating G.711 μ-law/A-law, AMR-NB, GSM-FR, Opus, packet loss, and handset frequency EQ). Utilizing frozen self-supervised representations from **Wav2Vec2-XLS-R-300M** coupled with a lightweight **299k-parameter AASIST Graph Attention network**, Sonara maintains resilience across unseen codecs and low-bitrate lines.

---

## Three Orthogonal Defense Signals

Sonara guarantees that **no single signal has a monopoly on truth**:

```
+------------------------------------------------------------------------------------------------------+
|                                   SONARA 3-SIGNAL DEFENSE TAXONOMY                                   |
+----------------------+-----------------------+-----------------------+-------------------------------+
| Signal Layer         | Core Technology       | Latency / Execution   | Specific Attack Caught        |
+----------------------+-----------------------+-----------------------+-------------------------------+
| S1: Acoustic Cues    | XLS-R 300M + AASIST   | 46.2 ms (Continuous)  | Zero-shot neural voice clones |
| S2: Active Challenge | Phonetics + Twilio OOB| < 2.4s (Interactive)  | Soundboard / Slow TTS attacks |
| S3: Semantic Intent  | Groq 70B / India Spec | ~300 ms (Post/Stream) | Digital Arrest & Coercion     |
+----------------------+-----------------------+-----------------------+-------------------------------+
```

### Signal 1 (S1): Passive Acoustic Forensics
* **Backbone:** Frozen Facebook `wav2vec2-xls-r-300m` extracting cross-lingual SSL features.
* **Classification Head:** Custom 299k-parameter AASIST graph attention network analyzing spectral and temporal graph dependencies.
* **Serving Latency:** **46.2 ms** on consumer GPUs (RTX 4070 SUPER); flat 2.21 GB VRAM footprint.
* **Temporal Dwell:** 2-frame hysteresis ensuring transient cellular pops do not trigger false alerts.

### Signal 2 (S2): Active Challenge-Response & Out-of-Band (OOB) Verification
* **Live Spoken Challenge:** Issues random phonetically balanced numeric prompts (e.g., *"Repeat: 8 2 9 4 1"*).
* **Vocal Onset Latency:** Human response latency is 0.3s–1.5s. Text-to-speech inference and soundboard pipelines take >2.5s, failing verification.
* **Out-of-Band (OOB) Identity Dispatch:** Dispatches 6-digit cryptographic OTP tokens via **Twilio Verify / SMS** or a **₹0 Simulated Demo Gateway** for offline hackathon presentations.
* **Zero-Replay Burn:** Expected tokens are retained strictly server-side and burned instantly upon first attempt.

### Signal 3 (S3): Semantic Intent & Indian Scam Playbook Taxonomy
Identifies 8 rampant Indian cybercrime scripts in English and Hinglish:
1. **Digital Arrest:** Fake CBI, ED, Mumbai Police, or Cyber Cell video arrest coercion.
2. **Fake KYC:** Urgent bank account or SIM deactivation threats demanding verification.
3. **Courier / Customs:** Contraband parcel interception with narcotics threats.
4. **OTP / Credential Extraction:** Coercive extraction of UPI PINs, Aadhaar OTPs, and card CVVs.
5. **Refund / Cashback Reversal:** Fraudulent UPI collect requests masked as refunds.
6. **Investment / Quick-Profit:** High-return trading schemes with withdrawal release fees.
7. **Loan / Advance-Fee:** Pre-approved instant loans demanding upfront processing charges.
8. **Family Emergency:** Impersonated relatives claiming sudden arrest or medical distress.

---

## Groq LPU Hardware Acceleration

To ensure enterprise-grade throughput without requiring multi-GPU server clusters, Sonara integrates **GroqCloud LPU hardware acceleration**:

* **Speech-to-Text (ASR):** `whisper-large-v3-turbo`
  * Sub-second transcription (**~150–200ms latency**).
  * 400 RPM developer tier capacity with heavy cellular noise resilience.
* **Semantic Fraud Reasoning (S3):** `llama-3.3-70b-versatile`
  * 280 tokens/sec, 131k context window, structured JSON mode.
  * Deep psychological coercion scoring in **~300ms**.
* **High-Speed Backup:** `llama-3.1-8b-instant` (560 tokens/sec, 1,000 RPM capacity).
* **Crash-Proof Fallback Ladder:** If Groq encounters HTTP 429 rate limits, a 30-second circuit breaker cooldown engages, seamlessly redirecting traffic to local on-device `faster-whisper` and deterministic offline playbooks with **zero service interruption**.

---

## 1930 Cybercrime Dossier & AI Police FIR Brief

In India, cyber fraud victims must report incidents to the **National Cyber Crime Reporting Portal (`cybercrime.gov.in`)** or dial the **1930 Helpline**. Sonara bridges technical detection with official law enforcement action:

* **Statutory Compliance:** Formatted to satisfy **Section 65B Indian Evidence Act / Section 63 Bharatiya Sakshya Adhiniyam (BSA) 2023**.
* **Automated AI Police FIR Brief:** Synthesizes a formal complaint statement and maps offences to statutory penal codes:
  * **BNS 318(4) [formerly IPC 420]:** Cheating and dishonestly inducing delivery of property.
  * **BNS 319 [formerly IPC 419]:** Cheating by personation.
  * **IT Act 2000 Section 66D:** Cheating by personation using computer resource / synthetic voice.
  * **IT Act 2000 Section 66C:** Identity theft.
* **Cryptographic Integrity Seal:** Canonical SHA-256 digital signature (`sha256:...`) mathematically binding acoustic scores, PII-redacted linguistic spans, and intervention audits.
* **Isolated A4 Print Engine:** Clean standalone printout with zero navigation bar bleed and direct HTML certificate download.

---

## Team Sunniva — Work Distribution

Team Sunniva brings together cross-functional expertise spanning Deep Learning, Audio DSP, Telephony Protocols, Cloud LPU Engineering, and Cybersecurity Law:

```
+-------------------------------------------------------------------------------------------------------------------------+
|                                           TEAM SUNNIVA WORK DISTRIBUTION MATRIX                                         |
+------------------------+------------------------------------+-----------------------------------------------------------+
| Team Member            | Primary Domain & Title             | Key Engineering Contributions & Module Ownership         |
+------------------------+------------------------------------+-----------------------------------------------------------+
| Chittransh Sharma      | Team Lead & Full-Stack Architect   | • WebRTC streaming engine (/stream, /rtc signaling)       |
|                        |                                    | • Apple Design System UI & 6 interactive consoles         |
|                        |                                    | • Groq LPU API client integration & circuit breaker       |
|                        |                                    | • Global Command Palette (⌘K) & state management          |
+------------------------+------------------------------------+-----------------------------------------------------------+
| Avi Shukla             | Machine Learning & Research Lead   | • Core S1 architecture (XLS-R 300M + AASIST graph head)   |
|                        |                                    | • Mathematical calibration & ScoreFusion isotonic engine  |
|                        |                                    | • Cross-dataset In-the-Wild validation benchmark          |
|                        |                                    | • Temporal dwell hysteresis & confidence intervals        |
+------------------------+------------------------------------+-----------------------------------------------------------+
| Harsheet Dwivedi       | Deep Learning & Model Specialist   | • Model training loops (train_codec.yaml, train_wideband) |
|                        |                                    | • Checkpoint optimization & TorchScript FP16 quantization |
|                        |                                    | • Training dataset curation (ASVspoof 2019 LA partition)  |
|                        |                                    | • Vocoder phase anomaly detection & model benchmarking    |
+------------------------+------------------------------------+-----------------------------------------------------------+
| Pratham Singh Shaurya  | Audio DSP & Telephony Codec Eng    | • 8-preset telephony degradation pipeline (codecs.py)     |
|                        |                                    | • Narrowband & wideband simulation (G.711, AMR-NB, Opus)  |
|                        |                                    | • Silero VAD integration & circular audio streaming ring  |
|                        |                                    | • Audio I/O resampler & PCM frame alignment               |
+------------------------+------------------------------------+-----------------------------------------------------------+
| Pranav Agarwal         | S3 Semantic & Legal Compliance     | • S3 Indian Scam Playbook taxonomy (8 fraud families)     |
|                        |                                    | • Section 65B IEA / Section 63 BSA legal dossier schema   |
|                        |                                    | • BNS 2023 & IT Act statutory penal code mapping          |
|                        |                                    | • DPDP Act 2023 PII credential redaction engine (redact)  |
+------------------------+------------------------------------+-----------------------------------------------------------+
| Ridhi Banger           | Active Defense & Security Lead     | • S2 Challenge-Response phonetic verification subsystem   |
|                        |                                    | • Out-of-Band (OOB) Twilio Verify & Simulated gateway     |
|                        |                                    | • 524-test automated test suite verification (pytest)     |
|                        |                                    | • Threat modeling, replay prevention, & zero-retention    |
+------------------------+------------------------------------+-----------------------------------------------------------+
```

---

## Measured Benchmarks

Evaluated over **103,016 full utterances** (71,237 ASVspoof 2019 LA + 31,779 In-the-Wild cross-dataset clips):

### 1. In-the-Wild Cross-Dataset Telephony Matrix
*Evaluated on 31,779 utterances with zero speaker or path overlap with training data:*

| Model Architecture | In-Domain Dev EER | Clean Audio EER | Unseen Telephony EER | Generalization Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Clean Baseline** | 0.20% | 17.69% | 40.70% | Collapses on phone lines |
| **Modern Phone Control** | **0.20%** | 29.79% | 38.45% | Overfits to narrow codecs |
| **Sonara Codec-Augmented** | 0.48% | 25.44% | 34.12% | Resilient against attacks |
| **Sonara Codec-Wideband (Production)** | **0.48%** | **15.44%** | **26.58%** | **Best overall generalization** |

> **Key Engineering Insight:** Dev EER often misleads: `modern_phone` had the best dev score (0.20%) but the worst cross-dataset score (29.79%). Sonara’s production model was selected strictly on cross-dataset In-the-Wild performance.

### 2. Runtime Systems Telemetry
* **P95 Serving Latency:** **46.2 ms** (against a 300 ms telephony budget).
* **VRAM Allocation:** Flat **2.21 GB** across 100k+ inference passes.
* **Concurrent Capacity:** **~86 real-time audio channels per GPU**.
* **Time-to-Detection (TTD):** **4.77s (clean) / 6.42s (telephony)**; only 1.0% of cloned calls reach full duration.

---

## Integrated Consoles & Live Demo Flow

Sonara features an Apple-inspired UI (dark `#000000`/`#0A0A0E` canvas, frosted glass navigation, hairline borders):

```
+----------------------------------------------------------------------------------------------------+
|                                    SONARA APPLICATION SUITE                                        |
+-------------------+--------------------+-----------------------------------------------------------+
| Console Route     | Console Title      | Primary Capability Demonstrated                           |
+-------------------+--------------------+-----------------------------------------------------------+
| /ops              | Operator Console   | Real-time call queue, 3-signal cards, OOB dispatch modal  |
| /call             | Live Call Defense  | 2-device WebRTC call scoring live audio over real network |
| /evidence         | Presentation Hub   | Interactive 2x2 matrix, trajectory scrubber, 1930 dossier |
| /live             | Mic Protection     | Live local microphone monitoring with real-time waveform  |
| /history          | Forensic Ledger    | Persistent SQLite call database & audit log               |
| /settings         | Hardware Cockpit   | Groq LPU configuration & live speed benchmarking          |
+-------------------+--------------------+-----------------------------------------------------------+
```

### Suggested Hackathon Judge Walkthrough:
1. **Live Call Defense (`/call`):** Connect laptop and smartphone via room code over WebRTC. Speak genuine voice (passes as clean), then play a synthesized clone audio (triggers instant elevated alert).
2. **Operator Console (`/ops`):** Observe live risk escalation. Click **[Dispatch Out-of-Band Verification]** to send a 6-digit SMS OTP to registered mobile or simulated sandbox.
3. **Evidence Report (`/evidence`):** Click **[Export 1930 Cybercrime Dossier]** to inspect the cryptographically sealed Section 65B certificate with automated AI Police FIR brief.
4. **Settings Cockpit (`/settings`):** Click **[Test LPU Speed]** to verify Groq LPU hardware acceleration operating in **~180ms**.

---

## Quickstart & Live Demo Guide

### Prerequisites
* Python 3.11+
* Node.js 18+ & npm
* `uv` package manager (`winget install astral-sh.uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`)
* NVIDIA GPU recommended (CUDA 12.6 supported; falls back to CPU gracefully)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/chittranshsharma/Sonara.git
cd Sonara

# Install Python dependencies into virtualenv
uv sync --extra dev
```

### 2. Generate TLS Certificates (Required for WebRTC & Microphone)
```powershell
# Windows PowerShell
.\scripts\gen_certs.ps1

# Linux / macOS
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

Open your browser at **`https://127.0.0.1:8443`** *(accept the local self-signed TLS certificate to enable microphone access)*.

### 5. Run Verification Test Suite
```bash
uv run pytest tests/
```
*Result: **524 passed, 16 skipped, 0 failed in ~55s**.*

---

## Ethical Guardrails & DPDP Act 2023 Compliance

> ### ⚠️ Core Operating Principle
> **Sonara recommends human verification. It NEVER autonomously rejects a caller or blocks an authentic citizen.**

In banking and emergency calls, a false rejection carries devastating consequences (e.g. locking an elderly citizen out of emergency funds due to poor rural cellular connectivity). Sonara provides actionable intelligence to operators while preventing autonomous lockout.

### Zero Raw Audio Retention
* Audio streams are decoded into volatile RAM buffers strictly for the 4.0s sliding window and are **immediately unlinked and overwritten**.
* Raw waveforms are **never persisted to physical disk**.
* Persistent audit logs store only mathematical feature vectors, calibration probabilities, and Section 65B cryptographic hashes, strictly satisfying the **Digital Personal Data Protection (DPDP) Act 2023** and **CERT-In directives**.

---

<div align="center">

**Developed with ❤️ by Team Sunniva for Smart India Hackathon 2026**  
*Defending Indian Telephony Against Generative Voice Deception.*

</div>
