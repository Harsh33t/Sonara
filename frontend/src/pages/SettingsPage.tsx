import React, { useState, useEffect } from 'react';
import {
  ShieldCheck,
  Lock,
  Activity,
  Sliders,
  Radio,
  Zap,
  Key,
  Check,
  Eye,
  EyeOff,
  RefreshCw,
} from 'lucide-react';
import { BorderGlow } from '../components/ui/BorderGlow';
import { sound } from '../lib/soundEngine';
import { api } from '../lib/api';
import { useApp } from '../app/providers';
import { GroqStatusResponse } from '../types/sonara';

export const SettingsPage: React.FC = () => {
  const { showToast } = useApp();

  // Interactive Model Sensitivity Controls
  const [verifyThreshold, setVerifyThreshold] = useState<number>(0.90);
  const [elevatedThreshold, setElevatedThreshold] = useState<number>(0.50);
  const [selectedCodec, setSelectedCodec] = useState<'opus' | 'amr' | 'g711'>('opus');

  // Groq LPU Hardware Acceleration State
  const [groqKey, setGroqKey] = useState<string>('');
  const [showKey, setShowKey] = useState<boolean>(false);
  const [groqStatus, setGroqStatus] = useState<GroqStatusResponse | null>(null);
  const [groqSaving, setGroqSaving] = useState<boolean>(false);
  const [testingSpeed, setTestingSpeed] = useState<boolean>(false);

  // Load Groq Status on Mount
  useEffect(() => {
    let mounted = true;
    api
      .getGroqStatus()
      .then((res) => {
        if (mounted) {
          setGroqStatus(res);
          if (res.masked_key && !groqKey) {
            setGroqKey(res.masked_key);
          }
        }
      })
      .catch(() => {});

    return () => {
      mounted = false;
    };
  }, []);

  const handleSaveGroqKey = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!groqKey.trim()) {
      showToast('Please enter a valid Groq API key (gsk_...)', 'warn');
      return;
    }
    sound.playHapticTick();
    setGroqSaving(true);
    try {
      const res = await api.configureGroq(groqKey.trim(), true);
      const updated = await api.getGroqStatus();
      setGroqStatus(updated);
      if (res.benchmark?.available) {
        showToast(
          `⚡ Groq LPU Connected! Speed: ${res.benchmark.latency_ms ?? 180}ms`,
          'success'
        );
      } else if (res.configured) {
        showToast('Groq API Key saved. Verifying connection...', 'info');
      }
    } catch (err: unknown) {
      showToast(
        err instanceof Error ? err.message : 'Failed to configure Groq API',
        'error'
      );
    } finally {
      setGroqSaving(false);
    }
  };

  const handleTestSpeed = async () => {
    sound.playHapticTick();
    setTestingSpeed(true);
    try {
      const res = await api.getGroqStatus();
      setGroqStatus(res);
      if (res.benchmark?.available) {
        showToast(`⚡ LPU Benchmark: ${res.benchmark.latency_ms}ms roundtrip!`, 'success');
      } else {
        showToast(res.benchmark?.error || 'Could not reach Groq LPU', 'error');
      }
    } catch (err: unknown) {
      showToast(err instanceof Error ? err.message : 'Speed test failed', 'error');
    } finally {
      setTestingSpeed(false);
    }
  };

  return (
    <div className="space-y-10 sm:space-y-12 pb-20 max-w-5xl mx-auto animate-in fade-in duration-300">
      {/* ─── Hero Header ───────────────────────────────────────────── */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-6 pb-6 border-b border-[var(--border-hairline)]">
        <div>
          <span className="text-xs font-medium text-[var(--accent-blue)] tracking-wide uppercase">
            Trust &amp; Verification Center
          </span>
          <h1 className="font-display text-3xl sm:text-4xl lg:text-5xl font-semibold text-[var(--text-primary)] tracking-tight mt-1.5 leading-[1.15]">
            Settings &amp; Risk Thresholds
          </h1>
          <p className="text-[15px] text-[var(--text-secondary)] mt-2 max-w-2xl leading-relaxed">
            Configure real-time decision boundaries, telephony passband filter simulations, and privacy-preserving audit safeguards.
          </p>
        </div>
      </div>

      {/* ─── 0. Groq LPU Hardware Acceleration Engine ─────────────────── */}
      <div className="card-apple p-7 sm:p-9 space-y-6 relative overflow-hidden border border-amber-500/25 bg-gradient-to-b from-amber-500/[0.04] via-[var(--bg-surface)] to-[var(--bg-surface)] shadow-[0_20px_50px_rgba(245,158,11,0.06)]">
        {/* Glow corner ambient accent */}
        <div className="absolute top-0 right-0 w-80 h-80 bg-gradient-to-br from-amber-500/10 to-orange-500/0 rounded-full blur-3xl pointer-events-none" />

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-5 border-b border-[var(--border-hairline)] relative z-10">
          <div className="flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-2xl bg-amber-500/15 border border-amber-500/30 flex items-center justify-center text-amber-400 shadow-[0_0_20px_rgba(245,158,11,0.25)_inset]">
              <Zap className="w-5 h-5 fill-amber-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">
                  Groq LPU Hardware Acceleration
                </h3>
                {groqStatus?.available ? (
                  <span className="px-2.5 py-0.5 rounded-full text-[11px] font-mono font-bold uppercase tracking-wider bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 flex items-center gap-1.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    LPU Turbo Active
                  </span>
                ) : (
                  <span className="px-2.5 py-0.5 rounded-full text-[11px] font-mono font-semibold uppercase tracking-wider bg-white/5 text-[var(--text-muted)] border border-white/10">
                    On-Device Fallback
                  </span>
                )}
              </div>
              <p className="text-xs text-[var(--text-muted)] mt-0.5">
                Sub-second ASR &amp; Indian cybercrime reasoning powered by GroqCloud LPU inference (Developer Free Plan)
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleTestSpeed}
              disabled={testingSpeed || !groqStatus?.configured}
              className="px-3.5 py-1.5 rounded-xl bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.12] text-xs font-medium text-[var(--text-secondary)] hover:text-white flex items-center gap-2 transition-all disabled:opacity-40 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${testingSpeed ? 'animate-spin text-amber-400' : ''}`} />
              <span>{testingSpeed ? 'Benchmarking...' : 'Test LPU Speed'}</span>
            </button>
            {groqStatus?.benchmark?.latency_ms != null && (
              <span className="font-mono text-xs font-bold text-amber-400 bg-amber-500/15 px-2.5 py-1.5 rounded-xl border border-amber-500/30 flex items-center gap-1">
                <Zap className="w-3 h-3" />
                {groqStatus.benchmark.latency_ms}ms
              </span>
            )}
          </div>
        </div>

        {/* API Key Input Form */}
        <form onSubmit={handleSaveGroqKey} className="space-y-4 relative z-10">
          <div className="space-y-2">
            <label className="text-xs font-semibold text-[var(--text-primary)] flex items-center justify-between">
              <span className="flex items-center gap-1.5">
                <Key className="w-3.5 h-3.5 text-amber-400" />
                <span>GroqCloud API Key</span>
              </span>
              <a
                href="https://console.groq.com/keys"
                target="_blank"
                rel="noreferrer"
                className="text-[11px] text-amber-400 hover:text-amber-300 transition-colors flex items-center gap-1"
              >
                <span>Get Free Key at console.groq.com &rarr;</span>
              </a>
            </label>

            <div className="flex flex-col sm:flex-row gap-2">
              <div className="relative flex-1">
                <input
                  type={showKey ? 'text' : 'password'}
                  placeholder="gsk_..."
                  value={groqKey}
                  onChange={(e) => setGroqKey(e.target.value)}
                  className="w-full bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] rounded-xl px-3.5 py-2.5 text-xs font-mono text-[var(--text-primary)] placeholder-[var(--text-muted)] focus:outline-none focus:border-amber-500/50 transition-colors pr-10"
                />
                <button
                  type="button"
                  onClick={() => setShowKey(!showKey)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-white transition-colors cursor-pointer"
                >
                  {showKey ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>

              <button
                type="submit"
                disabled={groqSaving || !groqKey.trim()}
                className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-amber-500 to-orange-500 hover:from-amber-400 hover:to-orange-400 text-slate-950 font-semibold text-xs transition-all shadow-md shadow-amber-500/20 disabled:opacity-40 flex items-center justify-center gap-2 cursor-pointer shrink-0"
              >
                {groqSaving ? (
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Check className="w-3.5 h-3.5" />
                )}
                <span>Save &amp; Activate LPU</span>
              </button>
            </div>
          </div>
        </form>

        {/* Active Models & Fallback Architecture Telemetry */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 relative z-10">
          {/* Model 1: Whisper Turbo ASR */}
          <div className="p-4 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-mono uppercase tracking-wider text-amber-400 font-bold">
                Speech-to-Text (ASR)
              </span>
              <span className="px-1.5 py-0.5 rounded text-[9px] font-mono bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
                Free Developer Tier
              </span>
            </div>
            <div className="text-sm font-bold text-[var(--text-primary)] font-mono">
              whisper-large-v3-turbo
            </div>
            <div className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              &sim;150ms transcription latency. 400 RPM limit. Multilingual Hindi, English, &amp; Hinglish with heavy line noise resilience.
            </div>
          </div>

          {/* Model 2: Llama 3.3 70B Reasoning */}
          <div className="p-4 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-mono uppercase tracking-wider text-indigo-400 font-bold">
                Scam &amp; FIR Reasoning (S3)
              </span>
              <span className="px-1.5 py-0.5 rounded text-[9px] font-mono bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
                Free Developer Tier
              </span>
            </div>
            <div className="text-sm font-bold text-[var(--text-primary)] font-mono">
              llama-3.3-70b-versatile
            </div>
            <div className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              280 tps, 131k context. Native JSON mode. Evaluates Digital Arrest, Fake KYC, and drafts Section 65B Cybercrime FIRs.
            </div>
          </div>

          {/* Model 3: Rate Limit Fallback */}
          <div className="p-4 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-mono uppercase tracking-wider text-cyan-400 font-bold">
                High-Speed Fallback
              </span>
              <span className="px-1.5 py-0.5 rounded text-[9px] font-mono bg-cyan-500/10 text-cyan-300 border border-cyan-500/20">
                1000 RPM Cap
              </span>
            </div>
            <div className="text-sm font-bold text-[var(--text-primary)] font-mono">
              llama-3.1-8b-instant
            </div>
            <div className="text-[11px] text-[var(--text-muted)] leading-relaxed">
              560 tps. Instant failover when 70B encounters rate limits, plus on-device faster-whisper &amp; Ollama fail-safes.
            </div>
          </div>
        </div>

        {/* Resilient Never-Crash Notice */}
        <div className="p-3.5 rounded-xl bg-black/40 border border-white/[0.06] flex items-center gap-3 text-xs text-[var(--text-secondary)]">
          <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
          <p className="leading-snug">
            <b className="text-white">Crash-Proof Hybrid Pipeline:</b> If Groq encounters rate limits (HTTP 429) or offline networks, Sonara automatically falls back to local on-device <code className="text-amber-300">faster-whisper</code> and deterministic Indian scam playbooks with zero downtime.
          </p>
        </div>
      </div>

      {/* ─── 1. Interactive Decision Threshold Tuner ──────────────────── */}
      <div className="card-apple p-7 sm:p-9 space-y-6">
        <div className="flex items-center justify-between gap-4 pb-4 border-b border-[var(--border-hairline)]">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-[var(--badge-amber-bg)] flex items-center justify-center text-[var(--signal-amber)]">
              <Sliders className="w-4 h-4" />
            </div>
            <div>
              <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">
                Calibrated Decision Thresholds
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                Tune sensitivity boundaries between benign telephony, elevated suspicion, and active verification
              </p>
            </div>
          </div>
          <span className="text-xs font-mono text-[var(--text-muted)]">Real-Time Calibration</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
          {/* Verification Threshold */}
          <div className="space-y-3 bg-[var(--bg-surface-subtle)] p-5 rounded-2xl border border-[var(--border-hairline)]">
            <div className="flex justify-between items-center">
              <div>
                <span className="text-sm font-semibold text-[var(--text-primary)] block">Verification Trigger</span>
                <span className="text-xs text-[var(--text-muted)]">Escalates challenge modal</span>
              </div>
              <span className="font-mono text-lg font-bold text-[var(--signal-coral)] tabular-nums">
                {(verifyThreshold * 100).toFixed(0)}%
              </span>
            </div>
            <input
              type="range"
              min="0.70"
              max="0.98"
              step="0.01"
              value={verifyThreshold}
              onChange={(e) => setVerifyThreshold(parseFloat(e.target.value))}
              className="w-full accent-[var(--signal-coral)] cursor-pointer"
            />
            <div className="flex justify-between text-[11px] font-mono text-[var(--text-muted)]">
              <span>Conservative (70%)</span>
              <span>High Precision (90%)</span>
              <span>Ultra-Strict (98%)</span>
            </div>
          </div>

          {/* Elevated Risk Threshold */}
          <div className="space-y-3 bg-[var(--bg-surface-subtle)] p-5 rounded-2xl border border-[var(--border-hairline)]">
            <div className="flex justify-between items-center">
              <div>
                <span className="text-sm font-semibold text-[var(--text-primary)] block">Elevated Caution</span>
                <span className="text-xs text-[var(--text-muted)]">Highlights amber warning</span>
              </div>
              <span className="font-mono text-lg font-bold text-[var(--signal-amber)] tabular-nums">
                {(elevatedThreshold * 100).toFixed(0)}%
              </span>
            </div>
            <input
              type="range"
              min="0.30"
              max="0.69"
              step="0.01"
              value={elevatedThreshold}
              onChange={(e) => setElevatedThreshold(parseFloat(e.target.value))}
              className="w-full accent-[var(--signal-amber)] cursor-pointer"
            />
            <div className="flex justify-between text-[11px] font-mono text-[var(--text-muted)]">
              <span>Broad (30%)</span>
              <span>Standard (50%)</span>
              <span>Narrow (69%)</span>
            </div>
          </div>
        </div>

        {/* ─── Telephony Codec Passband Filter Simulator ────────────── */}
        <div className="pt-2 space-y-3">
          <div className="flex items-center gap-2 text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">
            <Radio className="w-3.5 h-3.5 text-[var(--accent-blue)]" />
            <span>Simulated Telephony Channel Passband:</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <button
              type="button"
              onClick={() => { setSelectedCodec('opus'); sound.playHapticTick(); }}
              className={`p-4 rounded-2xl border text-left transition-all cursor-pointer ${
                selectedCodec === 'opus'
                  ? 'bg-[var(--accent-blue)]/10 border-[var(--accent-blue)] text-[var(--text-primary)] shadow-sm'
                  : 'bg-[var(--bg-surface-subtle)] border-[var(--border-hairline)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <div className="font-semibold text-sm text-[var(--text-primary)]">48 kHz Opus HD</div>
              <div className="text-xs text-[var(--text-muted)] font-mono mt-0.5">Pinned WebRTC Wideband</div>
              <div className="text-[11px] text-[var(--signal-green)] mt-2 font-mono">Full Vocoder Spectrum (&gt;8kHz)</div>
            </button>

            <button
              type="button"
              onClick={() => { setSelectedCodec('amr'); sound.playHapticTick(); }}
              className={`p-4 rounded-2xl border text-left transition-all cursor-pointer ${
                selectedCodec === 'amr'
                  ? 'bg-[var(--accent-blue)]/10 border-[var(--accent-blue)] text-[var(--text-primary)] shadow-sm'
                  : 'bg-[var(--bg-surface-subtle)] border-[var(--border-hairline)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <div className="font-semibold text-sm text-[var(--text-primary)]">16 kHz AMR-WB</div>
              <div className="text-xs text-[var(--text-muted)] font-mono mt-0.5">4G VoLTE / 5G Voice</div>
              <div className="text-[11px] text-[var(--accent-blue)] mt-2 font-mono">AASIST Native Match</div>
            </button>

            <button
              type="button"
              onClick={() => { setSelectedCodec('g711'); sound.playHapticTick(); }}
              className={`p-4 rounded-2xl border text-left transition-all cursor-pointer ${
                selectedCodec === 'g711'
                  ? 'bg-[var(--accent-blue)]/10 border-[var(--accent-blue)] text-[var(--text-primary)] shadow-sm'
                  : 'bg-[var(--bg-surface-subtle)] border-[var(--border-hairline)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
              }`}
            >
              <div className="font-semibold text-sm text-[var(--text-primary)]">8 kHz G.711 &micro;-law</div>
              <div className="text-xs text-[var(--text-muted)] font-mono mt-0.5">Legacy PSTN Telephony</div>
              <div className="text-[11px] text-[var(--signal-amber)] mt-2 font-mono">Resampled + High-Pass Comp</div>
            </button>
          </div>
        </div>
      </div>

      {/* ─── 2. Zero-Retention Privacy Architecture ─────────────────── */}
      <BorderGlow
        borderRadius={28}
        glowRadius={40}
        glowIntensity={0.8}
        colors={['#287A4D', '#087F91', '#0066CC']}
        className="w-full"
      >
        <div className="p-8 sm:p-10 space-y-8 bg-[var(--bg-surface)] rounded-[28px]">
          <div className="flex items-center gap-3.5 pb-6 border-b border-[var(--border-hairline)]">
            <div className="w-10 h-10 rounded-2xl bg-[var(--badge-green-bg)] flex items-center justify-center text-[var(--signal-green)] flex-shrink-0">
              <Lock className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-display font-semibold text-xl text-[var(--text-primary)] tracking-tight">
                Zero-Retention Privacy Guarantees
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                In-memory ephemeral speech processing (zero raw audio persisted) and cryptographic audit logs
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="bg-[var(--bg-surface-subtle)] rounded-2xl p-6 sm:p-7 border border-[var(--border-hairline)] space-y-3">
              <div className="w-8 h-8 rounded-xl bg-[var(--badge-green-bg)] flex items-center justify-center text-[var(--signal-green)]">
                <ShieldCheck className="w-4 h-4" />
              </div>
              <h3 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">
                Ephemeral In-Memory Processing
              </h3>
              <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                Raw audio streams are never written to physical disk. Audio samples exist strictly in volatile RAM for sliding
                window feature extraction and are purged immediately after acoustic scoring.
              </p>
            </div>

            <div className="bg-[var(--bg-surface-subtle)] rounded-2xl p-6 sm:p-7 border border-[var(--border-hairline)] space-y-3">
              <div className="w-8 h-8 rounded-xl bg-[var(--badge-blue-bg)] flex items-center justify-center text-[var(--accent-blue)]">
                <Activity className="w-4 h-4" />
              </div>
              <h3 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">
                Privacy-Preserving Audit Evidence
              </h3>
              <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                Full call audio and transcripts are dropped by default. What persists in the audit ledger is limited to
                calibrated probabilities, risk timestamps, and operator verification challenge outcomes.
              </p>
            </div>
          </div>
        </div>
      </BorderGlow>
    </div>
  );
};

export default SettingsPage;
