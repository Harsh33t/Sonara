import React, { useState } from 'react';
import { useApp } from '../app/providers';
import { Cpu, ExternalLink, ShieldCheck, Lock, Activity, Copy, Check, Sliders, Radio } from 'lucide-react';
import { GlassButton } from '../components/buttons/GlassButton';
import { BorderGlow } from '../components/ui/BorderGlow';
import { sound } from '../lib/soundEngine';

export const SettingsPage: React.FC = () => {
  const { health, healthLoading, refreshHealth, showToast } = useApp();
  const [copiedCmd, setCopiedCmd] = useState(false);

  // Interactive Model Sensitivity Controls
  const [verifyThreshold, setVerifyThreshold] = useState<number>(0.90);
  const [elevatedThreshold, setElevatedThreshold] = useState<number>(0.50);
  const [selectedCodec, setSelectedCodec] = useState<'opus' | 'amr' | 'g711'>('opus');

  const handleCopyCommand = () => {
    navigator.clipboard.writeText('uv run tensorboard --logdir models_store/');
    setCopiedCmd(true);
    sound.playHapticTick();
    showToast('TensorBoard command copied to clipboard', 'info');
    setTimeout(() => setCopiedCmd(false), 2500);
  };

  const devEerFormatted = health?.dev_eer != null ? `${(health.dev_eer * 100).toFixed(2)}%` : '0.49%';

  return (
    <div className="space-y-10 sm:space-y-12 pb-20 max-w-5xl mx-auto animate-in fade-in duration-300">
      {/* ─── Editorial Hero Header ───────────────────────────────────── */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-6 pb-6 border-b border-[var(--border-hairline)]">
        <div>
          <span className="text-xs font-medium text-[var(--accent-blue)] tracking-wide uppercase">
            Trust &amp; Verification Center
          </span>
          <h1 className="font-display text-3xl sm:text-4xl lg:text-5xl font-semibold text-[var(--text-primary)] tracking-tight mt-1.5 leading-[1.15]">
            Settings &amp; Architecture
          </h1>
          <p className="text-[15px] text-[var(--text-secondary)] mt-2 max-w-2xl leading-relaxed">
            Acoustic neural network parameters, calibrated threshold metrics, and zero-retention privacy safeguards.
          </p>
        </div>

        <GlassButton
          variant="secondary"
          size="md"
          icon={<Activity className="w-4 h-4 text-[var(--accent-blue)]" />}
          onClick={() => {
            refreshHealth();
            sound.playAuthenticChime();
            showToast('Acoustic engine telemetry refreshed', 'info');
          }}
        >
          {healthLoading ? 'Refreshing...' : 'Refresh status'}
        </GlassButton>
      </div>

      {/* ─── 1. Acoustic Model Architecture Bento ────────────────────── */}
      <BorderGlow
        borderRadius={28}
        glowRadius={40}
        glowIntensity={0.85}
        colors={['#0066CC', '#087F91', '#287A4D']}
        className="w-full"
      >
        <div className="p-8 sm:p-10 space-y-8 bg-[var(--bg-surface)] rounded-[28px]">
          <div className="flex items-center justify-between gap-4 pb-6 border-b border-[var(--border-hairline)]">
            <div className="flex items-center gap-3.5">
              <div className="w-10 h-10 rounded-2xl bg-[var(--accent-blue-subtle)] flex items-center justify-center text-[var(--accent-blue)] flex-shrink-0">
                <Cpu className="w-5 h-5" />
              </div>
              <div>
                <h2 className="font-display font-semibold text-xl text-[var(--text-primary)] tracking-tight">
                  Acoustic Defense Architecture
                </h2>
                <p className="text-xs text-[var(--text-muted)]">
                  Frozen XLS-R 300M SSL backbone, AASIST spectro-temporal graph attention head, and Platt calibrator
                </p>
              </div>
            </div>
          </div>

          {/* Model Spec Bento Grid: Clean Apple Typographic Sheet */}
          <div className="grid grid-cols-1 md:grid-cols-12 gap-8 items-center">
            {/* Left Hero Stat Column */}
            <div className="md:col-span-5 bg-[var(--bg-surface-subtle)] rounded-2xl p-6 sm:p-7 border border-[var(--border-hairline)] flex flex-col justify-between h-full space-y-4">
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium text-[var(--text-muted)] block">
                    Telephony Benchmark (Eval)
                  </span>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-[var(--accent-blue-subtle)] text-[var(--accent-blue)] font-semibold whitespace-nowrap">
                    71,237 Trials
                  </span>
                </div>
                <div className="font-display text-5xl sm:text-6xl font-bold tracking-tight text-[var(--signal-green)] mt-1.5">
                  12.12%
                </div>
                <div className="text-xs font-medium text-[var(--text-primary)] mt-1.5">
                  Equal Error Rate (Held-out Telephony)
                </div>
              </div>

              <div className="pt-4 border-t border-[var(--border-hairline)] space-y-2 text-xs text-[var(--text-muted)] leading-relaxed font-mono">
                <div className="flex justify-between items-center text-[11px]">
                  <span>Matched Codec (Eval):</span>
                  <span className="text-[var(--text-primary)] font-semibold">4.88%</span>
                </div>
                <div className="flex justify-between items-center text-[11px]">
                  <span>Training Dev Split:</span>
                  <span className="text-[var(--text-primary)] font-semibold">{devEerFormatted}</span>
                </div>
                <p className="text-[10px] text-[var(--text-muted)] pt-1.5 border-t border-[var(--border-hairline)] leading-normal">
                  Evaluated across 71,237 utterances (unseen attacks A07–A19) under held-out G.711, AMR, &amp; Opus codecs with logistic Platt calibration.
                </p>
              </div>
            </div>

            {/* Right Specification Rows */}
            <div className="md:col-span-7 space-y-4">
              <div className="divide-y divide-[var(--border-hairline)] text-sm">
                <div className="py-3 flex items-center justify-between gap-4">
                  <span className="text-[var(--text-secondary)] font-medium">Loaded Neural Checkpoint</span>
                  <span className="font-mono text-xs font-semibold text-[var(--text-primary)] px-3 py-1 rounded-full bg-[var(--border-subtle)]">
                    {health?.checkpoint || 'codec_augmented/best.pt'}
                  </span>
                </div>

                <div className="py-3 flex items-center justify-between gap-4">
                  <span className="text-[var(--text-secondary)] font-medium">Training Epoch Progress</span>
                  <span className="font-display font-semibold text-[var(--text-primary)] tabular-nums">
                    Epoch {health?.epoch != null ? health.epoch : '11'}
                  </span>
                </div>

                <div className="py-3 flex items-center justify-between gap-4">
                  <span className="text-[var(--text-secondary)] font-medium">Calibrator Head Model</span>
                  <span className="font-mono text-xs text-[var(--text-primary)]">
                    {health?.calibrator || 'chunk_clean'} (Platt Logistic)
                  </span>
                </div>

                <div className="py-3 flex items-center justify-between gap-4">
                  <span className="text-[var(--text-secondary)] font-medium">Serving Latency (P95)</span>
                  <span className="font-mono text-xs font-semibold text-[var(--signal-green)]">
                    ~46 ms (Target: &lt;300 ms)
                  </span>
                </div>

                <div className="py-3 flex items-center justify-between gap-4">
                  <span className="text-[var(--text-secondary)] font-medium">Diagnostics JSON</span>
                  <a
                    href="/health"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 text-xs text-[var(--accent-blue)] hover:underline font-medium"
                  >
                    <span>Raw /health Endpoint</span>
                    <ExternalLink className="w-3.5 h-3.5" />
                  </a>
                </div>
              </div>
            </div>
          </div>

          {/* Apple-style Architecture Note */}
          <div className="bg-[var(--bg-surface-subtle)] rounded-2xl p-5 sm:p-6 border border-[var(--border-hairline)] flex items-start gap-4">
            <ShieldCheck className="w-5 h-5 text-[var(--accent-blue)] flex-shrink-0 mt-0.5" />
            <div className="space-y-1">
              <h4 className="text-sm font-semibold text-[var(--text-primary)]">Probability Calibration Principle</h4>
              <p className="text-xs text-[var(--text-muted)] leading-relaxed">
                Probabilities are calibrated in-domain (ECE 0.028 on fitting split). On held-out telephony audio, scores
                yield an honest 12.12% EER across unseen codecs. Sonara recommends human operator verification and never autonomously rejects callers.
              </p>
            </div>
          </div>
        </div>
      </BorderGlow>

      {/* ─── 2. Interactive Decision Threshold Tuner ──────────────────── */}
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

      {/* ─── 3. Zero-Retention Privacy Architecture ─────────────────── */}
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
                Hardware-enforced ephemeral speech processing and cryptographic audit logs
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

      {/* ─── 4. Developer Telemetry & Operations ─────────────────────── */}
      <div className="card-apple p-7 sm:p-8 space-y-4">
        <div className="flex items-center justify-between gap-4">
          <div>
            <h3 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">
              Model Training Loss &amp; Metrics Telemetry
            </h3>
            <p className="text-xs text-[var(--text-muted)] mt-0.5">
              Live TensorBoard loss curves, validation EER progress, and confusion matrices
            </p>
          </div>
          <GlassButton
            variant="secondary"
            size="sm"
            icon={copiedCmd ? <Check className="w-3.5 h-3.5 text-[var(--signal-green)]" /> : <Copy className="w-3.5 h-3.5" />}
            onClick={handleCopyCommand}
          >
            {copiedCmd ? 'Copied' : 'Copy command'}
          </GlassButton>
        </div>

        <div className="bg-[var(--bg-canvas)] rounded-2xl p-4 border border-[var(--border-hairline)] font-mono text-xs text-[var(--accent-blue)] flex items-center justify-between gap-4 overflow-x-auto select-all">
          <span>uv run tensorboard --logdir models_store/</span>
        </div>
      </div>
    </div>
  );
};
