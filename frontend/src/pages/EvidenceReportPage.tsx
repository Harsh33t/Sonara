import React, { useState, useEffect } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import { api } from '../lib/api';
import { SignalBadge } from '../components/feedback/SignalBadge';
import { GlassButton } from '../components/buttons/GlassButton';
import { WaveformHeatmapScrubber } from '../components/audio/WaveformHeatmapScrubber';
import { BiometricRadar } from '../components/signals/BiometricRadar';
import { formatProbability, formatSeconds, formatTimestamp, formatDate } from '../lib/formatters';
import { CallDetailReport } from '../types/kavach';
import { ArrowLeft, Printer, Mic, UserX, FileText, HelpCircle } from 'lucide-react';
import { useApp } from '../app/providers';
import { sound } from '../lib/soundEngine';

export const EvidenceReportPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { showToast } = useApp();

  const [report, setReport] = useState<CallDetailReport | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [notFound, setNotFound] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;
    setLoading(true);
    setNotFound(false);
    setError(null);

    api
      .getCallReport(id)
      .then((res) => {
        if (res.status === 'ok') {
          setReport(res);
          if (res.band === 'RECOMMEND VERIFICATION') {
            sound.playRiskPulse();
          } else if (res.band === 'NO ACTION') {
            sound.playAuthenticChime();
          }
        } else if (res.status === 'unknown_call') {
          setNotFound(true);
        } else {
          setError(res.detail || 'Could not load report');
        }
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : 'Failed to retrieve call report';
        if (msg.includes('unknown_call') || msg.includes('404')) {
          setNotFound(true);
        } else {
          setError(msg);
        }
      })
      .finally(() => setLoading(false));
  }, [id]);

  if (loading) {
    return (
      <div className="space-y-8 pb-16 animate-pulse">
        <div className="h-6 w-36 card-apple rounded-full" />
        <div className="h-48 card-apple" />
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="h-56 card-apple" />
          <div className="h-56 card-apple" />
          <div className="h-56 card-apple" />
        </div>
      </div>
    );
  }

  if (notFound || !report) {
    return (
      <div className="card-apple p-12 text-center space-y-4 my-8 max-w-lg mx-auto">
        <div className="w-12 h-12 rounded-full bg-[var(--border-subtle)] flex items-center justify-center text-[var(--text-muted)] mx-auto">
          <HelpCircle className="w-6 h-6" />
        </div>
        <div className="space-y-1">
          <h3 className="font-display font-semibold text-lg text-[var(--text-primary)]">Call Report Not Found</h3>
          <p className="text-xs text-[var(--text-muted)] leading-relaxed">
            Call identifier <code className="text-[var(--text-secondary)]">{id}</code> was not found in the persistent store.
          </p>
        </div>
        <div className="pt-3 flex justify-center gap-3">
          <GlassButton variant="secondary" onClick={() => navigate('/history')}>
            View Call History
          </GlassButton>
          <GlassButton variant="primary" onClick={() => navigate('/live')}>
            Live Protection
          </GlassButton>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="card-apple p-8 text-center space-y-3 my-8">
        <div className="text-[var(--signal-coral)] text-sm">{error}</div>
        <GlassButton variant="secondary" size="sm" onClick={() => navigate('/history')}>
          Back to History
        </GlassButton>
      </div>
    );
  }

  const isCritical = report.band === 'RECOMMEND VERIFICATION';
  const isElevated = report.band === 'ELEVATED';

  return (
    <div className="space-y-8 sm:space-y-10 pb-16 animate-in fade-in duration-200">
      {/* ─── Back Navigation & Actions ─────────────────────────────────── */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <Link
          to="/history"
          className="inline-flex items-center gap-2 text-xs font-mono text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors select-none"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to call history</span>
        </Link>

        <div className="flex items-center gap-2">
          <GlassButton
            variant="utility"
            size="sm"
            icon={<Printer className="w-3.5 h-3.5" />}
            onClick={() => window.print()}
          >
            Print audit report
          </GlassButton>
        </div>
      </div>

      {/* ─── Report Hero Card ─────────────────────────────────────────── */}
      <section className="card-apple-elevated p-6 sm:p-10 space-y-8">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-[var(--border-hairline)]">
          <div>
            <div className="flex items-center gap-2 text-xs font-mono text-[var(--text-muted)] mb-1">
              <span>Session #{report.id}</span>
              <span>&middot;</span>
              <span>{formatDate(report.started_at)} {formatTimestamp(report.started_at)}</span>
            </div>
            <h2 className="font-display text-2xl sm:text-4xl font-semibold text-[var(--text-primary)] tracking-tight">
              {report.label || 'Audio Evaluation Session'}
            </h2>
            <div className="flex flex-wrap items-center gap-2 mt-3">
              <SignalBadge type="band" value={report.band} />
              {report.duration_s != null && (
                <span className="text-xs font-mono text-[var(--text-muted)] bg-[var(--bg-surface-subtle)] px-3 py-1 rounded-full border border-[var(--border-hairline)]">
                  {formatSeconds(report.duration_s)} total &middot; {formatSeconds(report.speech_s)} speech
                </span>
              )}
            </div>
          </div>

          <div className="text-left md:text-right">
            <span className="text-xs font-medium text-[var(--text-muted)] block">Peak Sustained Risk</span>
            <span
              className={`font-display text-5xl sm:text-6xl font-bold tracking-tight ${
                isCritical
                  ? 'text-[var(--signal-coral)]'
                  : isElevated
                  ? 'text-[var(--signal-amber)]'
                  : 'text-[var(--signal-green)]'
              }`}
            >
              {formatProbability(report.peak_risk)}
            </span>
          </div>
        </div>

        {/* Operational Recommendation Summary */}
        <div className="space-y-1.5">
          <span className="text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">Operational Summary</span>
          <p className="text-base text-[var(--text-secondary)] leading-relaxed">
            {isCritical ? (
              <span className="text-[var(--signal-coral)] font-medium">
                Verification strongly recommended. The caller sustained high acoustic deepfake markers across multiple
                speech windows. Verify through an out-of-band channel before authorization.
              </span>
            ) : isElevated ? (
              <span className="text-[var(--signal-amber)] font-medium">
                Elevated synthetic probability detected. Exercise caution if caller requests sensitive credential
                modifications or funds release.
              </span>
            ) : (
              <span>
                Standard authorization permitted. Acoustic signals remained within bonafide baselines throughout the
                evaluation window.
              </span>
            )}
          </p>
        </div>
      </section>

      {/* ─── Tactile Waveform Heatmap Scrubber ─────────────────────────── */}
      <WaveformHeatmapScrubber
        duration={report.duration_s || 26.3}
        history={
          report.windows
            ? Array.from({ length: report.windows }, (_, i) => ({
                end_s: ((i + 1) / (report.windows || 1)) * (report.duration_s || 26.3),
                smoothed: (report.peak_risk || 0.2) * (0.6 + Math.sin(i) * 0.4),
              }))
            : []
        }
      />

      {/* ─── Categorized Evidence Pillars ─────────────────────────────── */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* 1. Synthetic Voice Evidence & 5D Radar */}
        <div className="card-apple p-6 sm:p-7 space-y-4">
          <div className="flex items-center gap-2.5 pb-3 border-b border-[var(--border-hairline)]">
            <Mic className="w-4 h-4 text-[var(--accent-blue)]" />
            <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">Voice Spoofing Evidence</h4>
          </div>

          <div className="py-2 flex justify-center">
            <BiometricRadar score={report.peak_risk || 0} isActive={false} size={200} />
          </div>

          <div className="space-y-2.5 text-xs font-mono">
            <div className="flex justify-between py-1 border-b border-[var(--border-hairline)]">
              <span className="text-[var(--text-muted)]">Peak Risk:</span>
              <span className="text-[var(--text-primary)] font-semibold tabular-nums">{formatProbability(report.peak_risk)}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-[var(--border-hairline)]">
              <span className="text-[var(--text-muted)]">Final Risk:</span>
              <span className="text-[var(--text-primary)] tabular-nums">{formatProbability(report.final_risk)}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-[var(--border-hairline)]">
              <span className="text-[var(--text-muted)]">Windows Analysed:</span>
              <span className="text-[var(--text-primary)] tabular-nums">{report.windows ?? 0}</span>
            </div>
            {report.declared_at_s != null && (
              <div className="flex justify-between py-1 border-b border-[var(--border-hairline)]">
                <span className="text-[var(--signal-coral)]">Threshold Crossed:</span>
                <span className="text-[var(--signal-coral)] tabular-nums">at {formatSeconds(report.declared_at_s)}</span>
              </div>
            )}
          </div>
        </div>

        {/* 2. Caller Identity Evidence */}
        <div className="card-apple p-6 sm:p-7 space-y-4">
          <div className="flex items-center gap-2.5 pb-3 border-b border-[var(--border-hairline)]">
            <UserX className="w-4 h-4 text-[var(--text-muted)]" />
            <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">Identity Consistency</h4>
          </div>

          <div className="space-y-3 text-xs">
            <div className="p-3.5 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] text-[var(--text-muted)] leading-relaxed">
              <strong>Enrollment unavailable:</strong> This caller does not have an enrolled voiceprint.
              Biometric comparison was not performed.
            </div>
          </div>
        </div>

        {/* 3. Request or Social Engineering Evidence */}
        <div className="card-apple p-6 sm:p-7 space-y-4">
          <div className="flex items-center gap-2.5 pb-3 border-b border-[var(--border-hairline)]">
            <FileText className="w-4 h-4 text-[var(--signal-amber)]" />
            <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">Request &amp; Intent Risk</h4>
          </div>

          <div className="space-y-3 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-[var(--text-muted)] font-mono">Assessed Severity:</span>
              <SignalBadge type="semantic" value={report.semantic_level} />
            </div>

            {report.semantic_detail?.patterns?.families && report.semantic_detail.patterns.families.length > 0 && (
              <div className="space-y-1">
                <span className="text-[var(--text-muted)] font-mono text-[10px] uppercase">Matched Families</span>
                <div className="text-[var(--text-primary)] font-medium">
                  {report.semantic_detail.patterns.families.join(', ')}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* ─── Evidence Phrases & Audit Spans ───────────────────────────── */}
      {report.semantic_detail?.patterns?.markers && report.semantic_detail.patterns.markers.length > 0 && (
        <section className="card-apple p-6 sm:p-8 space-y-3">
          <h4 className="text-xs font-mono font-medium text-[var(--text-muted)] uppercase tracking-wider">
            Retained Evidence Phrases for Compliance Audit
          </h4>
          <div className="flex flex-wrap gap-2">
            {report.semantic_detail.patterns.markers.flatMap((m) =>
              m.evidence.map((phrase, idx) => (
                <span
                  key={`${m.family}-${idx}`}
                  className="inline-flex items-center px-3 py-1.5 rounded-xl text-xs font-mono bg-[var(--badge-amber-bg)] border border-[var(--badge-amber-border)] text-[var(--badge-amber-text)]"
                >
                  &ldquo;{phrase}&rdquo;
                </span>
              ))
            )}
          </div>
        </section>
      )}

      {/* ─── Privacy & Retention Policy State ─────────────────────────── */}
      <section className="card-apple p-6 sm:p-8 text-xs text-[var(--text-muted)] space-y-1.5">
        <div className="font-mono text-[var(--text-primary)] font-medium uppercase tracking-wider">Zero-Retention Guarantee</div>
        <p className="leading-relaxed">
          {report.stores_transcript
            ? 'Full call transcript was stored per explicit retention policy override.'
            : 'Audio and full transcript were permanently discarded upon scoring. Only mathematical feature representations and justification evidence phrases are retained.'}
        </p>
      </section>

      {/* ─── Operator Actions ─────────────────────────────────────────── */}
      <section className="flex flex-wrap items-center gap-3">
        <GlassButton
          variant="secondary"
          onClick={() => {
            sound.playHapticTick();
            showToast('Verification request logged to audit trail (Demo).', 'info');
          }}
        >
          Request secondary verification (Demo)
        </GlassButton>
        <GlassButton
          variant="secondary"
          onClick={() => {
            sound.playAuthenticChime();
            showToast('Transfer action approved by operator (Demo).', 'success');
          }}
        >
          Approve protected transfer (Demo)
        </GlassButton>
      </section>
    </div>
  );
};
