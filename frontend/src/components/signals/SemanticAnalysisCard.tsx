import React, { useState, useEffect } from 'react';
import { api } from '../../lib/api';
import { GlassButton } from '../buttons/GlassButton';
import { SignalBadge } from '../feedback/SignalBadge';
import { SemanticResponse } from '../../types/sonara';
import { FileText, Search, AlertCircle, CheckCircle2, ShieldAlert, BookOpen, Mic, Loader2 } from 'lucide-react';
import { useApp } from '../../app/providers';

/**
 * Pressure axes in an operator's words, mirroring AXIS_DESCRIPTIONS on the backend.
 * Kept here rather than rendering the raw key, because "avoid_verification" is a field
 * name and "discourages checking or calling back" is what actually happened on the call.
 */
const AXIS_LABELS: Record<string, string> = {
  payment: 'Money or account details requested',
  urgency: 'Immediate action pressed',
  secrecy: 'Asked not to tell anyone',
  credentials: 'Code, PIN or password requested',
  authority: 'Claims to be a bank or official body',
  distress: 'Describes an emergency',
  avoid_verification: 'Discourages checking or calling back',
  threat: 'Threatens loss of account, money or liberty',
  isolation: 'Keeps caller on the line, away from others',
  remote_access: 'Asks to install software or open a link',
  verification_pretext: 'Framed as a verification step',
  urgency_local: 'Deadline measured in minutes',
  payment_mech: 'Directs a specific payment mechanism',
};

export interface SemanticAnalysisCardProps {
  onAnalysisResult?: (result: SemanticResponse) => void;
  /** Result pushed from the live WebSocket or periodic scorer — rendered immediately. */
  externalResult?: SemanticResponse | null;
  /** True while the mic stream is active — shows a live-pending indicator. */
  liveSession?: boolean;
  /** True after microphone stops while Whisper ASR processes speech */
  isTranscribing?: boolean;
  className?: string;
}

export const SemanticAnalysisCard: React.FC<SemanticAnalysisCardProps> = ({
  onAnalysisResult,
  externalResult,
  liveSession = false,
  isTranscribing = false,
  className = '',
}) => {
  const { showToast } = useApp();
  const [transcript, setTranscript] = useState('');
  const [loading, setLoading] = useState(false);
  const [internalResult, setInternalResult] = useState<SemanticResponse | null>(null);

  // Sync transcript input whenever an external speech transcript is pushed
  useEffect(() => {
    if (externalResult?.transcript) {
      setTranscript(externalResult.transcript);
    }
  }, [externalResult]);

  // External result (from WebSocket Option A or periodic Option B) takes precedence over
  // anything typed manually so the card always shows the most recent live data.
  const result = externalResult ?? internalResult;

  const handleRunAnalysis = async () => {
    const text = transcript.trim();
    if (!text) {
      showToast('Please enter a call transcript to analyse.', 'warn');
      return;
    }

    try {
      setLoading(true);
      const res = await api.analyzeSemantic(text);
      setInternalResult(res);
      onAnalysisResult?.(res);
      showToast(`Request assessment complete: ${res.level}`, 'info');
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Semantic assessment failed';
      showToast(msg, 'error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className={`card-apple p-6 sm:p-7 space-y-5 ${className}`}>
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-[var(--border-hairline)]">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-[var(--badge-amber-bg)] flex items-center justify-center text-[var(--signal-amber)]">
            <FileText className="w-4 h-4" />
          </div>
          <div>
            <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">
              Request Intent &amp; Social Engineering
            </h3>
            <p className="text-xs text-[var(--text-muted)]">
              Urgency, secrecy, coercive authority, payment requests, and Indian scam-script patterns.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {isTranscribing ? (
            <span className="inline-flex items-center gap-1.5 text-xs text-[var(--accent-blue)] font-mono bg-[var(--accent-blue-subtle)] px-2.5 py-1 rounded-full border border-[var(--border-hairline)] animate-pulse">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent-blue)]" />
              Transcribing &amp; assessing speech...
            </span>
          ) : liveSession ? (
            <span className="inline-flex items-center gap-1.5 text-xs text-[var(--signal-coral)] font-mono bg-[var(--badge-coral-bg)]/20 px-2.5 py-1 rounded-full border border-[var(--badge-coral-border)]">
              <Mic className="w-3.5 h-3.5 animate-pulse text-[var(--signal-coral)]" />
              Live listening (auto-evaluating)
            </span>
          ) : null}
          {result && <SignalBadge type="semantic" value={result.level} />}
        </div>
      </div>

      {/* Input */}
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <label htmlFor="transcript-input" className="block text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">
            Caller Spoken Words / Transcript
          </label>
          {isTranscribing && (
            <span className="text-xs font-mono text-[var(--accent-blue)] flex items-center gap-1">
              <Loader2 className="w-3 h-3 animate-spin" /> Processing audio...
            </span>
          )}
        </div>

        <textarea
          id="transcript-input"
          value={transcript}
          onChange={(e) => setTranscript(e.target.value)}
          placeholder={
            isTranscribing
              ? 'Transcribing audio from microphone stream...'
              : "Paste or type caller words (e.g. 'I need you to process this 50,000 transfer immediately, do not hang up or call my supervisor')..."
          }
          rows={3}
          className={`w-full bg-[var(--bg-surface-subtle)] border rounded-2xl p-4 text-[15px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]/50 focus:outline-none focus:border-[var(--accent-blue)] transition-colors resize-y min-h-[90px] ${
            isTranscribing ? 'border-[var(--accent-blue)]/60 animate-pulse' : 'border-[var(--border-hairline)]'
          }`}
        />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
        <p className="text-xs text-[var(--text-muted)] max-w-lg leading-relaxed">
          This describes the caller&apos;s request. It does not determine whether the voice is synthetic.
        </p>
        <GlassButton
          variant="secondary"
          size="sm"
          icon={<Search className="w-3.5 h-3.5" />}
          onClick={handleRunAnalysis}
          loading={loading}
        >
          Analyse request
        </GlassButton>
      </div>

      {/* Results */}
      {result && (
        <div className="mt-4 pt-4 border-t border-[var(--border-hairline)] space-y-4 animate-in fade-in duration-200">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <div className="bg-[var(--bg-surface-subtle)] p-4 rounded-xl border border-[var(--border-hairline)] space-y-1">
              <span className="font-mono text-[10px] text-[var(--text-muted)] uppercase">Assessed Severity</span>
              <div className="text-sm font-semibold text-[var(--text-primary)] capitalize flex items-center gap-2">
                {result.level === 'none' ? (
                  <CheckCircle2 className="w-4 h-4 text-[var(--signal-green)]" />
                ) : (
                  <AlertCircle className="w-4 h-4 text-[var(--signal-amber)]" />
                )}
                <span>{result.level} Request Risk</span>
              </div>
            </div>

            <div className="bg-[var(--bg-surface-subtle)] p-4 rounded-xl border border-[var(--border-hairline)] space-y-1">
              <span className="font-mono text-[10px] text-[var(--text-muted)] uppercase">Matched Pattern Families</span>
              <div className="text-sm font-medium text-[var(--text-primary)]">
                {result.patterns?.families?.length ? result.patterns.families.join(', ') : 'None detected'}
              </div>
            </div>
          </div>

          {/* Safe Transcript State */}
          {result.level === 'none' && result.transcript && (
            <div className="rounded-xl border border-[var(--badge-green-border)] bg-[var(--badge-green-bg)]/30 p-4 space-y-2">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-[var(--signal-green)]" />
                <span className="text-xs font-semibold text-[var(--signal-green)] uppercase tracking-wide font-mono">
                  Intent Assessed as Legitimate
                </span>
              </div>
              <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                No urgency, secrecy, coercive authority, or known Indian scam playbooks (Digital Arrest, Fake KYC, Customs, UPI) detected in spoken speech.
              </p>
            </div>
          )}

          {/* India-specific scam-script intelligence. Request risk only - the voice is
              scored separately by S1 and this panel never speaks to it. */}
          {result.scam_patterns && result.scam_patterns.level !== 'none' && (
            <div className="rounded-xl border border-[var(--badge-amber-border)] bg-[var(--badge-amber-bg)]/40 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  <ShieldAlert className="w-3.5 h-3.5" />
                  Scam-pattern intelligence
                </span>
                <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Request risk · {result.scam_patterns.level}
                </span>
              </div>

              <div className="text-sm font-semibold text-[var(--text-primary)]">
                {result.scam_patterns.pattern_label}
              </div>

              {result.scam_patterns.awareness_context && (
                <p className="flex items-start gap-2 text-xs text-[var(--text-secondary)] leading-relaxed">
                  <BookOpen className="w-3.5 h-3.5 mt-0.5 shrink-0" />
                  Held down: this reads as discussing or warning about these scams rather than
                  running one.
                </p>
              )}

              {result.scam_patterns.matches[0]?.corroborating_axes?.length > 0 && (
                <div className="space-y-1.5">
                  <span className="block font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                    Why flagged
                  </span>
                  <ul className="space-y-1">
                    {result.scam_patterns.matches[0].corroborating_axes.slice(0, 5).map((axis) => (
                      <li key={axis} className="flex items-start gap-2 text-xs text-[var(--text-secondary)]">
                        <span className="mt-1.5 w-1 h-1 rounded-full bg-[var(--signal-amber)] shrink-0" />
                        {AXIS_LABELS[axis] ?? axis.replace(/_/g, ' ')}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {result.scam_patterns.matches.length > 1 && (
                <p className="text-xs text-[var(--text-secondary)]">
                  More than one playbook at once:{' '}
                  {result.scam_patterns.matches.slice(1, 3).map((m) => m.label).join(', ')}.
                </p>
              )}

              <p className="text-[11px] text-[var(--text-muted)] leading-relaxed pt-1 border-t border-[var(--border-hairline)]">
                Describes the caller&apos;s request. Voice authenticity is a separate signal and is
                not affected by anything on this panel.
              </p>
            </div>
          )}

          {/* Evidence Spans */}
          {result.patterns?.markers && result.patterns.markers.length > 0 && (
            <div className="space-y-2">
              <span className="text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider block">
                Matched Evidence Phrases
              </span>
              <div className="flex flex-wrap gap-2">
                {result.patterns.markers.flatMap((m) =>
                  m.evidence.map((phrase, idx) => (
                    <span
                      key={`${m.family}-${idx}`}
                      className="inline-flex items-center px-3 py-1.5 rounded-lg text-xs font-mono bg-[var(--badge-amber-bg)] border border-[var(--badge-amber-border)] text-[var(--badge-amber-text)]"
                    >
                      &ldquo;{phrase}&rdquo;
                    </span>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
