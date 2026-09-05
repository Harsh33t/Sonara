import React, { useState } from 'react';
import { api } from '../../lib/api';
import { GlassButton } from '../buttons/GlassButton';
import { SignalBadge } from '../feedback/SignalBadge';
import { SemanticResponse } from '../../types/sonara';
import { FileText, Search, AlertCircle, CheckCircle2 } from 'lucide-react';
import { useApp } from '../../app/providers';

export interface SemanticAnalysisCardProps {
  onAnalysisResult?: (result: SemanticResponse) => void;
  className?: string;
}

export const SemanticAnalysisCard: React.FC<SemanticAnalysisCardProps> = ({
  onAnalysisResult,
  className = '',
}) => {
  const { showToast } = useApp();
  const [transcript, setTranscript] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<SemanticResponse | null>(null);

  const handleRunAnalysis = async () => {
    const text = transcript.trim();
    if (!text) {
      showToast('Please enter a call transcript to analyse.', 'warn');
      return;
    }

    try {
      setLoading(true);
      const res = await api.analyzeSemantic(text);
      setResult(res);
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
              Detects urgency, secrecy, coercive authority, and wire payment requests.
            </p>
          </div>
        </div>
        {result && <SignalBadge type="semantic" value={result.level} />}
      </div>

      {/* Input */}
      <div className="space-y-2">
        <label htmlFor="transcript-input" className="block text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">
          Caller Spoken Words / Transcript
        </label>

        <textarea
          id="transcript-input"
          value={transcript}
          onChange={(e) => setTranscript(e.target.value)}
          placeholder="Paste or type caller words (e.g. 'I need you to process this 50,000 transfer immediately, do not hang up or call my supervisor')..."
          rows={3}
          className="w-full bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] rounded-2xl p-4 text-[15px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]/50 focus:outline-none focus:border-[var(--accent-blue)] transition-colors resize-y min-h-[90px]"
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
