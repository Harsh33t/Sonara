import React from 'react';
import { Mic, Fingerprint, ShieldAlert, Loader2 } from 'lucide-react';
import { formatProbability, formatSeconds } from '../../lib/formatters';
import { ChunkResult, SemanticResponse } from '../../types/sonara';
import { BorderGlow } from '../ui/BorderGlow';

export interface SignalOverviewGridProps {
  lastChunk?: ChunkResult | null;
  peakRisk?: number | null;
  speechDuration?: number | null;
  windowCount?: number | null;
  semanticData?: SemanticResponse | null;
  isActive?: boolean;
  isMicActive?: boolean;
  isUploading?: boolean;
  className?: string;
}

export const SignalOverviewGrid: React.FC<SignalOverviewGridProps> = ({
  lastChunk,
  peakRisk,
  speechDuration,
  windowCount = 0,
  semanticData,
  isActive = false,
  isMicActive = false,
  isUploading = false,
  className = '',
}) => {
  const hasHistory = (windowCount ?? 0) > 0 || lastChunk !== null;
  const isSessionActive = isActive || isMicActive || isUploading || hasHistory || semanticData !== null;
  const currentRisk = lastChunk?.smoothed ?? null;
  // These must track kavach.serving.engine.BANDS (0.70 elevated, 0.90 verify). They read
  // 0.5/0.7 here while RiskTrajectoryChart already read 0.7/0.9, so the same call could
  // be amber on the chart and red on the cards beside it.
  const isSpoofHigh = (currentRisk ?? 0) >= 0.9;
  const isSpoofElevated = (currentRisk ?? 0) >= 0.7 && (currentRisk ?? 0) < 0.9;

  const semanticLevel = semanticData?.level || 'none';
  const isSemanticHigh = semanticLevel === 'high';
  const isSemanticElevated = semanticLevel === 'elevated';

  return (
    <div className={`grid grid-cols-1 md:grid-cols-3 gap-5 sm:gap-6 ${className}`}>
      {/* ─── Card 1: Acoustic Spoofing Evidence ─────────────────────── */}
      <BorderGlow
        borderRadius={20}
        glowRadius={32}
        glowIntensity={0.75}
        colors={['#0066CC', '#087F91', '#287A4D']}
        className="h-full"
      >
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full bg-transparent rounded-[20px]">
          {/* Header */}
          <div>
            <div className="flex items-center justify-between gap-3 mb-3">
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                  Acoustic Signal
                </span>
                {isMicActive ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)]">
                    <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-coral)] animate-ping" />
                    {lastChunk ? `Window #${(lastChunk.index ?? 0) + 1}` : 'Buffering...'}
                  </span>
                ) : isUploading ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--accent-blue-subtle)] text-[var(--accent-blue)] border border-[var(--accent-blue)]/20">
                    <Loader2 className="w-2.5 h-2.5 animate-spin" />
                    Scoring...
                  </span>
                ) : hasHistory ? (
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--border-subtle)] text-[var(--text-muted)]">
                    {windowCount} windows evaluated
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--border-subtle)] text-[var(--text-muted)]">
                    Standby
                  </span>
                )}
              </div>
              <div className="w-7 h-7 rounded-lg bg-[var(--accent-blue-subtle)] flex items-center justify-center text-[var(--accent-blue)]">
                <Mic className="w-3.5 h-3.5" />
              </div>
            </div>
            <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">
              Voice Spoofing Evidence
            </h3>
            <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed min-h-[32px]">
              Neural feature extraction &amp; calibrated probability over 4-second speech windows.
            </p>
          </div>

          {/* Hero Value Block (Symmetric Height & Typography) */}
          <div className="my-6 space-y-1.5">
            <div
              className={`font-mono text-4xl sm:text-5xl font-semibold tabular-nums tracking-tight ${
                isUploading
                  ? 'text-[var(--accent-blue)]'
                  : isMicActive && currentRisk === null
                  ? 'text-[var(--accent-blue)]'
                  : currentRisk === null
                  ? 'text-[var(--text-muted)]'
                  : isSpoofHigh
                  ? 'text-[var(--signal-coral)]'
                  : isSpoofElevated
                  ? 'text-[var(--signal-amber)]'
                  : 'text-[var(--signal-green)]'
              }`}
            >
              {isUploading
                ? 'Scoring...'
                : isMicActive && currentRisk === null
                ? 'Buffering...'
                : currentRisk !== null
                ? formatProbability(currentRisk)
                : 'Standby'}
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-medium">
              {isUploading
                ? 'Evaluating neural acoustic embeddings...'
                : isMicActive && currentRisk === null
                ? 'Accumulating initial 4.0s speech window'
                : currentRisk === null
                ? 'Awaiting active speech stream'
                : isSpoofHigh
                ? 'Verification strongly recommended'
                : isSpoofElevated
                ? 'Elevated synthetic markers'
                : 'Acoustic baseline bonafide'}
            </div>
          </div>

          {/* Aligned Key-Value Footer */}
          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] space-y-1.5 font-mono">
            <div className="flex justify-between">
              <span>Peak sustained:</span>
              <span className="text-[var(--text-primary)] font-semibold tabular-nums">
                {peakRisk != null ? formatProbability(peakRisk) : isSessionActive && hasHistory ? '0.0%' : '—'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Speech analysed:</span>
              <span className="text-[var(--text-secondary)] tabular-nums">
                {speechDuration != null && speechDuration > 0
                  ? `${formatSeconds(speechDuration)} (${windowCount ?? 0} windows)`
                  : isMicActive
                  ? 'Recording live stream...'
                  : '0.0s (0 windows)'}
              </span>
            </div>
            {lastChunk?.eer_tier && (
              <div className="flex justify-between">
                <span>Precision tier:</span>
                <span className="text-[var(--accent-blue)] font-semibold truncate max-w-[180px]" title={lastChunk.eer_tier}>
                  {lastChunk.eer_tier.split(' - ')[1] || lastChunk.eer_tier}
                </span>
              </div>
            )}
            {lastChunk?.confidence != null && (
              <div className="flex justify-between">
                <span>Confidence / Evidence:</span>
                <span className="text-[var(--text-primary)] font-semibold tabular-nums">
                  {formatProbability(lastChunk.confidence)} {lastChunk.evidence_db != null ? `(${lastChunk.evidence_db > 0 ? '+' : ''}${lastChunk.evidence_db} dB)` : ''}
                </span>
              </div>
            )}
          </div>
        </div>
      </BorderGlow>

      {/* ─── Card 2: Identity Consistency ───────────────────────────── */}
      <BorderGlow
        borderRadius={20}
        glowRadius={32}
        glowIntensity={0.65}
        colors={['#515154', '#86868B', '#A7B0BA']}
        className="h-full"
      >
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full bg-transparent rounded-[20px]">
          {/* Header */}
          <div>
            <div className="flex items-center justify-between gap-3 mb-3">
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                  Identity Vault
                </span>
                <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--border-subtle)] text-[var(--text-muted)]">
                  {isSessionActive ? 'Zero-Enrollment' : 'Passive'}
                </span>
              </div>
              <div className="w-7 h-7 rounded-lg bg-[var(--border-subtle)] flex items-center justify-center text-[var(--text-muted)]">
                <Fingerprint className="w-3.5 h-3.5" />
              </div>
            </div>
            <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">
              Passive Biometric Passband
            </h3>
            <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed min-h-[32px]">
              Zero-enrollment passive acoustic inspection (Enrollment Module Standby).
            </p>
          </div>

          {/* Hero Value Block (Symmetric Height & Typography) */}
          <div className="my-6 space-y-1.5">
            <div className="font-mono text-4xl sm:text-5xl font-semibold tracking-tight text-[var(--text-muted)]">
              {isSessionActive ? 'Unenrolled' : 'Standby'}
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-medium">
              {isSessionActive ? 'Caller not registered in biometric vault' : 'Biometric vault ready for session'}
            </div>
          </div>

          {/* Aligned Key-Value Footer */}
          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] space-y-1.5 font-mono">
            <div className="flex justify-between">
              <span>Voiceprint match:</span>
              <span className="text-[var(--text-secondary)]">
                {isSessionActive ? 'Not enrolled' : 'Unavailable'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Biometric passband:</span>
              <span className="text-[var(--text-secondary)]">
                {isSessionActive ? 'Passive monitoring' : 'Standby'}
              </span>
            </div>
          </div>
        </div>
      </BorderGlow>

      {/* ─── Card 3: Request Intent & Social Engineering ────────────── */}
      <BorderGlow
        borderRadius={20}
        glowRadius={32}
        glowIntensity={0.75}
        colors={['#A76700', '#B53D35', '#087F91']}
        className="h-full"
      >
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full bg-transparent rounded-[20px]">
          {/* Header */}
          <div>
            <div className="flex items-center justify-between gap-3 mb-3">
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                  Intent &amp; Coercion
                </span>
                {isUploading ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)]">
                    <Loader2 className="w-2.5 h-2.5 animate-spin" />
                    Transcribing...
                  </span>
                ) : semanticData ? (
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--border-subtle)] text-[var(--text-muted)]">
                    NLP Evaluated
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[var(--border-subtle)] text-[var(--text-muted)]">
                    Standby
                  </span>
                )}
              </div>
              <div className="w-7 h-7 rounded-lg bg-[var(--badge-amber-bg)] flex items-center justify-center text-[var(--signal-amber)]">
                <ShieldAlert className="w-3.5 h-3.5" />
              </div>
            </div>
            <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">
              Request Risk Analysis
            </h3>
            <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed min-h-[32px]">
              Linguistic analysis for coercion, wire pressure, and credential interception.
            </p>
          </div>

          {/* Hero Value Block (Symmetric Height & Typography) */}
          <div className="my-6 space-y-1.5">
            <div
              className={`font-mono text-4xl sm:text-5xl font-semibold tracking-tight capitalize ${
                isUploading
                  ? 'text-[var(--signal-amber)]'
                  : !semanticData
                  ? 'text-[var(--text-muted)]'
                  : isSemanticHigh
                  ? 'text-[var(--signal-coral)]'
                  : isSemanticElevated
                  ? 'text-[var(--signal-amber)]'
                  : 'text-[var(--signal-green)]'
              }`}
            >
              {isUploading
                ? 'Transcribing...'
                : !semanticData
                ? 'Standby'
                : semanticLevel === 'none'
                ? 'Clean'
                : semanticLevel}
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-medium">
              {isUploading
                ? 'Analyzing speech transcript with NLP classifier...'
                : !semanticData
                ? 'Awaiting speech transcription'
                : semanticLevel === 'none'
                ? 'No coercive language observed'
                : `${semanticLevel} social engineering risk`}
            </div>
          </div>

          {/* Aligned Key-Value Footer */}
          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] space-y-1.5 font-mono">
            <div className="flex justify-between">
              <span>Intent severity:</span>
              <span className="text-[var(--text-primary)] font-semibold capitalize">
                {isUploading ? 'Evaluating...' : !semanticData ? 'Standby' : semanticLevel}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Flagged families:</span>
              <span className="text-[var(--text-secondary)] truncate max-w-[160px]">
                {semanticData?.patterns?.families?.length
                  ? semanticData.patterns.families.join(', ')
                  : semanticData
                  ? '0 families flagged'
                  : 'None'}
              </span>
            </div>
          </div>
        </div>
      </BorderGlow>
    </div>
  );
};
