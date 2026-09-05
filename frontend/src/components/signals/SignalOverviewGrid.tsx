import React from 'react';
import { Mic, Fingerprint, ShieldAlert } from 'lucide-react';
import { formatProbability, formatSeconds } from '../../lib/formatters';
import { ChunkResult, SemanticResponse } from '../../types/sonara';
import { BorderGlow } from '../ui/BorderGlow';

export interface SignalOverviewGridProps {
  lastChunk?: ChunkResult | null;
  peakRisk?: number | null;
  speechDuration?: number | null;
  windowCount?: number | null;
  semanticData?: SemanticResponse | null;
  className?: string;
}

export const SignalOverviewGrid: React.FC<SignalOverviewGridProps> = ({
  lastChunk,
  peakRisk,
  speechDuration,
  windowCount,
  semanticData,
  className = '',
}) => {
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
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full bg-[var(--bg-surface)] rounded-[20px]">
          {/* Header */}
          <div>
            <div className="flex items-center justify-between gap-3 mb-3">
              <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                Acoustic Signal
              </span>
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
                isSpoofHigh
                  ? 'text-[var(--signal-coral)]'
                  : isSpoofElevated
                  ? 'text-[var(--signal-amber)]'
                  : 'text-[var(--text-primary)]'
              }`}
            >
              {currentRisk !== null ? formatProbability(currentRisk) : '0.0%'}
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-medium">
              {currentRisk === null
                ? 'Calibrated human baseline'
                : isSpoofHigh
                ? 'Verification strongly recommended'
                : isSpoofElevated
                ? 'Elevated synthetic markers'
                : 'Acoustics within bonafide range'}
            </div>
          </div>

          {/* Aligned Key-Value Footer */}
          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] space-y-1.5 font-mono">
            <div className="flex justify-between">
              <span>Peak sustained:</span>
              <span className="text-[var(--text-primary)] font-semibold tabular-nums">
                {peakRisk != null ? formatProbability(peakRisk) : '0.0%'}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Speech analysed:</span>
              <span className="text-[var(--text-secondary)] tabular-nums">
                {formatSeconds(speechDuration ?? 0)} ({windowCount ?? 0} windows)
              </span>
            </div>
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
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full bg-[var(--bg-surface)] rounded-[20px]">
          {/* Header */}
          <div>
            <div className="flex items-center justify-between gap-3 mb-3">
              <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                Biometric Match
              </span>
              <div className="w-7 h-7 rounded-lg bg-[var(--border-subtle)] flex items-center justify-center text-[var(--text-muted)]">
                <Fingerprint className="w-3.5 h-3.5" />
              </div>
            </div>
            <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">
              Identity Consistency
            </h3>
            <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed min-h-[32px]">
              Continuous biometric verification against registered caller voiceprint.
            </p>
          </div>

          {/* Hero Value Block (Symmetric Height & Typography) */}
          <div className="my-6 space-y-1.5">
            <div className="font-mono text-4xl sm:text-5xl font-semibold tracking-tight text-[var(--text-muted)]">
              Unenrolled
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-medium">
              Caller not registered in biometric vault
            </div>
          </div>

          {/* Aligned Key-Value Footer */}
          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] space-y-1.5 font-mono">
            <div className="flex justify-between">
              <span>Voiceprint match:</span>
              <span className="text-[var(--text-secondary)]">Unavailable</span>
            </div>
            <div className="flex justify-between">
              <span>Biometric passband:</span>
              <span className="text-[var(--text-secondary)]">Passive inspection</span>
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
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full bg-[var(--bg-surface)] rounded-[20px]">
          {/* Header */}
          <div>
            <div className="flex items-center justify-between gap-3 mb-3">
              <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider">
                Intent &amp; Coercion
              </span>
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
                isSemanticHigh
                  ? 'text-[var(--signal-coral)]'
                  : isSemanticElevated
                  ? 'text-[var(--signal-amber)]'
                  : 'text-[var(--text-primary)]'
              }`}
            >
              {semanticLevel === 'none' ? 'Normal' : semanticLevel}
            </div>
            <div className="text-xs text-[var(--text-secondary)] font-medium">
              {semanticLevel === 'none'
                ? 'No coercive language observed'
                : `${semanticLevel} social engineering risk`}
            </div>
          </div>

          {/* Aligned Key-Value Footer */}
          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] space-y-1.5 font-mono">
            <div className="flex justify-between">
              <span>Intent severity:</span>
              <span className="text-[var(--text-primary)] font-semibold capitalize">
                {semanticLevel}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Flagged families:</span>
              <span className="text-[var(--text-secondary)] truncate max-w-[160px]">
                {semanticData?.patterns?.families?.length
                  ? semanticData.patterns.families.join(', ')
                  : '0 families flagged'}
              </span>
            </div>
          </div>
        </div>
      </BorderGlow>
    </div>
  );
};
