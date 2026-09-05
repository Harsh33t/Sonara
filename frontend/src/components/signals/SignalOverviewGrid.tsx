import React from 'react';
import { Mic, UserX, FileText } from 'lucide-react';
import { SignalBadge } from '../feedback/SignalBadge';
import { formatProbability, formatSeconds } from '../../lib/formatters';
import { ChunkResult, SemanticResponse } from '../../types/kavach';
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
  const currentBand = lastChunk?.band ?? 'unscored';

  return (
    <div className={`grid grid-cols-1 md:grid-cols-3 gap-5 sm:gap-6 ${className}`}>
      {/* 1. Voice Artifacts Signal */}
      <BorderGlow
        borderRadius={20}
        glowRadius={32}
        glowIntensity={0.85}
        colors={['#0066CC', '#087F91', '#287A4D']}
        className="h-full"
      >
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full">
          <div>
            <div className="flex items-center justify-between gap-3 mb-4">
              <span className="text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">Acoustic Signal</span>
              <div className="w-7 h-7 rounded-lg bg-[var(--accent-blue-subtle)] flex items-center justify-center text-[var(--accent-blue)]">
                <Mic className="w-3.5 h-3.5" />
              </div>
            </div>
            <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">Voice Spoofing Evidence</h3>
            <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed">
              Neural feature extraction &amp; calibrated probability over 4-second speech windows.
            </p>
          </div>

          <div className="my-6">
            <div className="flex items-baseline gap-2">
              <span className="font-mono text-4xl sm:text-5xl font-semibold tabular-nums text-[var(--text-primary)]">
                {formatProbability(currentRisk)}
              </span>
            </div>
            <div className="mt-3">
              <SignalBadge type="band" value={currentBand} />
            </div>
          </div>

          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] space-y-1 font-mono">
            <div className="flex justify-between">
              <span>Peak sustained:</span>
              <span className="text-[var(--text-secondary)] tabular-nums">{formatProbability(peakRisk)}</span>
            </div>
            <div className="flex justify-between">
              <span>Speech analysed:</span>
              <span className="text-[var(--text-secondary)] tabular-nums">
                {formatSeconds(speechDuration)} ({windowCount ?? 0} windows)
              </span>
            </div>
          </div>
        </div>
      </BorderGlow>

      {/* 2. Identity Consistency Signal (Honest Unavailable State) */}
      <BorderGlow
        borderRadius={20}
        glowRadius={32}
        glowIntensity={0.65}
        colors={['#515154', '#86868B', '#A7B0BA']}
        className="h-full opacity-95"
      >
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full">
          <div>
            <div className="flex items-center justify-between gap-3 mb-4">
              <span className="text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">Biometric Match</span>
              <div className="w-7 h-7 rounded-lg bg-[var(--border-subtle)] flex items-center justify-center text-[var(--text-muted)]">
                <UserX className="w-3.5 h-3.5" />
              </div>
            </div>
            <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">Identity Consistency</h3>
            <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed">
              Biometric verification against registered caller voiceprint.
            </p>
          </div>

          <div className="my-6 space-y-2">
            <div className="text-base font-medium text-[var(--text-muted)]">No Enrolled Voiceprint</div>
            <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-mono bg-[var(--border-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)] uppercase tracking-wider">
              Enrollment unavailable
            </span>
          </div>

          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] leading-relaxed">
            Caller is not enrolled in the biometric registry. This is not a match and not a mismatch.
          </div>
        </div>
      </BorderGlow>

      {/* 3. Request Analysis Signal (Semantic & Social Engineering) */}
      <BorderGlow
        borderRadius={20}
        glowRadius={32}
        glowIntensity={0.85}
        colors={['#A76700', '#B53D35', '#087F91']}
        className="h-full"
      >
        <div className="p-6 sm:p-7 flex flex-col justify-between h-full">
          <div>
            <div className="flex items-center justify-between gap-3 mb-4">
              <span className="text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">Intent &amp; Urgency</span>
              <div className="w-7 h-7 rounded-lg bg-[var(--badge-amber-bg)] flex items-center justify-center text-[var(--signal-amber)]">
                <FileText className="w-3.5 h-3.5" />
              </div>
            </div>
            <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight">Request Risk Analysis</h3>
            <p className="text-xs text-[var(--text-muted)] mt-1 leading-relaxed">
              Linguistic markers for coercion, wire pressure, and credential requests.
            </p>
          </div>

          <div className="my-6">
            <div className="text-xl font-semibold text-[var(--text-primary)] capitalize tracking-tight">
              {semanticData?.level ? `${semanticData.level} Request Risk` : 'No Transcript Analysed'}
            </div>
            <div className="mt-3">
              <SignalBadge type="semantic" value={semanticData?.level ?? null} />
            </div>
          </div>

          <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] leading-relaxed">
            {semanticData?.patterns?.families?.length ? (
              <span className="text-[var(--signal-amber)] font-mono text-xs">
                Markers: {semanticData.patterns.families.join(', ')}
              </span>
            ) : (
              <span>Describes caller request intent; does not assess acoustic synthesis.</span>
            )}
          </div>
        </div>
      </BorderGlow>
    </div>
  );
};
