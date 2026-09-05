import React from 'react';
import { RiskBand, ChallengeVerdict, SemanticLevel } from '../../types/sonara';

export interface SignalBadgeProps {
  type: 'band' | 'challenge' | 'semantic';
  value?: RiskBand | ChallengeVerdict | SemanticLevel | string | null;
  className?: string;
}

export const SignalBadge: React.FC<SignalBadgeProps> = ({ type, value, className = '' }) => {
  if (type === 'band') {
    switch (value) {
      case 'NO ACTION':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-green-bg)] text-[var(--badge-green-text)] border border-[var(--badge-green-border)] tracking-tight ${className}`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-green)] ring-2 ring-[var(--signal-green)]/20" />
            <span>Bonafide Authenticity</span>
          </span>
        );
      case 'ELEVATED':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-amber-bg)] text-[var(--badge-amber-text)] border border-[var(--badge-amber-border)] tracking-tight ${className}`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-amber)] ring-2 ring-[var(--signal-amber)]/20" />
            <span>Elevated Risk</span>
          </span>
        );
      case 'RECOMMEND VERIFICATION':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-coral-bg)] text-[var(--badge-coral-text)] border border-[var(--badge-coral-border)] tracking-tight ${className}`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-coral)] ring-2 ring-[var(--signal-coral)]/20" />
            <span>Verification Recommended</span>
          </span>
        );
      default:
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--btn-secondary-bg)] text-[var(--text-secondary)] border border-[var(--border-hairline)] tracking-tight ${className}`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent-blue)]" />
            <span>Standby</span>
          </span>
        );
    }
  }

  if (type === 'challenge') {
    switch (value) {
      case 'PASSED':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-green-bg)] text-[var(--badge-green-text)] border border-[var(--badge-green-border)] tracking-tight ${className}`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-green)]" />
            <span>Challenge Passed</span>
          </span>
        );
      case 'SUSPICIOUS':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-amber-bg)] text-[var(--badge-amber-text)] border border-[var(--badge-amber-border)] tracking-tight ${className}`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-amber)]" />
            <span>Suspicious Latency</span>
          </span>
        );
      case 'FAILED':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-coral-bg)] text-[var(--badge-coral-text)] border border-[var(--badge-coral-border)] tracking-tight ${className}`}
          >
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-coral)]" />
            <span>Challenge Failed</span>
          </span>
        );
      default:
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--border-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)] tracking-tight ${className}`}
          >
            <span>No Active Challenge</span>
          </span>
        );
    }
  }

  switch (value) {
    case 'none':
      return (
        <span
          className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-green-bg)] text-[var(--badge-green-text)] border border-[var(--badge-green-border)] tracking-tight ${className}`}
        >
          <span>Low Request Risk</span>
        </span>
      );
    case 'notable':
    case 'elevated':
      return (
        <span
          className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-amber-bg)] text-[var(--badge-amber-text)] border border-[var(--badge-amber-border)] tracking-tight ${className}`}
        >
          <span>Elevated Request Risk</span>
        </span>
      );
    case 'high':
      return (
        <span
          className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-coral-bg)] text-[var(--badge-coral-text)] border border-[var(--badge-coral-border)] tracking-tight ${className}`}
        >
          <span>High Request Risk</span>
        </span>
      );
    default:
      return (
        <span
          className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--border-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)] tracking-tight ${className}`}
        >
          <span>Not Analysed</span>
        </span>
      );
  }
};
