import React from 'react';
import { RiskBand, ChallengeVerdict, SemanticLevel } from '../../types/sonara';

export interface SignalBadgeProps {
  type: 'band' | 'challenge' | 'semantic';
  value?: RiskBand | ChallengeVerdict | SemanticLevel | string | null;
  className?: string;
  variant?: 'pro' | 'pill';
}

export const SignalBadge: React.FC<SignalBadgeProps> = ({
  type,
  value,
  className = '',
  variant = 'pro',
}) => {
  const isPill = variant === 'pill';
  const radius = isPill ? 'rounded-full' : 'rounded-[5px]';
  const textStyle = isPill ? 'text-xs font-medium tracking-tight' : 'font-mono text-[10.5px] font-medium tracking-wide uppercase';
  const pipStyle = isPill ? 'rounded-full' : 'rounded-[1.5px]';

  if (type === 'band') {
    switch (value) {
      case 'NO ACTION':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-green-bg)] text-[var(--signal-green)] border border-[var(--badge-green-border)] ${className}`}
          >
            <span className={`w-1.5 h-1.5 ${pipStyle} bg-[var(--signal-green)]`} />
            <span>Bonafide Verified</span>
          </span>
        );
      case 'ELEVATED':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)] ${className}`}
          >
            <span className={`w-1.5 h-1.5 ${pipStyle} bg-[var(--signal-amber)]`} />
            <span>Elevated Risk</span>
          </span>
        );
      case 'RECOMMEND VERIFICATION':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)] ${className}`}
          >
            <span className={`w-1.5 h-1.5 ${pipStyle} bg-[var(--signal-coral)] animate-pulse`} />
            <span>Intercept Required</span>
          </span>
        );
      default:
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--bg-surface-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)] ${className}`}
          >
            <span className={`w-1.5 h-1.5 ${pipStyle} bg-[var(--accent-blue)]`} />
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
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-green-bg)] text-[var(--signal-green)] border border-[var(--badge-green-border)] ${className}`}
          >
            <span className={`w-1.5 h-1.5 ${pipStyle} bg-[var(--signal-green)]`} />
            <span>Challenge Passed</span>
          </span>
        );
      case 'SUSPICIOUS':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)] ${className}`}
          >
            <span className={`w-1.5 h-1.5 ${pipStyle} bg-[var(--signal-amber)]`} />
            <span>Latency Deviation</span>
          </span>
        );
      case 'FAILED':
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)] ${className}`}
          >
            <span className={`w-1.5 h-1.5 ${pipStyle} bg-[var(--signal-coral)]`} />
            <span>Challenge Failed</span>
          </span>
        );
      default:
        return (
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--bg-surface-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)] ${className}`}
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
          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-green-bg)] text-[var(--signal-green)] border border-[var(--badge-green-border)] ${className}`}
        >
          <span>Nominal Intent</span>
        </span>
      );
    case 'notable':
    case 'elevated':
      return (
        <span
          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)] ${className}`}
        >
          <span>Social Engineering Alert</span>
        </span>
      );
    case 'high':
      return (
        <span
          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)] ${className}`}
        >
          <span>Coercion Extracted</span>
        </span>
      );
    default:
      return (
        <span
          className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 ${radius} ${textStyle} bg-[var(--bg-surface-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)] ${className}`}
        >
          <span>Not Analyzed</span>
        </span>
      );
  }
};
