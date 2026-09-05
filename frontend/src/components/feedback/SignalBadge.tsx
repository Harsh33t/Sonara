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
}) => {
  const baseBadge = `inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-[5px] text-[11px] font-mono uppercase tracking-wider font-semibold border transition-all ${className}`;
  const pipStyle = 'w-1.5 h-1.5 rounded-full flex-shrink-0';

  if (type === 'band') {
    switch (value) {
      case 'NO ACTION':
        return (
          <span className={`${baseBadge} bg-[var(--badge-green-bg)] text-[var(--signal-green)] border border-[var(--badge-green-border)]`}>
            <span className={`${pipStyle} bg-[var(--signal-green)]`} />
            <span>Bonafide Verified</span>
          </span>
        );
      case 'ELEVATED':
        return (
          <span className={`${baseBadge} bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)]`}>
            <span className={`${pipStyle} bg-[var(--signal-amber)]`} />
            <span>Elevated Risk</span>
          </span>
        );
      case 'RECOMMEND VERIFICATION':
        return (
          <span className={`${baseBadge} bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)]`}>
            <span className={`${pipStyle} bg-[var(--signal-coral)] animate-pulse`} />
            <span>Intercept Required</span>
          </span>
        );
      default:
        return (
          <span className={`${baseBadge} bg-[var(--bg-surface-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)]`}>
            <span className={`${pipStyle} bg-[var(--accent-blue)]`} />
            <span>Standby</span>
          </span>
        );
    }
  }

  if (type === 'challenge') {
    switch (value) {
      case 'PASSED':
        return (
          <span className={`${baseBadge} bg-[var(--badge-green-bg)] text-[var(--signal-green)] border border-[var(--badge-green-border)]`}>
            <span className={`${pipStyle} bg-[var(--signal-green)]`} />
            <span>Challenge Passed</span>
          </span>
        );
      case 'SUSPICIOUS':
        return (
          <span className={`${baseBadge} bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)]`}>
            <span className={`${pipStyle} bg-[var(--signal-amber)]`} />
            <span>Latency Deviation</span>
          </span>
        );
      case 'FAILED':
        return (
          <span className={`${baseBadge} bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)]`}>
            <span className={`${pipStyle} bg-[var(--signal-coral)]`} />
            <span>Challenge Failed</span>
          </span>
        );
      default:
        return (
          <span className={`${baseBadge} bg-[var(--bg-surface-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)]`}>
            <span>No Active Challenge</span>
          </span>
        );
    }
  }

  switch (value) {
    case 'none':
      return (
        <span className={`${baseBadge} bg-[var(--badge-green-bg)] text-[var(--signal-green)] border border-[var(--badge-green-border)]`}>
          <span>Nominal Intent</span>
        </span>
      );
    case 'notable':
    case 'elevated':
      return (
        <span className={`${baseBadge} bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)]`}>
          <span>Social Engineering Alert</span>
        </span>
      );
    case 'high':
      return (
        <span className={`${baseBadge} bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)]`}>
          <span>Coercion Extracted</span>
        </span>
      );
    default:
      return (
        <span className={`${baseBadge} bg-[var(--bg-surface-subtle)] text-[var(--text-muted)] border border-[var(--border-hairline)]`}>
          <span>Not Analyzed</span>
        </span>
      );
  }
};
