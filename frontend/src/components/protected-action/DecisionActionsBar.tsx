import React from 'react';
import { GlassButton } from '../buttons/GlassButton';
import { ShieldCheck, PauseCircle, PhoneCall, CheckCircle2 } from 'lucide-react';
import { useApp } from '../../app/providers';
import { RiskBand } from '../../types/kavach';

export interface DecisionActionsBarProps {
  currentBand?: RiskBand;
  onRequestChallenge: () => void;
  className?: string;
}

export const DecisionActionsBar: React.FC<DecisionActionsBarProps> = ({
  currentBand = 'unscored',
  onRequestChallenge,
  className = '',
}) => {
  const { showToast } = useApp();

  const isCritical = currentBand === 'RECOMMEND VERIFICATION';
  const isElevated = currentBand === 'ELEVATED';

  const handleHoldAction = () => {
    showToast('Protected action placed on hold. Await caller verification.', 'warn', 4500);
  };

  const handleTrustedChannel = () => {
    showToast('Out-of-band verification requested on caller registered device.', 'info', 4500);
  };

  const handleMarkReviewed = () => {
    showToast('Session recorded as reviewed by operator.', 'success', 3500);
  };

  return (
    <div className={`card-apple p-6 sm:p-7 space-y-5 ${className}`}>
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-[var(--border-hairline)]">
        <div>
          <span className="text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">Protocol</span>
          <h3 className="font-display font-semibold text-lg text-[var(--text-primary)] tracking-tight mt-0.5">
            Recommended Action
          </h3>
        </div>
      </div>

      <div className="text-sm text-[var(--text-secondary)] leading-relaxed">
        {isCritical ? (
          <p className="text-[var(--signal-coral)] font-medium">
            Sustained synthetic acoustic markers detected. Do not authorize sensitive transfers or credential updates
            without active verification.
          </p>
        ) : isElevated ? (
          <p className="text-[var(--signal-amber)] font-medium">
            Elevated synthetic probability. Continue monitoring and request verification if high-stakes actions are requested.
          </p>
        ) : (
          <p className="text-[var(--text-muted)]">
            Acoustic risk remains within normal human baseline. Proceed with standard customer authentication.
          </p>
        )}
      </div>

      {/* Action Buttons: Unified Glossy Glass System */}
      <div className="flex flex-wrap items-center gap-3 pt-2">
        <GlassButton
          variant="primary"
          icon={<ShieldCheck className="w-4 h-4" />}
          onClick={onRequestChallenge}
        >
          Request active challenge
        </GlassButton>

        <GlassButton
          variant="secondary"
          icon={<PauseCircle className="w-4 h-4 text-[var(--signal-amber)]" />}
          onClick={handleHoldAction}
        >
          Hold protected action
        </GlassButton>

        <GlassButton
          variant="secondary"
          icon={<PhoneCall className="w-4 h-4 text-[var(--accent-blue)]" />}
          onClick={handleTrustedChannel}
        >
          Verify via trusted channel
        </GlassButton>

        <div className="sm:ml-auto">
          <GlassButton
            variant="secondary"
            size="sm"
            icon={<CheckCircle2 className="w-3.5 h-3.5 text-[var(--signal-green)]" />}
            onClick={handleMarkReviewed}
          >
            Mark reviewed
          </GlassButton>
        </div>
      </div>
    </div>
  );
};
