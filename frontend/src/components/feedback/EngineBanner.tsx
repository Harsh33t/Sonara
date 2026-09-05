import React from 'react';
import { useApp } from '../../app/providers';
import { ShieldAlert, RefreshCw } from 'lucide-react';

export const EngineBanner: React.FC = () => {
  const { health, healthLoading, healthError, refreshHealth } = useApp();

  if (healthLoading && !health) {
    return (
      <div
        role="status"
        className="w-full bg-surface-subtle/50 border-b border-divider px-6 py-2.5 flex items-center justify-between text-xs font-mono text-text-muted transition-colors"
      >
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-amber-caution animate-pulse" aria-hidden="true" />
          <span>Connecting to Sonara engine...</span>
        </div>
      </div>
    );
  }

  if (healthError || health?.status !== 'ready') {
    return (
      <div
        role="alert"
        className="w-full bg-coral-urgent/10 border-b border-coral-urgent/30 px-6 py-2.5 flex items-center justify-between text-xs font-mono text-coral-urgent transition-colors"
      >
        <div className="flex items-center gap-2.5">
          <ShieldAlert className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
          <span>
            <strong>Protection engine unavailable:</strong>{' '}
            {health?.detail || healthError || 'Model or calibrator not loaded.'}
          </span>
        </div>
        <button
          onClick={refreshHealth}
          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-coral-urgent/20 hover:bg-coral-urgent/30 text-text-primary text-xs transition-colors cursor-pointer"
        >
          <RefreshCw className="w-3 h-3" />
          <span>Retry</span>
        </button>
      </div>
    );
  }

  return (
    <div
      role="status"
      className="w-full bg-success-green/[0.04] border-b border-success-green/20 px-6 py-2 flex items-center justify-between text-xs font-mono text-text-secondary"
    >
      <div className="flex items-center gap-2 overflow-hidden text-ellipsis whitespace-nowrap">
        <span className="w-2 h-2 rounded-full bg-success-green" aria-hidden="true" />
        <span className="text-success-green font-medium">Protection active</span>
        <span className="text-text-muted hidden sm:inline">&middot;</span>
        <span className="text-text-muted hidden sm:inline">
          Checkpoint <strong className="text-text-primary font-normal">{health.checkpoint}</strong>
        </span>
        <span className="text-text-muted hidden md:inline">
          (Epoch <span className="tabular">{health.epoch}</span>, Calibrator{' '}
          <span className="text-text-primary">{health.calibrator}</span>)
        </span>
      </div>

      <div className="flex items-center gap-3 flex-shrink-0">
        <span className="text-text-muted text-[11px] hidden lg:inline">
          In-domain EER:{' '}
          <span className="text-text-secondary tabular">
            {health.dev_eer != null ? (health.dev_eer * 100).toFixed(2) + '%' : '—'}
          </span>
        </span>
      </div>
    </div>
  );
};
