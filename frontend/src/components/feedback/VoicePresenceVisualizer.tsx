import React from 'react';

export interface VoicePresenceVisualizerProps {
  isLive?: boolean;
  riskScore?: number;
  className?: string;
}

export const VoicePresenceVisualizer: React.FC<VoicePresenceVisualizerProps> = ({
  isLive = false,
  riskScore = 0,
  className = '',
}) => {
  const isHighRisk = riskScore >= 0.7;
  const isElevated = riskScore >= 0.5 && riskScore < 0.7;

  const glowColor = isHighRisk
    ? 'var(--signal-coral)'
    : isElevated
    ? 'var(--signal-amber)'
    : 'var(--accent-blue)';

  return (
    <div className={`relative flex items-center justify-center h-44 sm:h-52 select-none overflow-hidden ${className}`}>
      {/* Ambient acoustic background halo */}
      <div
        className="absolute w-56 h-56 rounded-full blur-3xl transition-all duration-700 pointer-events-none"
        style={{
          background: glowColor,
          opacity: isLive ? 0.35 : 0.15,
          transform: isLive ? 'scale(1.15)' : 'scale(0.95)',
        }}
      />

      {/* Concentric Acoustic Diaphragm Rings */}
      <div
        className="absolute w-44 h-44 rounded-full border border-dashed transition-all duration-1000 pointer-events-none animate-spin"
        style={{
          borderColor: isLive ? `${glowColor}33` : 'var(--border-hairline)',
          animationDuration: isLive ? '16s' : '45s',
          opacity: isLive ? 0.8 : 0.4,
        }}
      />
      <div
        className="absolute w-32 h-32 rounded-full border transition-all duration-700 pointer-events-none"
        style={{
          borderColor: isLive ? `${glowColor}66` : 'var(--border-hairline)',
          transform: isLive ? 'scale(1.08)' : 'scale(1)',
          boxShadow: isLive ? `0 0 24px ${glowColor}26, inset 0 0 16px ${glowColor}1a` : 'none',
        }}
      />

      {/* Dynamic Sound Waveform Bars */}
      <div className="flex items-center gap-1.5 sm:gap-2 z-10 px-6 py-4 rounded-2xl">
        {[18, 28, 48, 38, 68, 44, 58, 82, 50, 64, 36, 52, 40, 24, 16].map((baseHeight, idx) => {
          const delay = (idx * 0.08).toFixed(2);
          return (
            <div
              key={idx}
              className="w-1 sm:w-1.5 rounded-full transition-all duration-300"
              style={{
                backgroundColor: glowColor,
                height: isLive
                  ? `${Math.max(14, baseHeight * 0.7)}px`
                  : `${Math.max(8, baseHeight * 0.28)}px`,
                animation: isLive
                  ? `voice-bar-wave 1.2s ease-in-out infinite alternate ${delay}s`
                  : `voice-bar-idle 2.6s ease-in-out infinite alternate ${delay}s`,
                boxShadow: isLive ? `0 0 8px ${glowColor}66` : undefined,
              }}
            />
          );
        })}
      </div>
    </div>
  );
};
