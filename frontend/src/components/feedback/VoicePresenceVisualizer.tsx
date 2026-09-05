import React from 'react';

export interface VoicePresenceVisualizerProps {
  isLive?: boolean;
  className?: string;
}

export const VoicePresenceVisualizer: React.FC<VoicePresenceVisualizerProps> = ({
  isLive = false,
  className = '',
}) => {
  return (
    <div className={`relative flex items-center justify-center h-44 sm:h-52 select-none overflow-hidden ${className}`}>
      {/* Ambient background soft glow */}
      <div
        className={`absolute w-56 h-56 rounded-full blur-3xl transition-all duration-700 pointer-events-none ${
          isLive
            ? 'bg-[var(--accent-blue)] opacity-20 animate-voice-pulse'
            : 'bg-[var(--accent-blue-subtle)] opacity-40'
        }`}
      />

      {/* Outer subtle concentric ring */}
      <div
        className={`absolute w-36 h-36 rounded-full border transition-all duration-700 pointer-events-none ${
          isLive
            ? 'border-[var(--accent-blue-border)] scale-110 animate-ping opacity-30'
            : 'border-[var(--border-hairline)] opacity-60'
        }`}
      />

      {/* Waveform Bars */}
      <div className="flex items-center gap-1.5 sm:gap-2 z-10 px-6 py-4 rounded-2xl">
        {[18, 32, 54, 42, 76, 48, 64, 88, 52, 70, 38, 58, 44, 26, 16].map((baseHeight, idx) => {
          const delay = (idx * 0.1).toFixed(2);
          return (
            <div
              key={idx}
              className={`w-1 sm:w-1.5 rounded-full transition-all duration-300 ${
                isLive
                  ? 'bg-[var(--accent-blue)] opacity-90'
                  : 'bg-[var(--text-muted)] opacity-35'
              }`}
              style={{
                height: isLive ? `${Math.max(14, baseHeight * 0.7)}px` : `${Math.max(8, baseHeight * 0.25)}px`,
                animation: isLive ? `voice-bar-wave 1.4s ease-in-out infinite alternate ${delay}s` : undefined,
              }}
            />
          );
        })}
      </div>
    </div>
  );
};
