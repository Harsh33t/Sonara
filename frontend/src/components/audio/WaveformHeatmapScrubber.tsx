import React, { useState, useRef, useCallback } from 'react';
import { Play, Pause } from 'lucide-react';
import { formatSeconds, formatProbability } from '../../lib/formatters';
import { sound } from '../../lib/soundEngine';

export interface WaveformHeatmapScrubberProps {
  duration?: number;
  history?: Array<{ end_s: number; smoothed: number }>;
  className?: string;
}

export const WaveformHeatmapScrubber: React.FC<WaveformHeatmapScrubberProps> = ({
  duration = 26.3,
  history = [],
  className = '',
}) => {
  const [currentTime, setCurrentTime] = useState<number>(duration * 0.45);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const containerRef = useRef<HTMLDivElement>(null);

  // Generate synthetic waveform bars if no fine-grained raw buffer
  const numBars = 70;
  const bars = React.useMemo(() => {
    const arr = [];
    for (let i = 0; i < numBars; i++) {
      const frac = i / numBars;
      const t = frac * duration;
      // find nearest history item or synthesize
      const nearest = history.find((h) => Math.abs(h.end_s - t) < duration / numBars);
      const risk = nearest ? nearest.smoothed : 0.2 + Math.sin(i * 0.3) * 0.15;
      const height = 0.25 + Math.abs(Math.sin(i * 0.45 + (nearest ? nearest.smoothed : 0))) * 0.65;
      arr.push({ frac, t, risk, height });
    }
    return arr;
  }, [duration, history]);

  const handleSeek = useCallback(
    (e: React.MouseEvent<HTMLDivElement> | React.TouchEvent<HTMLDivElement>) => {
      const container = containerRef.current;
      if (!container) return;

      const rect = container.getBoundingClientRect();
      const clientX = 'touches' in e ? e.touches[0].clientX : e.clientX;
      const x = Math.max(0, Math.min(rect.width, clientX - rect.left));
      const newT = (x / rect.width) * duration;

      setCurrentTime(newT);
      sound.playHapticTick();
    },
    [duration]
  );

  const currentBar = bars.find((b) => Math.abs(b.t - currentTime) < duration / numBars) || bars[0];
  const currentRisk = currentBar ? currentBar.risk : 0.2;

  return (
    <div className={`card-apple p-6 sm:p-7 space-y-4 select-none ${className}`}>
      <div className="flex items-center justify-between gap-4 pb-3 border-b border-[var(--border-hairline)]">
        <div className="flex items-center gap-3">
          <button
            onClick={() => {
              setIsPlaying(!isPlaying);
              sound.playHapticTick();
            }}
            className="w-10 h-10 rounded-2xl glass-btn-primary flex items-center justify-center cursor-pointer transition-transform active:scale-95"
            aria-label={isPlaying ? 'Pause timeline playback' : 'Play timeline playback'}
          >
            {isPlaying ? <Pause className="w-4 h-4 text-white" /> : <Play className="w-4 h-4 text-white ml-0.5" />}
          </button>
          <div>
            <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">
              Tactile Risk Waveform Slicer
            </h4>
            <div className="text-xs text-[var(--text-muted)] flex items-center gap-2 font-mono mt-0.5">
              <span>{formatSeconds(currentTime)}</span>
              <span>/</span>
              <span>{formatSeconds(duration)}</span>
            </div>
          </div>
        </div>

        {/* Current Time Slice Risk Tag */}
        <div className="text-right">
          <span className="text-[10px] uppercase font-mono text-[var(--text-muted)] block">Window Risk @ Slicer</span>
          <span
            className={`font-mono text-lg font-bold tabular-nums ${
              currentRisk >= 0.7
                ? 'text-[var(--signal-coral)]'
                : currentRisk >= 0.4
                ? 'text-[var(--signal-amber)]'
                : 'text-[var(--signal-green)]'
            }`}
          >
            {formatProbability(currentRisk)}
          </span>
        </div>
      </div>

      {/* Interactive Waveform Container */}
      <div
        ref={containerRef}
        onClick={handleSeek}
        className="relative h-24 bg-[var(--bg-canvas)] rounded-2xl border border-[var(--border-hairline)] flex items-center px-4 cursor-pointer overflow-hidden group"
      >
        {/* Risk Thermal Gradient Underlay */}
        <div className="absolute inset-0 opacity-20 pointer-events-none bg-gradient-to-r from-[var(--signal-green)] via-[var(--signal-amber)] to-[var(--signal-coral)]" />

        {/* Bars */}
        <div className="w-full flex items-center justify-between gap-1 h-16 relative z-10">
          {bars.map((bar, idx) => {
            const isPast = bar.t <= currentTime;
            const barRiskColor =
              bar.risk >= 0.7
                ? 'var(--signal-coral)'
                : bar.risk >= 0.4
                ? 'var(--signal-amber)'
                : 'var(--signal-green)';

            return (
              <div
                key={idx}
                style={{
                  height: `${bar.height * 100}%`,
                  backgroundColor: barRiskColor,
                  opacity: isPast ? 1.0 : 0.35,
                }}
                className="flex-1 min-w-[2px] rounded-full transition-all duration-75"
              />
            );
          })}
        </div>

        {/* Scrubber Playhead */}
        <div
          style={{ left: `${(currentTime / duration) * 100}%` }}
          className="absolute top-0 bottom-0 w-0.5 bg-[var(--accent-blue)] shadow-[0_0_8px_rgba(0,102,204,0.8)] z-20 pointer-events-none flex items-center justify-center"
        >
          <div className="w-3 h-3 rounded-full bg-[var(--accent-blue)] border-2 border-white shadow-md -translate-y-9" />
        </div>
      </div>

      <div className="flex items-center justify-between text-[11px] text-[var(--text-muted)] font-mono">
        <span>0.0s (Call Start)</span>
        <span>Drag playhead to inspect 400ms neural speech slices</span>
        <span>{formatSeconds(duration)} (End)</span>
      </div>
    </div>
  );
};
