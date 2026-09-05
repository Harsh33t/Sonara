import React, { useEffect, useState } from 'react';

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
  const [phase, setPhase] = useState(0);

  useEffect(() => {
    let animId: number;
    let lastTime = performance.now();

    const update = (now: number) => {
      const delta = (now - lastTime) / 1000;
      lastTime = now;
      setPhase((prev) => (prev + delta * (isLive ? 3.5 : 1.2)) % (Math.PI * 20));
      animId = requestAnimationFrame(update);
    };

    animId = requestAnimationFrame(update);
    return () => cancelAnimationFrame(animId);
  }, [isLive]);

  const isHighRisk = riskScore >= 0.7;
  const isElevated = riskScore >= 0.5 && riskScore < 0.7;

  const color = isHighRisk
    ? 'var(--signal-coral)'
    : isElevated
    ? 'var(--signal-amber)'
    : 'var(--accent-blue)';

  // 60-point clean smooth sound wave
  const points = 60;
  const width = 360;
  const height = 90;
  const midY = height / 2;

  const pathD = Array.from({ length: points }).map((_, i) => {
    const normX = i / (points - 1);
    const x = normX * width;
    const windowEnv = Math.sin(normX * Math.PI); // Windowing to zero at edges

    let yOffset = 0;
    if (isLive) {
      const f1 = Math.sin(normX * 12 + phase * 2);
      const f2 = Math.sin(normX * 24 - phase * 3) * 0.4;
      yOffset = (f1 + f2) * 26 * windowEnv;
    } else {
      const f1 = Math.sin(normX * 8 + phase);
      const f2 = Math.sin(normX * 16 - phase * 0.5) * 0.25;
      yOffset = (f1 + f2) * 10 * windowEnv;
    }

    const y = midY + yOffset;
    return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
  }).join(' ');

  return (
    <div className={`relative flex items-center justify-center h-28 w-full select-none ${className}`}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-full max-w-sm overflow-visible"
        preserveAspectRatio="none"
      >
        {/* Subtle center baseline */}
        <line
          x1="0"
          y1={midY}
          x2={width}
          y2={midY}
          stroke="var(--border-hairline)"
          strokeDasharray="2,4"
          strokeOpacity="0.6"
        />

        {/* Clean, smooth sound wave */}
        <path
          d={pathD}
          fill="none"
          stroke={color}
          strokeWidth={isLive ? 2.2 : 1.75}
          strokeLinecap="round"
          strokeLinejoin="round"
          className="transition-colors duration-300"
        />
      </svg>
    </div>
  );
};

export default VoicePresenceVisualizer;
