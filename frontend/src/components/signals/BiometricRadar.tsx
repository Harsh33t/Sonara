import React, { useEffect, useRef } from 'react';

export interface BiometricRadarProps {
  score?: number; // 0 (bonafide) to 1 (synthetic)
  isActive?: boolean;
  size?: number;
  className?: string;
}

const AXES = [
  { label: 'Phase Coherence', key: 'phase' },
  { label: 'Pitch Micro-Jitter', key: 'jitter' },
  { label: 'Spectral Flux', key: 'flux' },
  { label: 'High-Freq Decay', key: 'decay' },
  { label: 'AASIST Embedding', key: 'aasist' },
];

export const BiometricRadar: React.FC<BiometricRadarProps> = ({
  score = 0,
  isActive = false,
  size = 280,
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animStateRef = useRef({
    currentValues: [0.85, 0.9, 0.88, 0.92, 0.86],
    targetValues: [0.85, 0.9, 0.88, 0.92, 0.86],
    phase: 0,
  });

  // Calculate target biometric values based on risk score
  useEffect(() => {
    const s = Math.max(0, Math.min(1, score));
    // When score is high (synthetic), axes collapse or distort
    const inv = 1 - s;
    animStateRef.current.targetValues = [
      Math.max(0.15, inv * 0.9 + 0.1), // Phase collapses
      Math.max(0.1, inv * 0.85 + 0.08), // Pitch jitter collapses
      Math.max(0.2, inv * 0.92 + 0.12), // Flux
      Math.max(0.18, inv * 0.95 + 0.05), // High-freq decay
      Math.max(0.15, inv * 0.88 + 0.1), // Embedding
    ];
  }, [score]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId: number;

    const render = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const width = size;
      const height = size;

      if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
        canvas.width = width * dpr;
        canvas.height = height * dpr;
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const state = animStateRef.current;
      state.phase += isActive ? 0.03 : 0.01;

      // Smooth lerp values
      for (let i = 0; i < state.currentValues.length; i++) {
        const breathing = isActive ? Math.sin(state.phase + i * 1.2) * 0.03 : 0;
        const target = state.targetValues[i] + breathing;
        state.currentValues[i] += (target - state.currentValues[i]) * 0.1;
      }

      const centerX = width / 2;
      const centerY = height / 2;
      const radius = width * 0.36;
      const numAxes = AXES.length;
      const angleStep = (Math.PI * 2) / numAxes;

      // Draw concentric radar web rings
      ctx.lineWidth = 1;
      [0.25, 0.5, 0.75, 1.0].forEach((ring) => {
        ctx.strokeStyle = 'rgba(128, 128, 128, 0.15)';
        ctx.beginPath();
        for (let i = 0; i < numAxes; i++) {
          const angle = i * angleStep - Math.PI / 2;
          const x = centerX + Math.cos(angle) * radius * ring;
          const y = centerY + Math.sin(angle) * radius * ring;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.stroke();
      });

      // Draw Axis lines & Labels
      ctx.fillStyle = 'rgba(128, 128, 128, 0.8)';
      ctx.font = '9px system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      for (let i = 0; i < numAxes; i++) {
        const angle = i * angleStep - Math.PI / 2;
        const x = centerX + Math.cos(angle) * radius;
        const y = centerY + Math.sin(angle) * radius;

        ctx.strokeStyle = 'rgba(128, 128, 128, 0.12)';
        ctx.beginPath();
        ctx.moveTo(centerX, centerY);
        ctx.lineTo(x, y);
        ctx.stroke();

        // Label offset
        const lx = centerX + Math.cos(angle) * (radius + 20);
        const ly = centerY + Math.sin(angle) * (radius + 20);
        ctx.fillText(AXES[i].label, lx, ly);
      }

      // Determine Polygon Color based on current score
      const isCritical = score >= 0.7;
      const isElevated = score >= 0.4 && score < 0.7;

      const strokeColor = isCritical
        ? 'rgba(181, 61, 53, 0.9)'
        : isElevated
        ? 'rgba(167, 103, 0, 0.9)'
        : 'rgba(40, 122, 77, 0.9)';

      const fillColor = isCritical
        ? 'rgba(181, 61, 53, 0.18)'
        : isElevated
        ? 'rgba(167, 103, 0, 0.18)'
        : 'rgba(40, 122, 77, 0.18)';

      // Draw Data Polygon
      ctx.beginPath();
      for (let i = 0; i < numAxes; i++) {
        const angle = i * angleStep - Math.PI / 2;
        const val = Math.max(0.1, Math.min(1.0, state.currentValues[i]));
        const px = centerX + Math.cos(angle) * radius * val;
        const py = centerY + Math.sin(angle) * radius * val;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fillStyle = fillColor;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = strokeColor;
      ctx.stroke();

      // Draw Axis Point Nodes
      for (let i = 0; i < numAxes; i++) {
        const angle = i * angleStep - Math.PI / 2;
        const val = Math.max(0.1, Math.min(1.0, state.currentValues[i]));
        const px = centerX + Math.cos(angle) * radius * val;
        const py = centerY + Math.sin(angle) * radius * val;

        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = strokeColor;
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = '#FFFFFF';
        ctx.stroke();
      }

      ctx.restore();
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [isActive, score, size]);

  return (
    <div className={`relative flex flex-col items-center justify-center select-none ${className}`}>
      <canvas
        ref={canvasRef}
        style={{ width: size, height: size }}
        className="block"
      />
    </div>
  );
};
