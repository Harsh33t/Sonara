import React, { useEffect, useRef } from 'react';

export interface SpectralWaterfallProps {
  isActive?: boolean;
  score?: number; // 0 to 1
  height?: number;
  className?: string;
  analyserNode?: AnalyserNode | null;
}

export const SpectralWaterfall: React.FC<SpectralWaterfallProps> = ({
  isActive = false,
  score = 0,
  height = 140,
  className = '',
  analyserNode = null,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stateRef = useRef({
    history: [] as number[][],
    phase: 0,
    artifactTime: 0,
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId: number;
    const numBins = 64;
    const freqData = new Uint8Array(numBins);

    const render = () => {
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const rect = canvas.getBoundingClientRect();
      const width = rect.width || 400;

      if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
        canvas.width = width * dpr;
        canvas.height = height * dpr;
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const state = stateRef.current;
      state.phase += 0.05;

      // Generate new spectral slice
      const newSlice: number[] = [];
      const isSynthetic = score >= 0.5;

      if (analyserNode && isActive) {
        // Real Web Audio FFT frequency data
        try {
          analyserNode.getByteFrequencyData(freqData);
          for (let i = 0; i < numBins; i++) {
            newSlice.push(freqData[i] / 255.0);
          }
        } catch {
          for (let i = 0; i < numBins; i++) {
            newSlice.push(0.02);
          }
        }
      } else if (isActive) {
        // Clean envelope representation derived from actual risk score
        for (let i = 0; i < numBins; i++) {
          const decay = Math.exp(-i / (numBins * 0.45));
          const harmonic = 0.3 + score * 0.5;
          const energy = Math.max(0.02, Math.min(1.0, harmonic * decay));
          newSlice.push(energy);
        }
      } else {
        // Quiet floor
        for (let i = 0; i < numBins; i++) {
          newSlice.push(0.02);
        }
      }

      state.history.unshift(newSlice);
      if (state.history.length > 50) {
        state.history.pop();
      }

      // Draw Waterfall Rows
      const rowHeight = height / 50;
      state.history.forEach((row, rowIdx) => {
        const y = rowIdx * rowHeight;
        const binWidth = width / numBins;

        row.forEach((val, binIdx) => {
          const x = binIdx * binWidth;
          // Thermal palette based on risk and energy
          let r: number, g: number, b: number;
          if (isSynthetic && binIdx > 40 && val > 0.3) {
            // Vocoder artifact coral/magenta
            r = 240;
            g = 60;
            b = 100;
          } else if (val > 0.6) {
            r = 0;
            g = 150;
            b = 255;
          } else if (val > 0.3) {
            r = 8;
            g = 127;
            b = 145;
          } else {
            r = 10;
            g = 40;
            b = 80;
          }

          const alpha = (1 - rowIdx / 50) * Math.min(1, val * 1.5);
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha})`;
          ctx.fillRect(x, y, binWidth + 0.5, rowHeight + 0.5);
        });
      });

      // Overlay Frequency Grid Lines
      ctx.strokeStyle = 'rgba(128, 128, 128, 0.15)';
      ctx.lineWidth = 1;
      [0.25, 0.5, 0.75].forEach((frac) => {
        const gx = width * frac;
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, height);
        ctx.stroke();
      });

      // Frequency Axis Tags
      ctx.fillStyle = 'rgba(128, 128, 128, 0.6)';
      ctx.font = '9px monospace';
      ctx.fillText('100Hz', 6, height - 6);
      ctx.fillText('2kHz', width * 0.25 + 4, height - 6);
      ctx.fillText('4kHz', width * 0.5 + 4, height - 6);
      ctx.fillText('8kHz (Vocoder Zone)', width * 0.75 + 4, height - 6);

      // Forensic Callout Annotations for synthetic voice
      if (isActive && isSynthetic) {
        ctx.fillStyle = 'rgba(181, 61, 53, 0.9)';
        ctx.font = '10px -apple-system, sans-serif';
        const calloutX = width * 0.72;
        ctx.fillText('⚠ Elevated Acoustic Risk', calloutX, 22);

        ctx.strokeStyle = 'rgba(181, 61, 53, 0.6)';
        ctx.setLineDash([2, 2]);
        ctx.strokeRect(width * 0.68, 6, width * 0.3, 24);
        ctx.setLineDash([]);
      }

      ctx.restore();
      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [isActive, score, height, analyserNode]);

  return (
    <div className={`w-full overflow-hidden rounded-2xl border border-[var(--border-hairline)] bg-[#08090C] relative select-none shadow-inner ${className}`}>
      <canvas ref={canvasRef} style={{ width: '100%', height }} className="block" />
    </div>
  );
};
