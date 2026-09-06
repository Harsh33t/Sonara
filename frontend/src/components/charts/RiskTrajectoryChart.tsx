import React, { useMemo } from 'react';
import { ChunkResult } from '../../types/sonara';
import { formatProbability, formatSeconds } from '../../lib/formatters';

export interface RiskTrajectoryChartProps {
  history: ChunkResult[];
  height?: number;
  className?: string;
  sourceLabel?: string;
}

export const RiskTrajectoryChart: React.FC<RiskTrajectoryChartProps> = ({
  history,
  height = 260,
  className = '',
  sourceLabel = 'Real-time acoustic trajectory',
}) => {
  const W = 900;
  const H = height;
  const PAD = { l: 44, r: 20, t: 18, b: 32 };

  const maxT = useMemo(() => {
    if (!history.length) return 20;
    const lastT = history[history.length - 1].end_s;
    return Math.max(20, Math.ceil(lastT / 10) * 10);
  }, [history]);

  const sy = (v: number) => PAD.t + (1 - v) * (H - PAD.t - PAD.b);
  const sx = (t: number) => PAD.l + (t / maxT) * (W - PAD.l - PAD.r);

  const lastPoint = history.length ? history[history.length - 1] : null;
  const lastEffectiveRisk = lastPoint ? (lastPoint.smoothed > 0 ? lastPoint.smoothed : lastPoint.instant) : 0;
  const declaredPoint = history.find((p) => p.declared_at !== null && p.declared_at !== undefined);

  const lineColor = useMemo(() => {
    if (!lastPoint) return 'var(--signal-green)';
    if (lastEffectiveRisk >= 0.9) return 'var(--signal-coral)';
    if (lastEffectiveRisk >= 0.7) return 'var(--signal-amber)';
    return 'var(--signal-green)';
  }, [lastPoint, lastEffectiveRisk]);

  // Path data for smoothed curve (falls back to instant for early/warmup frames)
  const smoothedPath = useMemo(() => {
    if (!history.length) return '';
    return history
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.end_s).toFixed(1)},${sy(p.smoothed > 0 ? p.smoothed : p.instant).toFixed(1)}`)
      .join(' ');
  }, [history, maxT]);

  // Area path for gradient fill
  const areaPath = useMemo(() => {
    if (!history.length) return '';
    const firstX = sx(history[0].end_s).toFixed(1);
    const lastX = sx(history[history.length - 1].end_s).toFixed(1);
    const zeroY = sy(0).toFixed(1);
    return `M${firstX},${zeroY} ${smoothedPath.slice(1)} L${lastX},${zeroY} Z`;
  }, [history, smoothedPath]);

  // Grid steps
  const gridSteps = [0, 0.25, 0.5, 0.7, 0.9, 1.0];
  const timeStep = maxT > 60 ? 15 : maxT > 30 ? 10 : 5;
  const timeLabels = [];
  for (let t = timeStep; t <= maxT; t += timeStep) {
    timeLabels.push(t);
  }

  return (
    <div className={`card-apple p-6 sm:p-7 ${className}`}>
      {/* Status Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4 text-xs font-mono text-[var(--text-muted)]">
        <div className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full bg-[var(--accent-blue)]" aria-hidden="true" />
          <span className="text-[var(--text-secondary)] font-medium">{sourceLabel}</span>
        </div>
        <div className="flex items-center gap-4 text-[11px]">
          <span>4s window &middot; 1s hop</span>
          {lastPoint && (
            <span className="text-[var(--text-primary)] font-medium">
              Smoothed: <span className="tabular-nums">{formatProbability(lastEffectiveRisk)}</span>
            </span>
          )}
        </div>
      </div>

      {/* Responsive SVG Canvas */}
      <div className="overflow-x-auto">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full h-auto min-w-[500px] block select-none"
          role="img"
          aria-labelledby="risk-chart-title risk-chart-desc"
        >
          <title id="risk-chart-title">Calibrated Voice Risk Trajectory</title>
          <desc id="risk-chart-desc">
            Graph of deepfake risk probability over speech time. Thresholds at 0.70 for elevated risk and 0.90 for
            verification recommendation.
          </desc>

          <defs>
            <linearGradient id="apple-risk-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--accent-blue)" stopOpacity="0.2" />
              <stop offset="100%" stopColor="var(--accent-blue)" stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Threshold Zones */}
          <rect
            x={PAD.l}
            y={sy(1)}
            width={W - PAD.l - PAD.r}
            height={sy(0.9) - sy(1)}
            fill="var(--signal-coral)"
            opacity="0.06"
          />
          <rect
            x={PAD.l}
            y={sy(0.9)}
            width={W - PAD.l - PAD.r}
            height={sy(0.7) - sy(0.9)}
            fill="var(--signal-amber)"
            opacity="0.05"
          />

          {/* Grid Lines */}
          {gridSteps.map((v) => {
            const isElevated = v === 0.7;
            const isCritical = v === 0.9;
            const strokeColor = isCritical
              ? 'var(--signal-coral)'
              : isElevated
              ? 'var(--signal-amber)'
              : 'var(--border-divider)';
            const strokeDash = isCritical || isElevated ? '4 3' : undefined;

            return (
              <g key={v}>
                <line
                  x1={PAD.l}
                  y1={sy(v)}
                  x2={W - PAD.r}
                  y2={sy(v)}
                  stroke={strokeColor}
                  strokeWidth="1"
                  strokeDasharray={strokeDash}
                  opacity={isCritical || isElevated ? 0.7 : 0.8}
                />
                <text
                  x={PAD.l - 8}
                  y={sy(v) + 3.5}
                  textAnchor="end"
                  fontFamily="IBM Plex Mono, monospace"
                  fontSize="10"
                  fill={isCritical ? 'var(--signal-coral)' : isElevated ? 'var(--signal-amber)' : 'var(--text-muted)'}
                >
                  {v.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Band Zone Badges */}
          <text
            x={W - PAD.r - 4}
            y={sy(0.95) + 3.5}
            textAnchor="end"
            fontFamily="IBM Plex Mono, monospace"
            fontSize="9"
            fontWeight="500"
            fill="var(--signal-coral)"
            opacity="0.85"
          >
            RECOMMEND VERIFY (≥ 0.90)
          </text>
          <text
            x={W - PAD.r - 4}
            y={sy(0.8) + 3.5}
            textAnchor="end"
            fontFamily="IBM Plex Mono, monospace"
            fontSize="9"
            fontWeight="500"
            fill="var(--signal-amber)"
            opacity="0.8"
          >
            ELEVATED (≥ 0.70)
          </text>
          <text
            x={W - PAD.r - 4}
            y={sy(0.35) + 3.5}
            textAnchor="end"
            fontFamily="IBM Plex Mono, monospace"
            fontSize="9"
            fontWeight="500"
            fill="var(--signal-green)"
            opacity="0.75"
          >
            NO ACTION (&lt; 0.70)
          </text>

          {/* Time Axis */}
          {timeLabels.map((t) => (
            <text
              key={t}
              x={sx(t)}
              y={H - 10}
              textAnchor="middle"
              fontFamily="IBM Plex Mono, monospace"
              fontSize="10"
              fill="var(--text-muted)"
            >
              {t}s
            </text>
          ))}

          {/* Shaded area & curve */}
          {areaPath && <path d={areaPath} fill="url(#apple-risk-grad)" />}

          {smoothedPath && (
            <path
              d={smoothedPath}
              fill="none"
              stroke={lineColor}
              strokeWidth="2.75"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Declaration Line */}
          {declaredPoint && (
            <g>
              <line
                x1={sx(declaredPoint.declared_at!)}
                y1={PAD.t}
                x2={sx(declaredPoint.declared_at!)}
                y2={H - PAD.b}
                stroke="var(--signal-coral)"
                strokeWidth="1.5"
                strokeDasharray="4 3"
                opacity="0.9"
              />
              <text
                x={sx(declaredPoint.declared_at!) + 4}
                y={PAD.t + 12}
                fontFamily="IBM Plex Mono, monospace"
                fontSize="9"
                fontWeight="500"
                fill="var(--signal-coral)"
              >
                Declared at {formatSeconds(declaredPoint.declared_at)}
              </text>
            </g>
          )}

          {/* Live Cursor Pulse */}
          {lastPoint && (
            <g>
              <circle
                cx={sx(lastPoint.end_s)}
                cy={sy(lastEffectiveRisk)}
                r="9"
                fill={lineColor}
                opacity="0.25"
                className="animate-ping"
              />
              <circle cx={sx(lastPoint.end_s)} cy={sy(lastEffectiveRisk)} r="4.5" fill={lineColor} />
            </g>
          )}
        </svg>
      </div>

      {/* Screen reader live region */}
      <div className="sr-only" aria-live="polite">
        {lastPoint
          ? `Analysis at ${formatSeconds(lastPoint.end_s)}: smoothed risk is ${formatProbability(
              lastPoint.smoothed
            )}, peak risk is ${formatProbability(lastPoint.peak)}, risk band is ${lastPoint.band}.`
          : 'Waiting for speech input to begin risk analysis.'}
      </div>
    </div>
  );
};
