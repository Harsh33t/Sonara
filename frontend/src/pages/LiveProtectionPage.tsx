import React, { useState, useRef, useEffect, useCallback } from 'react';
import { useApp } from '../app/providers';
import { api } from '../lib/api';
import { AudioStreamClient } from '../lib/websocket';
import { GlassButton } from '../components/buttons/GlassButton';
import { SignalBadge } from '../components/feedback/SignalBadge';
import { VoicePresenceVisualizer } from '../components/feedback/VoicePresenceVisualizer';
import { RiskTrajectoryChart } from '../components/charts/RiskTrajectoryChart';
import { SignalOverviewGrid } from '../components/signals/SignalOverviewGrid';
import { BiometricRadar } from '../components/signals/BiometricRadar';
import { SpectralWaterfall } from '../components/audio/SpectralWaterfall';
import { SemanticAnalysisCard } from '../components/signals/SemanticAnalysisCard';
import { ActiveChallengeModal } from '../components/verification/ActiveChallengeModal';
import { DecisionActionsBar } from '../components/protected-action/DecisionActionsBar';
import { formatProbability, formatSeconds } from '../lib/formatters';
import { sound } from '../lib/soundEngine';
import { ChunkResult, ProtectionState, RiskBand, SemanticResponse, SessionSummary } from '../types/sonara';
import { Mic, MicOff, UploadCloud, RotateCcw, ChevronDown, ChevronUp, Lock, ShieldCheck, Cpu, Activity } from 'lucide-react';
import { BorderGlow } from '../components/ui/BorderGlow';

export const LiveProtectionPage: React.FC = () => {
  const { health, healthLoading, showToast } = useApp();

  // Call scoring state
  const [history, setHistory] = useState<ChunkResult[]>([]);
  const [currentChunk, setCurrentChunk] = useState<ChunkResult | null>(null);
  const [sessionSummary, setSessionSummary] = useState<SessionSummary | null>(null);
  const [semanticData, setSemanticData] = useState<SemanticResponse | null>(null);
  const [sourceLabel, setSourceLabel] = useState<string>('Live Session');

  // Interactive controls
  const [isMicActive, setIsMicActive] = useState<boolean>(false);
  const [isTranscribing, setIsTranscribing] = useState<boolean>(false);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [challengeModalOpen, setChallengeModalOpen] = useState<boolean>(false);
  const [callElapsedSeconds, setCallElapsedSeconds] = useState<number>(0);
  const [showSystemDetails, setShowSystemDetails] = useState<boolean>(false);

  const streamClientRef = useRef<AudioStreamClient | null>(null);
  const timerRef = useRef<number | null>(null);
  // Option B: interval handle for 30-second periodic semantic scoring
  const periodicSemanticRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const hasActiveSession = isMicActive || isUploading || history.length > 0;

  // Compute overall protection state
  const protectionState: ProtectionState = (() => {
    if (healthLoading && !health) return 'connecting';
    if (!health || health.status !== 'ready') return 'engine_unavailable';
    if (!hasActiveSession) return 'waiting_for_audio';
    if (history.length > 0 && history.length < 2) return 'not_enough_evidence';
    if (currentChunk?.band === 'RECOMMEND VERIFICATION') return 'recommend_verification';
    if (currentChunk?.band === 'ELEVATED') return 'elevated';
    if (currentChunk?.band === 'NO ACTION') return 'no_action';
    if (isMicActive || isUploading) return 'analyzing';
    return 'engine_ready';
  })();

  const currentBand: RiskBand = currentChunk?.band || 'unscored';

  // Timer lifecycle
  useEffect(() => {
    if (isMicActive) {
      setCallElapsedSeconds(0);
      timerRef.current = window.setInterval(() => {
        setCallElapsedSeconds((s) => s + 1);
      }, 1000);
    } else {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
    }
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isMicActive]);

  // Clean up audio stream on unmount
  useEffect(() => {
    return () => {
      streamClientRef.current?.stop();
      if (periodicSemanticRef.current) clearInterval(periodicSemanticRef.current);
    };
  }, []);

  // Option B: periodic mid-session semantic scoring.
  // Every 30 s while the mic is live, grab the rolling audio blob captured by the
  // secondary MediaRecorder and POST it to /semantic. This gives the India scam
  // detection panel live updates without waiting for the session to end.
  useEffect(() => {
    if (!isMicActive) {
      if (periodicSemanticRef.current) {
        clearInterval(periodicSemanticRef.current);
        periodicSemanticRef.current = null;
      }
      return;
    }

    const runPeriodicSemantic = async () => {
      const client = streamClientRef.current;
      if (!client) return;
      try {
        const blob = await client.capturePeriodicBlob();
        if (!blob || blob.size < 4096) return; // skip tiny / empty slices
        const formData = new FormData();
        formData.append('transcript', '');
        formData.append('file', blob, 'live_slice.webm');
        const res = await fetch('/semantic', { method: 'POST', body: formData });
        if (res.ok) {
          const data = await res.json();
          if (data.status === 'ok') {
            setSemanticData(data);
          }
        }
      } catch {
        // Periodic scoring is best-effort; don't surface errors for mid-session failures
      }
    };

    periodicSemanticRef.current = window.setInterval(runPeriodicSemantic, 30_000);
    return () => {
      if (periodicSemanticRef.current) clearInterval(periodicSemanticRef.current);
    };
  }, [isMicActive]);

  // Call sites pass `notify` explicitly or not at all; never hand this straight to an
  // onClick, or React supplies the MouseEvent as `notify` and the type check fails.
  const handleResetSession = useCallback((notify = true) => {
    streamClientRef.current?.stop();
    setIsMicActive(false);
    setIsTranscribing(false);
    setHistory([]);
    setCurrentChunk(null);
    setSessionSummary(null);
    setSemanticData(null);
    setCallElapsedSeconds(0);
    setSourceLabel('Live Session');
    if (notify) {
      sound.playHapticTick();
      showToast('Session reset. Ready for new audio.', 'info');
    }
  }, [showToast]);

  // Microphone toggle handler
  const handleToggleMicrophone = async () => {
    if (isMicActive) {
      setIsTranscribing(true);
      streamClientRef.current?.stop();
      setIsMicActive(false);
      sound.playHapticTick();
      showToast('Transcribing audio stream...', 'info');
      return;
    }

    if (health?.status !== 'ready') {
      showToast('Protection engine is not ready. Check model checkpoint.', 'warn');
      return;
    }

    handleResetSession(false);
    setSourceLabel('Live Microphone Stream');

    const client = new AudioStreamClient({
      onReady: () => {
        setIsTranscribing(false);
        setIsMicActive(true);
        sound.playAuthenticChime();
        showToast('Live microphone stream connected', 'success');
      },
      onChunk: (chunk: ChunkResult) => {
        setCurrentChunk(chunk);
        setHistory((prev) => [...prev, chunk]);
        if (chunk.band === 'RECOMMEND VERIFICATION') {
          sound.playRiskPulse();
        }
      },
      onSummary: (summary: SessionSummary) => {
        setSessionSummary(summary);
      },
      // Option A: end-of-stream ASR + India scam analysis result arrives here.
      // The server buffers all PCM, runs Whisper when the session ends, then pushes
      // a "semantic" WebSocket message before closing. We reuse the same SemanticResponse
      // state that the file-upload path and periodic (Option B) timer write to, so the
      // SemanticAnalysisCard renders identically regardless of which path produced it.
      onSemantic: (result) => {
        setIsTranscribing(false);
        setSemanticData(result);
        if (result.transcript) {
          showToast(`Transcript ready: "${result.transcript.slice(0, 35)}..."`, 'info');
        }
        if (result.level && result.level !== 'none') {
          sound.playRiskPulse();
          showToast(`Scam Alert: ${result.level.toUpperCase()} request risk detected`, 'warn');
        } else if (result.level === 'none') {
          showToast('Speech assessed — no coercive scam patterns detected', 'info');
        }
      },
      onError: (err: unknown) => {
        setIsTranscribing(false);
        const msg = err instanceof Error ? err.message : String(err);
        showToast(`Stream error: ${msg}`, 'error');
        setIsMicActive(false);
      },
      onClose: () => {
        setIsMicActive(false);
        setTimeout(() => setIsTranscribing(false), 3000);
      },
    });

    streamClientRef.current = client;

    try {
      await client.start();
    } catch {
      setIsMicActive(false);
    }
  };

  // File upload handler
  const handleFileUpload = async (file: File) => {
    if (health?.status !== 'ready') {
      showToast('Protection engine is not ready.', 'warn');
      return;
    }

    handleResetSession(false);
    setIsUploading(true);
    setSourceLabel(`File: ${file.name}`);
    showToast(`Uploading ${file.name} for analysis...`, 'info');

    try {
      // Evaluate acoustic spoofing features and semantic coercion patterns concurrently
      const [audioResult, semanticResult] = await Promise.allSettled([
        api.analyzeAudio(file),
        api.analyzeSemantic('', file),
      ]);

      if (audioResult.status === 'rejected' || audioResult.value.status !== 'ok') {
        const detail =
          audioResult.status === 'fulfilled'
            ? audioResult.value.detail || audioResult.value.status
            : String(audioResult.reason);
        showToast(`Acoustic analysis failed: ${detail}`, 'error');
        setIsUploading(false);
        return;
      }

      const res = audioResult.value;

      if (semanticResult.status === 'fulfilled' && semanticResult.value.status === 'ok') {
        setSemanticData(semanticResult.value);
      }

      if (res.history && res.history.length > 0) {
        for (const chunk of res.history) {
          setCurrentChunk(chunk);
          setHistory((prev) => [...prev, chunk]);
          await new Promise((r) => setTimeout(r, 45));
        }
      }

      if (res.summary) {
        setSessionSummary(res.summary);
      }

      showToast(`Scored ${file.name} across acoustic & semantic signals`, 'success');
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Upload failed';
      showToast(`Failed to score file: ${msg}`, 'error');
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <div className="space-y-10 sm:space-y-12 pb-16 animate-in fade-in duration-200">
      {/* ─── TWO-COLUMN EDITORIAL HERO WORKSPACE ───────────────────────── */}
      <BorderGlow
        borderRadius={24}
        glowRadius={40}
        glowIntensity={0.85}
        coneSpread={28}
        colors={['#0066CC', '#087F91', '#287A4D']}
        className="w-full"
      >
        <div className="p-6 sm:p-10 lg:p-12">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-center">
            {/* Left Column: Protection State, Explanation & Core Actions */}
          <div className="lg:col-span-7 space-y-6">
            {hasActiveSession && (
              <div className="flex items-center gap-3">
                <SignalBadge type="band" value={currentBand} />
                {isMicActive && (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)]">
                    <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-coral)] animate-ping" />
                    <span>Live &middot; <span className="font-mono tabular-nums">{formatSeconds(callElapsedSeconds)}</span></span>
                  </span>
                )}
              </div>
            )}

            <div className="space-y-2.5">
              <h1 className="font-display text-3xl sm:text-4xl font-semibold tracking-tight text-[var(--text-primary)] leading-[1.15]">
                {!hasActiveSession
                  ? 'Live Voice Protection'
                  : protectionState === 'not_enough_evidence'
                  ? 'Calibrating Audio Baseline...'
                  : protectionState === 'no_action'
                  ? 'Speech Authenticity Confirmed'
                  : protectionState === 'elevated'
                  ? 'Elevated Synthetic Risk Detected'
                  : protectionState === 'recommend_verification'
                  ? 'Identity Verification Recommended'
                  : protectionState === 'analyzing'
                  ? 'Analyzing Speech Stream...'
                  : 'Session Complete'}
              </h1>

              <p className="text-[15px] sm:text-base text-[var(--text-secondary)] leading-relaxed max-w-xl">
                {!hasActiveSession ? (
                  'Real-time neural clone detection and biometric verification. Stream live audio from your microphone or inspect an audio recording.'
                ) : protectionState === 'not_enough_evidence' ? (
                  'Keep the caller speaking naturally. Sonara needs 4.0s sliding speech windows to calibrate baseline acoustic features.'
                ) : protectionState === 'recommend_verification' ? (
                  'The voice signal remained elevated across consecutive speech windows. Verify caller identity before releasing funds or credentials.'
                ) : protectionState === 'elevated' ? (
                  'Acoustic markers show elevated synthetic probability. Continue monitoring or issue an active biometric challenge.'
                ) : (
                  'Calibrated probabilities remain well within bonafide baselines. No synthetic speech artifacts observed.'
                )}
              </p>
            </div>

            {/* Action Buttons */}
            <div className="flex flex-wrap items-center gap-3 pt-2">
              {!hasActiveSession ? (
                <>
                  <GlassButton
                    variant="primary"
                    size="lg"
                    icon={<Mic className="w-4 h-4" />}
                    onClick={handleToggleMicrophone}
                  >
                    Start microphone
                  </GlassButton>

                  <label
                    htmlFor="hero-file-input"
                    className="relative overflow-hidden glass-btn-secondary inline-flex items-center justify-center gap-2 px-7 py-3.5 text-[15px] font-medium tracking-tight rounded-full cursor-pointer select-none active:scale-[0.97]"
                  >
                    <div className="pointer-events-none absolute inset-x-0 top-0 h-1/2 bg-gradient-to-b from-white/20 to-transparent rounded-t-full" />
                    <UploadCloud className="w-4 h-4 text-[var(--accent-blue)] relative z-10" />
                    <span className="relative z-10">Analyze audio file</span>
                    <input
                      ref={fileInputRef}
                      id="hero-file-input"
                      type="file"
                      accept="audio/*"
                      className="sr-only"
                      onChange={(e) => {
                        if (e.target.files && e.target.files[0]) {
                          handleFileUpload(e.target.files[0]);
                          e.target.value = '';
                        }
                      }}
                    />
                  </label>
                </>
              ) : (
                <>
                  {isMicActive ? (
                    <GlassButton
                      variant="danger"
                      size="md"
                      icon={<MicOff className="w-4 h-4" />}
                      onClick={handleToggleMicrophone}
                    >
                      Stop stream
                    </GlassButton>
                  ) : (
                    <GlassButton
                      variant="primary"
                      size="md"
                      icon={<Mic className="w-4 h-4" />}
                      onClick={handleToggleMicrophone}
                    >
                      Start stream
                    </GlassButton>
                  )}

                  <GlassButton
                    variant="primary"
                    size="md"
                    icon={<ShieldCheck className="w-4 h-4" />}
                    onClick={() => setChallengeModalOpen(true)}
                  >
                    Request verification
                  </GlassButton>

                  <GlassButton
                    variant="secondary"
                    size="md"
                    icon={<RotateCcw className="w-4 h-4" />}
                    onClick={() => handleResetSession()}
                  >
                    Reset session
                  </GlassButton>
                </>
              )}
            </div>

            {/* Privacy Note */}
            <div className="pt-2 flex items-center gap-2 text-xs text-[var(--text-muted)]">
              <Lock className="w-3.5 h-3.5 text-[var(--accent-blue)] flex-shrink-0" />
              <span>Privacy preserved: Raw speech is analyzed in memory and discarded.</span>
            </div>
          </div>

          {/* Right Column: Voice Presence Visualizer & Real-time Call Object */}
          <div className="lg:col-span-5 flex flex-col justify-center">
            <div className="bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] rounded-3xl p-6 sm:p-8 space-y-4 text-center relative overflow-hidden">
              <VoicePresenceVisualizer
                isLive={isMicActive || isUploading}
                riskScore={currentChunk?.smoothed ?? 0}
              />

              <div className="space-y-1 z-10 relative">
                <div className="text-sm font-semibold text-[var(--text-primary)]">
                  {!hasActiveSession
                    ? 'No call is being analyzed'
                    : isMicActive
                    ? 'Listening and scoring audio stream'
                    : 'Recording analysis complete'}
                </div>
                <div className="text-xs text-[var(--text-muted)]">
                  {!hasActiveSession
                    ? 'Start live protection or analyze a recording to begin.'
                    : `${history.length} speech windows evaluated (${formatSeconds(
                        currentChunk?.speech_s || sessionSummary?.speech_s
                      )} total speech)`}
                </div>
              </div>

              {hasActiveSession && currentChunk && (
                <div className="pt-3 border-t border-[var(--border-hairline)] flex items-center justify-around font-mono text-xs">
                  <div>
                    <span className="text-[10px] text-[var(--text-muted)] uppercase block">Current Score</span>
                    <span className="text-base font-semibold text-[var(--text-primary)] tabular-nums">
                      {formatProbability(currentChunk.smoothed)}
                    </span>
                  </div>
                  <div className="w-px h-6 bg-[var(--border-divider)]" />
                  <div>
                    <span className="text-[10px] text-[var(--text-muted)] uppercase block">Peak Score</span>
                    <span className="text-base font-semibold text-[var(--text-primary)] tabular-nums">
                      {formatProbability(currentChunk.peak || sessionSummary?.peak)}
                    </span>
                  </div>
                  {currentChunk.eer_tier && (
                    <>
                      <div className="w-px h-6 bg-[var(--border-divider)]" />
                      <div>
                        <span className="text-[10px] text-[var(--text-muted)] uppercase block">Precision Tier</span>
                        <span className="text-sm font-semibold text-[var(--accent-blue)] tabular-nums" title={currentChunk.eer_tier}>
                          {currentChunk.confidence != null ? `${formatProbability(currentChunk.confidence)} (${currentChunk.eer_tier.split(' ')[0]} ${currentChunk.eer_tier.split(' ')[1]})` : currentChunk.eer_tier.split(' ')[0]}
                        </span>
                      </div>
                    </>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
        </div>
      </BorderGlow>

      {/* ─── RISK TRAJECTORY & EVENT TIMELINE ──────────────────────────── */}
      {history.length > 0 && (
        <section className="space-y-3 animate-in fade-in duration-300">
          <RiskTrajectoryChart history={history} sourceLabel={sourceLabel} height={260} />
        </section>
      )}

      {/* ─── MULTI-SIGNAL EVIDENCE ROW ─────────────────────────────────── */}
      <section className="space-y-3">
        <SignalOverviewGrid
          lastChunk={currentChunk}
          peakRisk={currentChunk?.peak || sessionSummary?.peak}
          speechDuration={currentChunk?.speech_s || sessionSummary?.speech_s}
          windowCount={history.length}
          semanticData={semanticData}
          isActive={hasActiveSession || isMicActive || isUploading || history.length > 0}
          isMicActive={isMicActive}
          isUploading={isUploading}
        />
      </section>

      {/* ─── LIVE FORENSIC TELEMETRY (RADAR & SPECTRAL WATERFALL) ──────── */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 animate-in fade-in duration-300">
        {/* 5D Biometric Polygon Radar */}
        <div className="lg:col-span-5 card-apple p-6 sm:p-7 space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-[var(--border-hairline)]">
            <div>
              <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">
                5D Biometric Radar
              </h4>
              <p className="text-xs text-[var(--text-muted)]">Acoustic phase, jitter &amp; spectral continuity</p>
            </div>
            <SignalBadge type="band" value={currentBand} />
          </div>
          <div className="py-2 flex justify-center">
            <BiometricRadar
              score={currentChunk?.smoothed ?? 0.12}
              isActive={isMicActive || isUploading}
              size={230}
            />
          </div>
        </div>

        {/* Real-Time Neural Spectral Waterfall */}
        <div className="lg:col-span-7 card-apple p-6 sm:p-7 space-y-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between pb-3 border-b border-[var(--border-hairline)] mb-4">
              <div className="flex items-center gap-2">
                <Activity className="w-4 h-4 text-[var(--accent-blue)]" />
                <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">
                  Spectral Waterfall &amp; Vocoder Dissector
                </h4>
              </div>
              <span className="text-xs font-mono text-[var(--text-muted)]">60 FPS FFT</span>
            </div>
            <SpectralWaterfall
              isActive={isMicActive || isUploading}
              score={currentChunk?.smoothed ?? 0.12}
              height={160}
            />
          </div>
          <div className="text-xs text-[var(--text-muted)] flex items-center justify-between pt-2 border-t border-[var(--border-hairline)] font-mono">
            <span>Bandwidth: 16kHz Float32</span>
            <span>AASIST Feature Window: 400ms</span>
          </div>
        </div>
      </section>

      {/* ─── REQUEST RISK & PROTECTED ACTION ───────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <SemanticAnalysisCard
          onAnalysisResult={(res) => setSemanticData(res)}
          externalResult={semanticData}
          liveSession={isMicActive}
          isTranscribing={isTranscribing}
        />
        <DecisionActionsBar
          currentBand={currentBand}
          onRequestChallenge={() => setChallengeModalOpen(true)}
        />
      </div>

      {/* ─── SYSTEM DETAILS (EXPANDABLE DRAWER) ────────────────────────── */}
      <section className="card-apple p-6">
        <button
          onClick={() => setShowSystemDetails(!showSystemDetails)}
          className="w-full flex items-center justify-between text-left cursor-pointer group p-1 -m-1 rounded-xl hover:bg-[var(--border-subtle)] transition-colors"
          aria-expanded={showSystemDetails}
        >
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 rounded-lg bg-[var(--accent-blue-subtle)] flex items-center justify-center text-[var(--accent-blue)]">
              <Cpu className="w-3.5 h-3.5" />
            </div>
            <div>
              <h4 className="font-display font-medium text-sm text-[var(--text-primary)] tracking-tight">
                System details
              </h4>
              <p className="text-xs text-[var(--text-muted)]">Model checkpoint, calibration EER, and feature pipeline</p>
            </div>
          </div>
          <div className="text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition-colors p-1 rounded-full">
            {showSystemDetails ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </div>
        </button>

        {showSystemDetails && (
          <div className="mt-6 pt-6 border-t border-[var(--border-hairline)] grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono animate-in fade-in duration-200">
            <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)] space-y-1">
              <span className="text-[var(--text-muted)] uppercase text-[10px]">Loaded Checkpoint</span>
              <div className="text-[var(--text-primary)] font-medium truncate">{health?.checkpoint || 'None'}</div>
            </div>
            <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)] space-y-1">
              <span className="text-[var(--text-muted)] uppercase text-[10px]">Training Epoch</span>
              <div className="text-[var(--text-primary)] font-medium tabular-nums">{health?.epoch ?? '—'}</div>
            </div>
            <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)] space-y-1">
              <span className="text-[var(--text-muted)] uppercase text-[10px]">Dev Split EER</span>
              <div className="text-[var(--signal-green)] font-medium tabular-nums">
                {health?.dev_eer != null ? `${(health.dev_eer * 100).toFixed(2)}%` : '—'}
              </div>
            </div>
            <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)] space-y-1">
              <span className="text-[var(--text-muted)] uppercase text-[10px]">Calibrator Head</span>
              <div className="text-[var(--text-primary)] font-medium truncate">{health?.calibrator || '—'}</div>
            </div>
          </div>
        )}
      </section>

      {/* ─── ACTIVE VERIFICATION CHALLENGE MODAL ───────────────────────── */}
      <ActiveChallengeModal
        isOpen={challengeModalOpen}
        onClose={() => setChallengeModalOpen(false)}
        onVerificationComplete={(res) => {
          showToast(`Active challenge scored: ${res.verdict}`, res.verdict === 'PASSED' ? 'success' : 'warn');
        }}
      />
    </div>
  );
};
