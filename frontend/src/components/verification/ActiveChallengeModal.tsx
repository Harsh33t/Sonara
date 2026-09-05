import React, { useState, useRef, useEffect, useCallback } from 'react';
import { api } from '../../lib/api';
import { encodeWavBlob } from '../../lib/audio';
import { GlassButton } from '../buttons/GlassButton';
import { SignalBadge } from '../feedback/SignalBadge';
import { formatProbability, formatSeconds } from '../../lib/formatters';
import { ChallengeIssueResponse, ChallengeVerifyResponse } from '../../types/sonara';
import { KeyRound, Volume2, Square, X, AlertTriangle, ShieldCheck, ShieldAlert, Clock } from 'lucide-react';
import { useApp } from '../../app/providers';
import { sound } from '../../lib/soundEngine';

export interface ActiveChallengeModalProps {
  isOpen: boolean;
  onClose: () => void;
  onVerificationComplete?: (result: ChallengeVerifyResponse) => void;
}

type ChallengeState =
  | 'ready'
  | 'issuing'
  | 'issued'
  | 'speaking'
  | 'recording'
  | 'verifying'
  | 'result'
  | 'error';

export const ActiveChallengeModal: React.FC<ActiveChallengeModalProps> = ({
  isOpen,
  onClose,
  onVerificationComplete,
}) => {
  const { showToast } = useApp();
  const [state, setState] = useState<ChallengeState>('ready');
  const [challengeData, setChallengeData] = useState<ChallengeIssueResponse | null>(null);
  const [verifyResult, setVerifyResult] = useState<ChallengeVerifyResponse | null>(null);
  const [recordSeconds, setRecordSeconds] = useState<number>(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const pcmBuffersRef = useRef<Float32Array[]>([]);
  const recordTimerRef = useRef<number | null>(null);
  const recordStartTimeRef = useRef<number>(0);

  // Clean up audio resources
  const cleanupAudio = useCallback(() => {
    if (recordTimerRef.current) {
      clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    pcmBuffersRef.current = [];
  }, []);

  useEffect(() => {
    if (!isOpen) {
      cleanupAudio();
      setState('ready');
      setChallengeData(null);
      setVerifyResult(null);
      setErrorMessage(null);
      setRecordSeconds(0);
    }
  }, [isOpen, cleanupAudio]);

  if (!isOpen) return null;

  const handleIssueChallenge = async () => {
    try {
      setState('issuing');
      setErrorMessage(null);
      const res = await api.issueChallenge('digits', 5);
      if (res.status === 'ok') {
        setChallengeData(res);
        setState('issued');
        sound.playChallengeAlert();
        showToast('Active challenge prompt issued', 'info');
      } else {
        setState('error');
        setErrorMessage(res.detail || 'Could not issue challenge.');
      }
    } catch (err: unknown) {
      setState('error');
      setErrorMessage(err instanceof Error ? err.message : 'Failed to reach verification endpoint.');
    }
  };

  const handleSpeakAndListen = () => {
    if (!challengeData) return;
    if (!('speechSynthesis' in window)) {
      showToast('Speech synthesis not supported in this browser. Please use manual recording.', 'warn');
      return;
    }

    setState('speaking');
    const utterance = new SpeechSynthesisUtterance(challengeData.prompt);
    utterance.rate = 0.92;

    utterance.onend = () => {
      setTimeout(() => {
        handleStartRecording();
      }, 400);
    };

    utterance.onerror = () => {
      setState('issued');
      showToast('Speech playback encountered an error. Try manual recording.', 'warn');
    };

    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  };

  const handleStartRecording = async () => {
    try {
      cleanupAudio();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      streamRef.current = stream;

      const AudioContextClass = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioContextClass();
      audioCtxRef.current = ctx;

      pcmBuffersRef.current = [];
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;

      processor.onaudioprocess = (e) => {
        const inputData = e.inputBuffer.getChannelData(0);
        pcmBuffersRef.current.push(new Float32Array(inputData));
      };

      source.connect(processor);
      processor.connect(ctx.destination);

      setState('recording');
      recordStartTimeRef.current = performance.now();
      setRecordSeconds(0);

      recordTimerRef.current = window.setInterval(() => {
        setRecordSeconds((performance.now() - recordStartTimeRef.current) / 1000);
      }, 100);
    } catch (err: unknown) {
      setState('issued');
      setErrorMessage(err instanceof Error ? err.message : 'Microphone access denied.');
      showToast('Microphone access denied for verification.', 'error');
    }
  };

  const handleStopAndVerify = async () => {
    if (!challengeData) return;
    setState('verifying');

    const sampleRate = audioCtxRef.current?.sampleRate || 16000;
    const buffers = pcmBuffersRef.current;

    cleanupAudio();

    const totalSamples = buffers.reduce((acc, b) => acc + b.length, 0);
    if (totalSamples < sampleRate * 0.4) {
      setState('error');
      setErrorMessage('Recording was too short to analyse (under 0.4s).');
      return;
    }

    const flatSamples = new Float32Array(totalSamples);
    let offset = 0;
    for (const b of buffers) {
      flatSamples.set(b, offset);
      offset += b.length;
    }

    const wavBlob = encodeWavBlob(flatSamples, sampleRate);

    try {
      const res = await api.verifyChallenge(challengeData.challenge_id, wavBlob);
      setVerifyResult(res);
      setState('result');
      onVerificationComplete?.(res);
      if (res.verdict === 'PASSED') {
        sound.playAuthenticChime();
      } else {
        sound.playRiskPulse();
      }
      showToast(`Challenge completed: ${res.verdict}`, res.verdict === 'PASSED' ? 'success' : 'warn');
    } catch (err: unknown) {
      setState('error');
      setErrorMessage(err instanceof Error ? err.message : 'Verification failed.');
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm animate-in fade-in duration-200"
      role="dialog"
      aria-modal="true"
      aria-labelledby="challenge-modal-title"
    >
      <div className="card-apple-elevated w-full max-w-xl overflow-hidden shadow-2xl flex flex-col">
        {/* Modal Header */}
        <div className="px-6 py-5 border-b border-[var(--border-hairline)] flex items-center justify-between bg-[var(--bg-surface-subtle)]">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-[var(--accent-blue-subtle)] flex items-center justify-center text-[var(--accent-blue)]">
              <KeyRound className="w-4 h-4" />
            </div>
            <div>
              <h2 id="challenge-modal-title" className="text-base font-semibold text-[var(--text-primary)] tracking-tight">
                Active Verification Challenge
              </h2>
              <div className="text-xs text-[var(--text-muted)]">Real-time latency &amp; synthesis test</div>
            </div>
          </div>
          <GlassButton
            variant="icon"
            onClick={onClose}
            aria-label="Close modal"
            icon={<X className="w-4 h-4" />}
          />
        </div>

        {/* Modal Body */}
        <div className="p-6 sm:p-7 space-y-6">
          {/* State: Ready */}
          {state === 'ready' && (
            <div className="space-y-5 text-center py-2">
              <div className="max-w-md mx-auto space-y-2">
                <p className="text-sm text-[var(--text-secondary)] leading-relaxed">
                  When passive acoustic scores remain elevated, issue a spoken challenge. A pre-rendered clone cannot
                  answer; a live synthesis pipeline answers late.
                </p>
                <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-2xl border border-[var(--border-hairline)] text-xs text-[var(--text-muted)] text-left space-y-1">
                  <div className="flex items-center gap-1.5 text-[var(--text-primary)] font-medium">
                    <Clock className="w-3.5 h-3.5 text-[var(--accent-blue)]" />
                    <span>Server-Side Prompt Integrity</span>
                  </div>
                  <p>
                    The expected answer is intentionally kept on the server. Response latency is measured from the
                    moment speech playback ends.
                  </p>
                </div>
              </div>
              <div className="pt-2">
                <GlassButton variant="primary" size="lg" onClick={handleIssueChallenge}>
                  Mint &amp; issue challenge
                </GlassButton>
              </div>
            </div>
          )}

          {/* State: Issuing or Verifying */}
          {(state === 'issuing' || state === 'verifying') && (
            <div className="py-12 text-center space-y-3">
              <div className="w-8 h-8 border-2 border-[var(--accent-blue)] border-t-transparent rounded-full animate-spin mx-auto" />
              <div className="text-sm font-medium text-[var(--text-primary)]">
                {state === 'issuing' ? 'Minting challenge token...' : 'Analyzing response onset and content...'}
              </div>
            </div>
          )}

          {/* State: Challenge Issued / Speaking / Recording */}
          {(state === 'issued' || state === 'speaking' || state === 'recording') && challengeData && (
            <div className="space-y-5">
              <div className="text-center space-y-2">
                <div className="text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">Spoken Challenge Prompt</div>
                <div className="bg-[var(--accent-blue-subtle)] border border-[var(--accent-blue-border)] rounded-2xl p-5 text-2xl font-mono font-semibold text-[var(--text-primary)] tracking-widest">
                  {challengeData.prompt}
                </div>
              </div>

              <div className="text-xs text-[var(--text-muted)] bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)]">
                <strong>Tip:</strong> Read the prompt clearly or click <em>Speak aloud</em>. Recording begins immediately
                when prompt playback ends.
              </div>

              {/* Action Buttons & Status */}
              <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
                {state !== 'recording' ? (
                  <div className="flex items-center gap-2.5">
                    <GlassButton
                      variant="primary"
                      icon={<Volume2 className="w-4 h-4" />}
                      onClick={handleSpeakAndListen}
                      disabled={state === 'speaking'}
                    >
                      {state === 'speaking' ? 'Speaking prompt...' : 'Speak aloud & listen'}
                    </GlassButton>
                    <GlassButton
                      variant="secondary"
                      onClick={handleStartRecording}
                      disabled={state === 'speaking'}
                    >
                      Record manually
                    </GlassButton>
                  </div>
                ) : (
                  <div className="flex items-center gap-3">
                    <GlassButton
                      variant="danger"
                      icon={<Square className="w-4 h-4 fill-current" />}
                      onClick={handleStopAndVerify}
                    >
                      Stop &amp; verify
                    </GlassButton>
                    <div className="flex items-center gap-2 font-mono text-sm text-[var(--signal-coral)]">
                      <span className="w-2 h-2 rounded-full bg-[var(--signal-coral)] animate-ping" />
                      <span>Recording: {recordSeconds.toFixed(1)}s</span>
                    </div>
                  </div>
                )}

                <div className="text-xs font-mono text-[var(--text-muted)]">
                  Token: <span className="text-[var(--text-secondary)]">{challengeData.challenge_id.slice(0, 8)}</span>
                </div>
              </div>
            </div>
          )}

          {/* State: Result */}
          {state === 'result' && verifyResult && (
            <div className="space-y-5 py-2">
              <div className="flex items-center justify-between pb-3 border-b border-[var(--border-hairline)]">
                <div>
                  <div className="text-xs font-mono text-[var(--text-muted)] uppercase">Verdict</div>
                  <div className="text-xl font-semibold text-[var(--text-primary)] mt-0.5 flex items-center gap-2">
                    {verifyResult.verdict === 'PASSED' ? (
                      <ShieldCheck className="w-5 h-5 text-[var(--signal-green)]" />
                    ) : (
                      <ShieldAlert className="w-5 h-5 text-[var(--signal-coral)]" />
                    )}
                    <span>{verifyResult.verdict}</span>
                  </div>
                </div>
                <SignalBadge type="challenge" value={verifyResult.verdict} />
              </div>

              {/* Metrics Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
                <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)]">
                  <span className="text-[var(--text-muted)] block text-[10px] uppercase">Content Match</span>
                  <span className="text-base font-semibold text-[var(--text-primary)] tabular-nums">
                    {(verifyResult.content_score * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)]">
                  <span className="text-[var(--text-muted)] block text-[10px] uppercase">Onset Latency</span>
                  <span className="text-base font-semibold text-[var(--text-primary)] tabular-nums">
                    {verifyResult.onset_s !== null ? formatSeconds(verifyResult.onset_s) : 'No speech'}
                  </span>
                </div>
                <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)]">
                  <span className="text-[var(--text-muted)] block text-[10px] uppercase">Passive Risk</span>
                  <span className="text-base font-semibold text-[var(--text-primary)] tabular-nums">
                    {formatProbability(verifyResult.passive_risk)}
                  </span>
                </div>
                <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)]">
                  <span className="text-[var(--text-muted)] block text-[10px] uppercase">Transcribed</span>
                  <span className="text-sm font-medium text-[var(--text-primary)] truncate block" title={verifyResult.heard}>
                    {verifyResult.heard || '—'}
                  </span>
                </div>
              </div>

              {/* Explanatory Reasons */}
              {verifyResult.reasons && verifyResult.reasons.length > 0 && (
                <div className="bg-[var(--bg-surface-subtle)] p-3.5 rounded-xl border border-[var(--border-hairline)] space-y-1">
                  <div className="text-xs font-medium text-[var(--signal-amber)] flex items-center gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    <span>Observations</span>
                  </div>
                  <ul className="text-xs text-[var(--text-muted)] list-disc list-inside space-y-0.5">
                    {verifyResult.reasons.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div className="pt-2 flex justify-end gap-2.5">
                <GlassButton variant="secondary" onClick={handleIssueChallenge}>
                  New challenge
                </GlassButton>
                <GlassButton variant="primary" onClick={onClose}>
                  Done &amp; close
                </GlassButton>
              </div>
            </div>
          )}

          {/* State: Error */}
          {state === 'error' && (
            <div className="space-y-4 py-4 text-center">
              <div className="w-10 h-10 rounded-full bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] flex items-center justify-center mx-auto">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">Verification Error</h3>
                <p className="text-xs text-[var(--text-muted)] max-w-sm mx-auto">{errorMessage || 'An error occurred.'}</p>
              </div>
              <div className="pt-2 flex justify-center gap-2">
                <GlassButton variant="secondary" onClick={handleIssueChallenge}>
                  Retry challenge
                </GlassButton>
                <GlassButton variant="ghost" onClick={onClose}>
                  Cancel
                </GlassButton>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
