import React, { useState, useEffect, useRef, useCallback } from 'react';
import { useSearchParams } from 'react-router-dom';
import { QRCodeSVG } from 'qrcode.react';
import {
  PhoneCall,
  PhoneOff,
  Volume2,
  Copy,
  Check,
  QrCode,
  Wifi,
  ShieldAlert,
  Info,
  Radio,
  AlertTriangle,
} from 'lucide-react';
import { WebRTCCallClient, CallStatus, LineQuality } from '../lib/webrtc';
import { ChunkResult, SemanticResponse } from '../types/sonara';
import { api } from '../lib/api';
import { sound } from '../lib/soundEngine';
import { useApp } from '../app/providers';
import { formatProbability, formatSeconds } from '../lib/formatters';
import { GlassButton } from '../components/buttons/GlassButton';
import { SignalBadge } from '../components/feedback/SignalBadge';
import { RiskTrajectoryChart } from '../components/charts/RiskTrajectoryChart';
import { SpectralWaterfall } from '../components/audio/SpectralWaterfall';
import { SemanticAnalysisCard } from '../components/signals/SemanticAnalysisCard';

export const CallDemoPage: React.FC = () => {
  const { showToast } = useApp();
  const [searchParams] = useSearchParams();
  const initialRoom = searchParams.get('room') || 'sonara';

  const [room, setRoom] = useState<string>(initialRoom);
  const [networkAddresses, setNetworkAddresses] = useState<string[]>([]);
  const [selectedAddress, setSelectedAddress] = useState<string>('');
  const [copied, setCopied] = useState<boolean>(false);

  const [callStatus, setCallStatus] = useState<CallStatus>({
    type: 'idle',
    message: 'Ready to connect',
    peerCount: 0,
  });
  const [isInCall, setIsInCall] = useState<boolean>(false);
  // True from the moment Join is pressed until the client is torn down. isInCall means
  // media is flowing; this means an attempt is in progress. Without the distinction a
  // negotiation that stalls leaves Join disabled and no Hang Up rendered, so the only
  // way out of a stuck connect is reloading the page.
  const [isActive, setIsActive] = useState<boolean>(false);
  const [callDuration, setCallDuration] = useState<number>(0);
  const [history, setHistory] = useState<ChunkResult[]>([]);
  const [currentScore, setCurrentScore] = useState<number | null>(null);
  const [peakScore, setPeakScore] = useState<number | null>(null);
  const [alertLevel, setAlertLevel] = useState<0 | 1 | 2>(0); // 0=none, 1=elevated, 2=critical
  const [lineQuality, setLineQuality] = useState<LineQuality | null>(null);
  const [semanticData, setSemanticData] = useState<SemanticResponse | null>(null);

  const remoteAudioRef = useRef<HTMLAudioElement | null>(null);
  const clientRef = useRef<WebRTCCallClient | null>(null);
  const highestAlertRef = useRef<number>(0);
  // Read inside onChunk, which closes over its first render, so it cannot be state.
  const lineReliableRef = useRef<boolean>(true);
  const periodicSemanticRef = useRef<number | null>(null);

  // Fetch LAN addresses for the QR code, with smart tunnel/domain detection
  useEffect(() => {
    let isMounted = true;
    const isLocal =
      window.location.hostname === 'localhost' ||
      window.location.hostname === '127.0.0.1';

    api
      .getNetworkAddresses()
      .then((res) => {
        if (!isMounted) return;
        const addrs = res.addresses || [];
        const combined =
          !isLocal && !addrs.includes(window.location.hostname)
            ? [window.location.hostname, ...addrs]
            : addrs;

        setNetworkAddresses(combined);
        if (!isLocal) {
          setSelectedAddress(window.location.hostname);
        } else if (addrs.length > 0) {
          setSelectedAddress(addrs[0]);
        } else {
          setSelectedAddress(window.location.hostname);
        }
      })
      .catch(() => {
        if (isMounted) {
          setSelectedAddress(window.location.hostname);
        }
      });

    return () => {
      isMounted = false;
    };
  }, []);

  const isStandardPort =
    (window.location.protocol === 'https:' && (window.location.port === '443' || !window.location.port)) ||
    (window.location.protocol === 'http:' && (window.location.port === '80' || !window.location.port));

  const currentPort = isStandardPort ? '' : `:${window.location.port}`;
  const effectiveHost = selectedAddress || window.location.hostname;
  const joinUrl = `${window.location.protocol}//${effectiveHost}${currentPort}/call?room=${encodeURIComponent(room.trim() || 'sonara')}`;

  const copyJoinUrl = useCallback(() => {
    navigator.clipboard.writeText(joinUrl).then(() => {
      setCopied(true);
      sound.playHapticTick();
      setTimeout(() => setCopied(false), 2000);
    });
  }, [joinUrl]);

  const handleTestChime = useCallback(() => {
    sound.playCallAdvisoryChime();
  }, []);

  const handleHangup = useCallback(() => {
    if (clientRef.current) {
      clientRef.current.hangup();
    }
    if (periodicSemanticRef.current) {
      clearInterval(periodicSemanticRef.current);
      periodicSemanticRef.current = null;
    }
    setIsInCall(false);
    setIsActive(false);
    highestAlertRef.current = 0;
    setAlertLevel(0);
  }, []);

  const handleJoin = useCallback(async () => {
    if (isActive) return;
    setIsActive(true);

    // Reset session states
    setHistory([]);
    setCurrentScore(null);
    setPeakScore(null);
    setCallDuration(0);
    highestAlertRef.current = 0;
    setAlertLevel(0);
    setSemanticData(null);

    const client = new WebRTCCallClient({
      onStatusChange: (status) => {
        setCallStatus(status);
        if (status.type === 'live') {
          setIsInCall(true);
          setIsActive(true);
        } else if (status.type === 'peer_left') {
          // Still in the room, just alone in it. The attempt stays active so the next
          // device can walk straight in without anyone pressing Join again.
          setIsInCall(false);
        } else if (status.type === 'ended' || status.type === 'idle' || status.type === 'error') {
          setIsInCall(false);
          setIsActive(false);
        } else if (status.type === 'failed') {
          setIsInCall(false);
        }
      },
      onRemoteStream: (stream) => {
        if (remoteAudioRef.current) {
          remoteAudioRef.current.srcObject = stream;
        }
      },
      onChunk: (chunk) => {
        setHistory((prev) => [...prev, chunk]);
        setCurrentScore(chunk.smoothed);
        setPeakScore(chunk.peak);

        // A starved link puts the audio outside the distribution the detector was fitted
        // on - Opus falls back to SILK, which codes speech parametrically and leaves the
        // same artefacts synthesis does. Escalating on that is how a genuine caller gets
        // accused for having bad wifi, so the alert is withheld while the line is poor.
        // The score still displays and the trajectory still draws; only the accusation
        // waits for evidence the model is entitled to give.
        if (!lineReliableRef.current) {
          return;
        }

        // Evaluate alert escalation
        let level: 0 | 1 | 2 = 0;
        if (chunk.band === 'RECOMMEND VERIFICATION') {
          level = 2;
        } else if (chunk.band === 'ELEVATED') {
          level = 1;
        }

        if (level > highestAlertRef.current) {
          highestAlertRef.current = level;
          setAlertLevel(level);
          sound.playCallAdvisoryChime();
        }
      },
      onSemantic: (result) => {
        setSemanticData(result);
        if (result.scam_patterns && result.scam_patterns.level !== 'none' && result.scam_patterns.matches.length > 0) {
          const label = result.scam_patterns.pattern_label || result.scam_patterns.matches.map((m) => m.label).join(', ');
          showToast(
            `Scam detected (${label}): ${result.scam_patterns.level.toUpperCase()} risk`,
            'error'
          );
          sound.playCallAdvisoryChime();
        } else if (result.level === 'elevated' || result.level === 'high') {
          showToast(`Semantic risk elevated: ${result.level}`, 'warn');
        }
      },
      onLineQuality: (quality) => {
        lineReliableRef.current = quality.reliable;
        setLineQuality(quality);
      },
      onDurationTick: (secs) => {
        setCallDuration(secs);
      },
      onError: (err) => {
        console.error('WebRTC Error:', err);
      },
    });

    clientRef.current = client;

    try {
      await client.join(room);
    } catch {
      setIsInCall(false);
      setIsActive(false);
    }
  }, [isActive, room, showToast]);

  // Option B: Periodic mid-call semantic analysis of remote audio leg.
  // Every 30s while in call, capture rolling audio slice and POST to /semantic.
  useEffect(() => {
    if (!isInCall) {
      if (periodicSemanticRef.current) {
        clearInterval(periodicSemanticRef.current);
        periodicSemanticRef.current = null;
      }
      return;
    }

    const runPeriodicSemantic = async () => {
      const client = clientRef.current;
      if (!client) return;
      try {
        const blob = await client.capturePeriodicBlob();
        if (!blob || blob.size < 4096) return;
        const formData = new FormData();
        formData.append('transcript', '');
        formData.append('file', blob, 'call_slice.webm');
        const res = await fetch('/semantic', { method: 'POST', body: formData });
        if (res.ok) {
          const data: SemanticResponse = await res.json();
          setSemanticData(data);
          if (data.scam_patterns && data.scam_patterns.level !== 'none' && data.scam_patterns.matches.length > 0) {
            const label = data.scam_patterns.pattern_label || data.scam_patterns.matches.map((m) => m.label).join(', ');
            showToast(
              `Live scam warning (${label}): ${data.scam_patterns.level.toUpperCase()}`,
              'error'
            );
            sound.playCallAdvisoryChime();
          } else if (data.level === 'elevated' || data.level === 'high') {
            showToast(`Semantic risk elevated: ${data.level}`, 'warn');
          }
        }
      } catch (err) {
        console.debug('Periodic remote semantic assessment skipped:', err);
      }
    };

    periodicSemanticRef.current = window.setInterval(runPeriodicSemantic, 30000);
    return () => {
      if (periodicSemanticRef.current) {
        clearInterval(periodicSemanticRef.current);
        periodicSemanticRef.current = null;
      }
    };
  }, [isInCall, showToast]);

  useEffect(() => {
    return () => {
      if (clientRef.current) {
        clientRef.current.hangup();
      }
      if (periodicSemanticRef.current) {
        clearInterval(periodicSemanticRef.current);
        periodicSemanticRef.current = null;
      }
    };
  }, []);

  const getStatusColor = () => {
    if (callStatus.type === 'live') return 'bg-success-green text-success-green';
    if (
      callStatus.type === 'connecting' ||
      callStatus.type === 'negotiating' ||
      callStatus.type === 'requesting_permission' ||
      callStatus.type === 'waiting' ||
      callStatus.type === 'peer_left'
    )
      return 'bg-amber-advisory text-amber-advisory';
    if (callStatus.type === 'failed' || callStatus.type === 'error')
      return 'bg-coral-urgent text-coral-urgent';
    return 'bg-text-muted text-text-muted';
  };

  return (
    <div className="space-y-8 pb-20 max-w-5xl mx-auto animate-in fade-in duration-300">
      {/* Audio element for listening to remote leg (sr-only keeps playback active) */}
      <audio ref={remoteAudioRef} autoPlay playsInline className="sr-only" aria-hidden="true" />

      {/* ─── Editorial Header ─────────────────────────────────────────── */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-6 pb-6 border-b border-[var(--border-hairline)]">
        <div>
          <span className="text-xs font-medium text-[var(--accent-blue)] tracking-wide uppercase flex items-center gap-1.5">
            <Radio className="w-3.5 h-3.5 animate-pulse" />
            Peer-to-Peer Intercept
          </span>
          <h1 className="font-display text-3xl sm:text-4xl lg:text-5xl font-semibold text-[var(--text-primary)] tracking-tight mt-1.5 leading-[1.15]">
            Live WebRTC Call Defense
          </h1>
          <p className="text-[15px] text-[var(--text-secondary)] mt-2 max-w-2xl leading-relaxed">
            Bi-directional WebRTC connection with pinned 48kHz Opus. Connects two devices and scores the incoming leg in real time.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <GlassButton
            variant="secondary"
            size="sm"
            icon={<Volume2 className="w-4 h-4" />}
            onClick={handleTestChime}
            title="Play the calibrated two-tone warning chime"
          >
            Test Chime
          </GlassButton>
        </div>
      </div>

      {/* ─── Line Quality Guard ───────────────────────────────────────
          Says out loud that the score is being withheld, and why. A quiet suppression
          would look identical to a clean call, which is the wrong thing to show an
          operator deciding whether to release money. */}
      {isInCall && lineQuality && !lineQuality.reliable && (
        <div
          role="status"
          aria-live="polite"
          className="card-apple p-5 border border-[var(--signal-amber)] bg-[var(--signal-amber)]/10"
        >
          <div className="flex items-center justify-between gap-4">
            <div>
              <p className="text-sm font-semibold text-[var(--signal-amber)]">
                Line degraded — acoustic verdict withheld
              </p>
              <p className="text-xs text-[var(--text-secondary)] mt-1">
                Receiving {lineQuality.bitrateKbps} kbps. Below ~20 kbps Opus codes speech
                parametrically, which leaves the same artefacts synthesis does — the acoustic
                signal cannot separate the two, so it is not reported. Use the live challenge
                to verify this caller.
              </p>
            </div>
            <span className="font-mono text-xs text-[var(--text-secondary)] whitespace-nowrap">
              {lineQuality.bitrateKbps} kbps
            </span>
          </div>
        </div>
      )}

      {/* ─── High-Priority Forensic Alert Banner ──────────────────────── */}
      {alertLevel > 0 && (
        <div
          role="alert"
          aria-live="assertive"
          className={`card-apple p-6 sm:p-7 border transition-all duration-300 animate-in slide-in-from-top-4 ${
            alertLevel === 2
              ? 'border-[var(--signal-coral)] bg-[var(--signal-coral)]/10'
              : 'border-[var(--signal-amber)] bg-[var(--signal-amber)]/10'
          }`}
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div
                className={`w-10 h-10 rounded-2xl flex items-center justify-center flex-shrink-0 ${
                  alertLevel === 2
                    ? 'bg-[var(--signal-coral)]/20 text-[var(--signal-coral)]'
                    : 'bg-[var(--signal-amber)]/20 text-[var(--signal-amber)]'
                }`}
              >
                <ShieldAlert className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span
                    className={`text-[10px] font-mono tracking-widest uppercase px-2 py-0.5 rounded border font-semibold ${
                      alertLevel === 2
                        ? 'border-[var(--signal-coral)] text-[var(--signal-coral)]'
                        : 'border-[var(--signal-amber)] text-[var(--signal-amber)]'
                    }`}
                  >
                    {alertLevel === 2 ? 'Synthetic Voice Suspected' : 'Unusual Voice Pattern'}
                  </span>
                  <span className="text-xs font-mono text-[var(--text-muted)]">
                    Peak: {formatProbability(peakScore ?? 0)}
                  </span>
                </div>
                <h2 className="font-display text-xl sm:text-2xl font-bold text-[var(--text-primary)] mt-1">
                  {alertLevel === 2
                    ? 'This caller may be an AI synthesized voice'
                    : 'Incoming acoustics deviate from authentic human speech'}
                </h2>
              </div>
            </div>
          </div>

          <div className="mt-4 text-sm text-[var(--text-secondary)] leading-relaxed space-y-2">
            <p>
              Sonara has scored sustained high synthetic markers on the incoming line (peak{' '}
              <strong className="text-[var(--text-primary)] font-mono">{formatProbability(peakScore ?? 0)}</strong>{' '}
              over {callDuration}s). <strong>Treat this call as unverified.</strong>
            </p>
            <ul className="list-disc list-inside space-y-1 text-xs sm:text-sm pt-1 text-[var(--text-secondary)]">
              <li>
                <strong className="text-[var(--text-primary)]">Do not act on sensitive demands</strong> — money transfers, OTPs, or passwords.
              </li>
              <li>
                <strong className="text-[var(--text-primary)]">Hang up and redial</strong> on an established phone number you already own.
              </li>
              <li>
                <strong className="text-[var(--text-primary)]">Pose a personal question</strong> only the true individual would know; listen for latency or evasion.
              </li>
            </ul>
          </div>

          <div className="mt-4 pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] flex items-center justify-between">
            <span>Sonara advises human verification &middot; Never terminates calls automatically.</span>
          </div>
        </div>
      )}

      {/* ─── India Scam Pattern Alert Banner ──────────────────────────── */}
      {semanticData?.scam_patterns && semanticData.scam_patterns.level !== 'none' && semanticData.scam_patterns.matches.length > 0 && (
        <div
          role="alert"
          aria-live="assertive"
          className="card-apple p-6 sm:p-7 border border-[var(--signal-coral)] bg-[var(--signal-coral)]/10 transition-all duration-300 animate-in slide-in-from-top-4 space-y-3"
        >
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-2xl flex items-center justify-center flex-shrink-0 bg-[var(--signal-coral)]/20 text-[var(--signal-coral)]">
              <AlertTriangle className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-mono tracking-widest uppercase px-2 py-0.5 rounded border font-semibold border-[var(--signal-coral)] text-[var(--signal-coral)]">
                  India Scam Script Flagged &middot; {semanticData.scam_patterns.level.toUpperCase()} Risk
                </span>
              </div>
              <h2 className="font-display text-xl sm:text-2xl font-bold text-[var(--text-primary)] mt-1">
                Active {semanticData.scam_patterns.pattern_label || semanticData.scam_patterns.matches.map((m) => m.label).join(' / ')} recognized
              </h2>
            </div>
          </div>
          <p className="text-sm text-[var(--text-secondary)] leading-relaxed">
            The remote party is using conversational pressure scripts typical of Indian financial fraud syndicates. <strong>Do not transfer funds, do not share OTP or UPI PINs, and do not comply with threats of digital arrest or account suspension.</strong>
          </p>
        </div>
      )}

      {/* ─── Join & QR Code Card (Second Device Connection) ───────────── */}
      <div className="card-apple p-6 sm:p-7 space-y-6">
        <div className="flex flex-col md:flex-row md:items-start justify-between gap-6">
          <div className="space-y-3 flex-1 min-w-0">
            <div className="flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-[var(--accent-blue)]" />
              <span className="text-xs font-mono uppercase tracking-widest text-[var(--text-muted)] font-semibold">
                Device Pairing &amp; QR Link
              </span>
            </div>

            <h2 className="font-display text-lg sm:text-xl font-semibold text-[var(--text-primary)]">
              Open on your second device (Phone or PC)
            </h2>

            <p className="text-xs sm:text-sm text-[var(--text-muted)] leading-relaxed max-w-xl">
              Scan the QR code or tap the URL on your mobile browser. Pick the address that shares the same network (e.g. your mobile hotspot or Wi-Fi subnet).
            </p>

            <div className="p-3 rounded-xl bg-amber-500/[0.08] border border-amber-500/[0.2] text-xs text-[var(--signal-amber)] leading-relaxed space-y-1">
              <span className="font-semibold block">📱 Mobile Browser Setup Note:</span>
              <span>
                Because Sonara operates on a local self-signed TLS certificate during evaluation, tap <em>&ldquo;Advanced&rdquo;</em> &rarr; <em>&ldquo;Proceed to site&rdquo;</em> on your phone browser and grant microphone access. WebRTC audio requires HTTPS.
              </span>
            </div>

            {/* Address Selector Pills */}
            {networkAddresses.length > 0 && (
              <div className="space-y-1.5 pt-2">
                <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase tracking-wider flex items-center gap-1.5">
                  <Wifi className="w-3 h-3" /> Available Network Interfaces:
                </span>
                <div className="flex flex-wrap gap-2">
                  {networkAddresses.map((addr) => (
                    <button
                      key={addr}
                      type="button"
                      onClick={() => {
                        setSelectedAddress(addr);
                        sound.playHapticTick();
                      }}
                      className={`px-3.5 py-1.5 rounded-full text-xs font-mono transition-all cursor-pointer ${
                        selectedAddress === addr
                          ? 'bg-[var(--accent-blue)] text-white shadow-sm font-semibold'
                          : 'bg-[var(--btn-secondary-bg)] border border-[var(--btn-secondary-border)] text-[var(--text-secondary)] hover:border-[var(--accent-blue)]'
                      }`}
                    >
                      {addr}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* URL Display and Copy Button */}
            <div className="flex items-center gap-2 pt-2 max-w-lg">
              <div className="flex-1 px-3.5 py-2.5 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] font-mono text-xs text-[var(--text-primary)] truncate select-all">
                {joinUrl}
              </div>
              <GlassButton
                variant="secondary"
                size="sm"
                icon={copied ? <Check className="w-3.5 h-3.5 text-[var(--signal-green)]" /> : <Copy className="w-3.5 h-3.5" />}
                onClick={copyJoinUrl}
              >
                {copied ? 'Copied' : 'Copy'}
              </GlassButton>
            </div>
          </div>

          {/* QR Code Container */}
          <div className="flex flex-col items-center justify-center p-4 rounded-2xl bg-white text-black shadow-md border border-[var(--border-hairline)] flex-shrink-0">
            <QRCodeSVG
              value={joinUrl}
              size={132}
              level="M"
              includeMargin={false}
              className="rounded"
            />
            <span className="text-[10px] font-mono font-medium text-gray-500 mt-2 flex items-center gap-1">
              <QrCode className="w-3 h-3" /> Scan with Camera
            </span>
          </div>
        </div>
      </div>

      {/* ─── Call Setup & Controls ───────────────────────────────────── */}
      <div className="card-apple p-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-[var(--border-hairline)]">
          <div className="flex items-center gap-3">
            <div className="relative">
              <span className={`w-3 h-3 rounded-full block ${getStatusColor()}`} />
              {callStatus.type === 'live' && (
                <span className="w-3 h-3 rounded-full absolute top-0 left-0 animate-ping bg-success-green opacity-75" />
              )}
            </div>
            <div>
              <div className="text-xs font-mono uppercase tracking-wider text-[var(--text-muted)] flex items-center gap-2">
                <span>Connection Status</span>
                {history.length > 0 && (
                  <SignalBadge type="band" value={history[history.length - 1].band} />
                )}
              </div>
              <div className="font-semibold text-sm text-[var(--text-primary)]">
                {callStatus.message}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs font-mono text-[var(--text-muted)]">Room:</span>
            <input
              type="text"
              value={room}
              disabled={isActive}
              onChange={(e) => setRoom(e.target.value)}
              placeholder="room name"
              className="px-3.5 py-1.5 rounded-lg text-xs font-mono bg-[var(--btn-secondary-bg)] border border-[var(--btn-secondary-border)] text-[var(--text-primary)] focus:outline-none focus:border-[var(--accent-blue)] transition-colors w-32"
            />

            {!isActive ? (
              <GlassButton
                variant="primary"
                size="sm"
                icon={<PhoneCall className="w-3.5 h-3.5" />}
                onClick={handleJoin}
              >
                Join Call
              </GlassButton>
            ) : (
              <GlassButton
                variant="danger"
                size="sm"
                icon={<PhoneOff className="w-3.5 h-3.5" />}
                onClick={handleHangup}
              >
                {isInCall ? 'Hang Up' : 'Cancel'}
              </GlassButton>
            )}
          </div>
        </div>

        {/* Live Forensic Readouts Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
          <div className="p-4 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] block">
              Current Risk
            </span>
            <span
              className={`font-display text-2xl sm:text-3xl font-bold tabular-nums block ${
                (currentScore ?? 0) >= 0.7
                  ? 'text-[var(--signal-coral)]'
                  : (currentScore ?? 0) >= 0.5
                  ? 'text-[var(--signal-amber)]'
                  : 'text-[var(--text-primary)]'
              }`}
            >
              {currentScore !== null ? formatProbability(currentScore) : '0.0%'}
            </span>
          </div>

          <div className="p-4 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] block">
              Peak Sustained
            </span>
            <span
              className={`font-display text-2xl sm:text-3xl font-bold tabular-nums block ${
                (peakScore ?? 0) >= 0.7
                  ? 'text-[var(--signal-coral)]'
                  : (peakScore ?? 0) >= 0.5
                  ? 'text-[var(--signal-amber)]'
                  : 'text-[var(--text-primary)]'
              }`}
            >
              {peakScore !== null ? formatProbability(peakScore) : '0.0%'}
            </span>
          </div>

          <div className="p-4 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] block">
              Call Duration
            </span>
            <span className="font-display text-2xl sm:text-3xl font-bold tabular-nums text-[var(--text-primary)] block">
              {formatSeconds(callDuration)}
            </span>
          </div>

          <div className="p-4 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] block">
              Windows Scored
            </span>
            <span className="font-display text-2xl sm:text-3xl font-bold tabular-nums text-[var(--text-primary)] block">
              {history.length}
            </span>
          </div>

          <div className="p-4 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
            <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] block">
              Precision Tier
            </span>
            <span
              className="font-display text-lg sm:text-xl font-bold tabular-nums text-[var(--accent-blue)] block truncate"
              title={history.length > 0 ? history[history.length - 1].eer_tier : undefined}
            >
              {history.length > 0 && history[history.length - 1].eer_tier
                ? (history[history.length - 1].eer_tier?.split(' ')[0] ?? 'Tier') + ' ' + (history[history.length - 1].eer_tier?.split(' ')[1] ?? '1')
                : 'Tier 1'}
            </span>
            <span className="text-[10px] font-mono text-[var(--text-muted)] block truncate">
              {history.length > 0 && history[history.length - 1].confidence != null
                ? `${formatProbability(history[history.length - 1].confidence)} conf`
                : 'Awaiting speech'}
            </span>
          </div>
        </div>

        {/* Live Spectral Waterfall */}
        <div className="space-y-2 pt-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-[var(--text-secondary)]">
              Incoming Spectral FFT &middot; 64-Band Harmonic Energy
            </span>
            <span className="font-mono text-[var(--text-muted)] text-[11px]">
              {isInCall ? 'Incoming Stream Active' : 'Sensor Standby'}
            </span>
          </div>
          <div className="rounded-2xl overflow-hidden border border-[var(--border-hairline)] bg-black p-2 shadow-inner">
            <SpectralWaterfall isActive={isInCall} score={currentScore ?? 0} height={115} />
          </div>
        </div>

        {/* Real-time Trajectory Chart */}
        <div className="space-y-2 pt-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-[var(--text-secondary)]">
              Incoming Leg Risk Trajectory
            </span>
            <span className="font-mono text-[var(--text-muted)] text-[11px]">
              4s window &middot; 0.5s hop &middot; Wideband Opus
            </span>
          </div>
          <div className="rounded-2xl overflow-hidden border border-[var(--border-hairline)] bg-[var(--bg-surface-subtle)]/40 p-3">
            <RiskTrajectoryChart history={history} height={220} />
          </div>
        </div>

        {/* Semantic & India Scam Taxonomy Readout */}
        <div className="pt-2">
          <SemanticAnalysisCard externalResult={semanticData} liveSession={isInCall} />
        </div>

        {/* Technical Guidance Note */}
        <div className="p-4 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] text-xs text-[var(--text-muted)] leading-relaxed space-y-1.5">
          <div className="flex items-center gap-1.5 font-medium text-[var(--text-secondary)]">
            <Info className="w-3.5 h-3.5 text-[var(--accent-blue)]" /> Technical Posture &amp; Channel Notes:
          </div>
          <p>
            Scoring evaluates the <strong>incoming caller&apos;s audio leg</strong> peer-to-peer. The Sonara server acts solely as an encrypted WebRTC signalling relay and <strong>never captures or stores raw caller voice data</strong>.
          </p>
          <p>
            The SDP configuration pins Opus wideband transmission (<code className="font-mono text-[var(--accent-blue)]">maxaveragebitrate=48000, usedtx=0</code>) to prevent codec starve artifacts that could induce false alerts on authentic speech.
          </p>
        </div>
      </div>
    </div>
  );
};
export default CallDemoPage;
