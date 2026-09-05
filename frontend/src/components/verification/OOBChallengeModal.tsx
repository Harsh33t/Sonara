import React, { useState, useEffect, useRef } from 'react';
import { api } from '../../lib/api';
import { OOBChannel, OOBChallengeData, OOBVerifyResponse } from '../../types/sonara';
import {
  MessageSquare,
  Smartphone,
  Send,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  Clock,
  X,
  Copy,
  Check,
  ShieldCheck,
  Bell,
  Sparkles,
  Zap,
  RotateCcw,
  Info,
} from 'lucide-react';
import { useApp } from '../../app/providers';
import { sound } from '../../lib/soundEngine';

export interface OOBChallengeModalProps {
  isOpen: boolean;
  onClose: () => void;
  callId?: string;
  defaultReason?: string;
  onVerificationComplete?: (result: OOBVerifyResponse) => void;
}

type OOBModalState = 'configure' | 'dispatching' | 'dispatched' | 'verifying' | 'result';
type CarrierMode = 'simulated' | 'twilio';

export const OOBChallengeModal: React.FC<OOBChallengeModalProps> = ({
  isOpen,
  onClose,
  callId,
  defaultReason = 'Acoustic or scam-script risk elevated (Digital Arrest / KYC)',
  onVerificationComplete,
}) => {
  const { showToast } = useApp();
  const [modalState, setModalState] = useState<OOBModalState>('configure');
  const [channel, setChannel] = useState<OOBChannel>('sms');
  // Default to simulated to protect user's 100 free Twilio SMS quota!
  const [carrierMode, setCarrierMode] = useState<CarrierMode>('simulated');
  const [recipientPhone, setRecipientPhone] = useState<string>('+91 92588 42110');
  const [reason, setReason] = useState<string>(defaultReason);

  const [challenge, setChallenge] = useState<OOBChallengeData | null>(null);
  const [demoMode, setDemoMode] = useState<boolean>(true);
  const [digits, setDigits] = useState<string[]>(['', '', '', '', '', '']);
  const [verifyResult, setVerifyResult] = useState<OOBVerifyResponse | null>(null);
  const [secondsRemaining, setSecondsRemaining] = useState<number>(180);
  const [copied, setCopied] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const inputRefs = useRef<(HTMLInputElement | null)[]>([]);

  // Sync reason if defaultReason updates
  useEffect(() => {
    if (defaultReason) setReason(defaultReason);
  }, [defaultReason]);

  // Reset state on open/close
  useEffect(() => {
    if (!isOpen) {
      setModalState('configure');
      setChallenge(null);
      setDigits(['', '', '', '', '', '']);
      setVerifyResult(null);
      setErrorMessage(null);
      setSecondsRemaining(180);
    }
  }, [isOpen]);

  // 180-second countdown timer once dispatched
  useEffect(() => {
    if (modalState !== 'dispatched' || secondsRemaining <= 0) return;
    const interval = window.setInterval(() => {
      setSecondsRemaining((prev) => {
        if (prev <= 1) {
          clearInterval(interval);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
    return () => clearInterval(interval);
  }, [modalState, secondsRemaining]);

  if (!isOpen) return null;

  const handleDispatch = async () => {
    try {
      setModalState('dispatching');
      setErrorMessage(null);
      sound.playHapticTick();
      const res = await api.dispatchOob({
        channel,
        recipient_phone: recipientPhone,
        call_id: callId,
        reason,
        mode: carrierMode,
      });

      if (res.status === 'ok') {
        setChallenge(res.challenge);
        setDemoMode(res.demo_mode);
        setSecondsRemaining(res.challenge.expires_in_s || 180);
        setModalState('dispatched');
        sound.playChallengeAlert();

        if (res.challenge.gateway.startsWith('twilio')) {
          showToast(`Real SMS dispatched via Twilio to ${res.challenge.masked_phone}`, 'success');
        } else {
          showToast('Out-of-band verification dispatched (Simulated Mode)', 'info');
        }

        // Auto-focus first input box after render
        setTimeout(() => inputRefs.current[0]?.focus(), 150);
      } else {
        setModalState('configure');
        setErrorMessage('Failed to dispatch out-of-band verification.');
      }
    } catch (err: unknown) {
      setModalState('configure');
      setErrorMessage(err instanceof Error ? err.message : 'Network error during dispatch.');
    }
  };

  const handleDigitChange = (index: number, val: string) => {
    // Handle paste of full 6-digit code
    if (val.length > 1) {
      const clean = val.replace(/\D/g, '').slice(0, 6);
      if (clean.length > 0) {
        const newDigits = [...digits];
        for (let i = 0; i < 6; i++) {
          newDigits[i] = clean[i] || '';
        }
        setDigits(newDigits);
        const nextIdx = Math.min(clean.length, 5);
        inputRefs.current[nextIdx]?.focus();
        if (clean.length === 6) {
          triggerVerification(clean);
        }
      }
      return;
    }

    const digit = val.replace(/\D/g, '');
    const newDigits = [...digits];
    newDigits[index] = digit;
    setDigits(newDigits);

    if (digit && index < 5) {
      inputRefs.current[index + 1]?.focus();
    }

    const fullCode = newDigits.join('');
    if (fullCode.length === 6) {
      triggerVerification(fullCode);
    }
  };

  const handleKeyDown = (index: number, e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Backspace' && !digits[index] && index > 0) {
      inputRefs.current[index - 1]?.focus();
    }
  };

  const triggerVerification = async (codeToVerify: string) => {
    if (!challenge || codeToVerify.length !== 6) return;

    try {
      setModalState('verifying');
      setErrorMessage(null);
      const res = await api.verifyOob({
        challenge_id: challenge.id,
        token: codeToVerify,
        call_id: callId,
      });

      setVerifyResult(res);
      setModalState('result');

      if (res.verified) {
        sound.playAuthenticChime();
        showToast('Secondary channel possession confirmed & token burned', 'success');
      } else {
        sound.playRiskPulse();
        showToast(res.message || 'Verification token failed', 'warn');
      }

      if (onVerificationComplete) {
        onVerificationComplete(res);
      }
    } catch (err: unknown) {
      setModalState('dispatched');
      setErrorMessage(err instanceof Error ? err.message : 'Verification endpoint error.');
    }
  };

  const handleCopyDemoOtp = () => {
    if (!challenge?.token) return;
    navigator.clipboard.writeText(challenge.token);
    setCopied(true);
    sound.playHapticTick();
    setTimeout(() => setCopied(false), 2000);
  };

  const handleAutoFillOtp = () => {
    if (challenge?.token) {
      sound.playHapticTick();
      const code = challenge.token;
      setDigits(code.split(''));
      triggerVerification(code);
    }
  };

  const formatTimer = (secs: number) => {
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

  const currentCode = digits.join('');
  const isTwilioGateway = challenge?.gateway?.startsWith('twilio') || false;

  return (
    <div
      className="fixed inset-0 z-[100] flex items-center justify-center p-3 sm:p-6 bg-black/80 backdrop-blur-2xl animate-in fade-in duration-200"
      role="dialog"
      aria-modal="true"
      aria-labelledby="oob-modal-title"
    >
      <div className="w-full max-w-xl overflow-hidden shadow-[0_32px_96px_-16px_rgba(0,0,0,0.95),0_0_0_1px_rgba(255,255,255,0.08)_inset] flex flex-col border border-white/10 bg-[#090d16]/95 backdrop-blur-3xl text-[var(--text-primary)] rounded-3xl">
        {/* Specular Edge Highlight */}
        <div className="h-[1px] w-full bg-gradient-to-r from-transparent via-white/20 to-transparent" />

        {/* Modal Header */}
        <div className="px-6 py-4.5 border-b border-white/[0.08] flex items-center justify-between bg-white/[0.02]">
          <div className="flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-2xl bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center text-emerald-400 shadow-[0_0_16px_rgba(16,185,129,0.2)_inset]">
              <Smartphone className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 id="oob-modal-title" className="text-base font-semibold text-white tracking-tight">
                  Out-of-Band (OOB) Verification
                </h2>
                <span className="text-[10px] uppercase font-mono font-semibold tracking-wider px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                  {carrierMode === 'simulated' ? 'Simulated Gateway' : 'Twilio Carrier'}
                </span>
              </div>
              <div className="text-xs text-[var(--text-muted)] mt-0.5">
                Secondary registered channel possession verification
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="w-8 h-8 rounded-full bg-white/5 hover:bg-white/10 border border-white/10 flex items-center justify-center text-slate-400 hover:text-white transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-6 sm:p-7 space-y-5 text-left">
          {/* Quota Friendly Note (Protects user's 100 free messages) */}
          <div className="bg-white/[0.02] border border-white/[0.07] rounded-2xl p-3.5 flex items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2.5">
              <Info className="w-4 h-4 text-emerald-400 shrink-0" />
              <span className="text-[var(--text-secondary)] text-[11px] leading-relaxed">
                {carrierMode === 'simulated' ? (
                  <>
                    <b className="text-emerald-300">Simulated Mode Active</b> &middot; Consumes <b className="text-white">0 SMS credits</b>. Handset preview rendered on-screen.
                  </>
                ) : (
                  <>
                    <b className="text-amber-300">Live Twilio Carrier</b> &middot; Consumes <b className="text-white">1 real SMS</b> from your ~100 free trial balance.
                  </>
                )}
              </span>
            </div>
            <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded bg-white/5 text-[var(--text-muted)] border border-white/10 shrink-0">
              {carrierMode === 'simulated' ? 'Unlimited / ₹0' : '100 Free Tier'}
            </span>
          </div>

          {/* State 1: Configure Dispatch */}
          {modalState === 'configure' && (
            <div className="space-y-5">
              {/* Carrier Delivery Engine Selector */}
              <div className="space-y-2">
                <label className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Carrier Delivery Engine
                </label>
                <div className="grid grid-cols-2 gap-3">
                  {/* Card 1: Simulated Gateway (Default, 0 cost) */}
                  <button
                    type="button"
                    onClick={() => {
                      setCarrierMode('simulated');
                      sound.playHapticTick();
                    }}
                    className={`flex flex-col justify-between p-3.5 rounded-2xl border transition-all cursor-pointer text-left relative overflow-hidden ${
                      carrierMode === 'simulated'
                        ? 'bg-emerald-500/[0.08] border-emerald-500/50 shadow-[0_0_24px_-4px_rgba(16,185,129,0.2)]'
                        : 'bg-white/[0.02] border-white/[0.08] hover:bg-white/[0.05] opacity-80'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <div className="w-7 h-7 rounded-xl bg-emerald-500/20 flex items-center justify-center text-emerald-400">
                        <Sparkles className="w-3.5 h-3.5" />
                      </div>
                      <span className="text-[9px] font-mono font-bold tracking-wider px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                        FREE &middot; 0 CREDITS
                      </span>
                    </div>
                    <div>
                      <div className="font-semibold text-white text-xs">Simulated Gateway</div>
                      <div className="text-[11px] text-[var(--text-muted)] mt-0.5">
                        Instant demo with handset preview card
                      </div>
                    </div>
                  </button>

                  {/* Card 2: Twilio Live SMS (Consumes trial SMS) */}
                  <button
                    type="button"
                    onClick={() => {
                      setCarrierMode('twilio');
                      sound.playHapticTick();
                    }}
                    className={`flex flex-col justify-between p-3.5 rounded-2xl border transition-all cursor-pointer text-left relative overflow-hidden ${
                      carrierMode === 'twilio'
                        ? 'bg-cyan-500/[0.08] border-cyan-500/50 shadow-[0_0_24px_-4px_rgba(6,182,212,0.2)]'
                        : 'bg-white/[0.02] border-white/[0.08] hover:bg-white/[0.05] opacity-80'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <div className="w-7 h-7 rounded-xl bg-cyan-500/20 flex items-center justify-center text-cyan-400">
                        <Zap className="w-3.5 h-3.5" />
                      </div>
                      <span className="text-[9px] font-mono font-bold tracking-wider px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 border border-cyan-500/30">
                        REAL SMS &middot; 1 CREDIT
                      </span>
                    </div>
                    <div>
                      <div className="font-semibold text-white text-xs">Twilio Live Carrier</div>
                      <div className="text-[11px] text-[var(--text-muted)] mt-0.5">
                        Delivers actual SMS to registered phone
                      </div>
                    </div>
                  </button>
                </div>
              </div>

              {/* Bearer Channel: SMS vs WhatsApp */}
              <div className="space-y-2">
                <label className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Verification Bearer Channel
                </label>
                <div className="grid grid-cols-2 gap-3">
                  <button
                    type="button"
                    onClick={() => {
                      setChannel('sms');
                      sound.playHapticTick();
                    }}
                    className={`flex items-center gap-2.5 p-3 rounded-xl border text-xs transition-all cursor-pointer ${
                      channel === 'sms'
                        ? 'bg-white/10 border-white/20 text-white font-medium shadow-sm'
                        : 'bg-white/[0.02] border-white/[0.06] text-[var(--text-muted)] hover:bg-white/[0.04]'
                    }`}
                  >
                    <MessageSquare className="w-3.5 h-3.5 text-emerald-400" />
                    <span>SMS OTP Token</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setChannel('whatsapp');
                      sound.playHapticTick();
                    }}
                    className={`flex items-center gap-2.5 p-3 rounded-xl border text-xs transition-all cursor-pointer ${
                      channel === 'whatsapp'
                        ? 'bg-white/10 border-white/20 text-white font-medium shadow-sm'
                        : 'bg-white/[0.02] border-white/[0.06] text-[var(--text-muted)] hover:bg-white/[0.04]'
                    }`}
                  >
                    <Smartphone className="w-3.5 h-3.5 text-cyan-400" />
                    <span>WhatsApp Notification</span>
                  </button>
                </div>
              </div>

              {/* Recipient Phone Input */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <label className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Customer Registered MSISDN (On File)
                  </label>
                  <button
                    type="button"
                    onClick={() => setRecipientPhone('+91 92588 42110')}
                    className="text-[10px] text-emerald-400 hover:text-emerald-300 font-mono transition-colors flex items-center gap-1 cursor-pointer"
                  >
                    <RotateCcw className="w-2.5 h-2.5" />
                    <span>Reset (+91 92588 42110)</span>
                  </button>
                </div>
                <div className="relative">
                  <div className="absolute left-3.5 top-1/2 -translate-y-1/2 flex items-center gap-1.5 text-xs font-mono text-[var(--text-muted)] pointer-events-none">
                    <span>🇮🇳</span>
                    <span>TEL:</span>
                  </div>
                  <input
                    type="text"
                    value={recipientPhone}
                    onChange={(e) => setRecipientPhone(e.target.value)}
                    placeholder="+91 92588 42110"
                    className="w-full pl-18 pr-4 py-3 rounded-2xl border border-white/[0.10] bg-black/40 text-white font-mono text-sm focus:outline-none focus:border-emerald-500/70 focus:ring-2 focus:ring-emerald-500/20 transition-all shadow-inner"
                  />
                </div>
                <div className="text-[11px] text-[var(--text-muted)]">
                  Pre-registered contact of the authentic account holder. Never accept phone numbers dictated over call.
                </div>
              </div>

              {/* Automated Threat Trigger */}
              <div className="space-y-1.5">
                <label className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                  Automated Threat Rationale
                </label>
                <div className="px-3.5 py-2.5 rounded-xl border border-rose-500/25 bg-rose-500/[0.08] text-xs text-rose-300 font-mono flex items-center gap-2.5">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-rose-400" />
                  <span className="truncate">{reason}</span>
                </div>
              </div>

              {errorMessage && (
                <div className="flex items-center gap-2 p-3.5 rounded-xl bg-rose-500/15 border border-rose-500/30 text-rose-300 text-xs">
                  <AlertTriangle className="w-4 h-4 shrink-0" />
                  <span>{errorMessage}</span>
                </div>
              )}

              <div className="pt-2 flex items-center justify-end gap-3">
                <button
                  type="button"
                  onClick={onClose}
                  className="px-5 py-2.5 rounded-full text-xs font-medium text-slate-400 hover:text-white hover:bg-white/5 transition-colors cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={handleDispatch}
                  className="px-6 py-2.5 rounded-full text-xs font-semibold bg-emerald-500 hover:bg-emerald-400 text-black shadow-[0_0_24px_rgba(16,185,129,0.3)] transition-all flex items-center gap-2 cursor-pointer active:scale-98"
                >
                  <Send className="w-3.5 h-3.5" />
                  <span>Dispatch OOB Challenge</span>
                </button>
              </div>
            </div>
          )}

          {/* State 2: Dispatching */}
          {modalState === 'dispatching' && (
            <div className="py-16 text-center space-y-4">
              <div className="w-10 h-10 border-2 border-emerald-400 border-t-transparent rounded-full animate-spin mx-auto" />
              <div className="space-y-1">
                <div className="text-sm font-semibold text-white">
                  Dispatching Cryptographic Token...
                </div>
                <div className="text-xs text-[var(--text-muted)] font-mono">
                  Bearer: {channel.toUpperCase()} &middot; Gateway: {carrierMode === 'twilio' ? 'Twilio Verify API' : 'Simulated Gateway'}
                </div>
              </div>
            </div>
          )}

          {/* State 3: Dispatched & Awaiting Verification */}
          {modalState === 'dispatched' && challenge && (
            <div className="space-y-5">
              {/* Delivery Receipt Header */}
              <div className="bg-white/[0.02] border border-white/[0.08] rounded-2xl p-4 flex items-center justify-between shadow-sm">
                <div className="flex items-center gap-3">
                  <div className="w-8 h-8 rounded-xl bg-emerald-500/20 flex items-center justify-center text-emerald-400">
                    <CheckCircle2 className="w-4 h-4" />
                  </div>
                  <div>
                    <div className="text-xs font-semibold text-white uppercase tracking-wider flex items-center gap-2">
                      <span>{challenge.gateway.toUpperCase()} GATEWAY</span>
                      {isTwilioGateway ? (
                        <span className="px-1.5 py-0.2 bg-cyan-500/20 text-cyan-300 rounded font-mono text-[9px]">
                          LIVE CELLULAR SMS
                        </span>
                      ) : (
                        <span className="px-1.5 py-0.2 bg-emerald-500/20 text-emerald-300 rounded font-mono text-[9px]">
                          0 CREDITS / FREE
                        </span>
                      )}
                    </div>
                    <div className="text-xs text-[var(--text-muted)] font-mono">
                      Ref: {challenge.delivery_id} &middot; Dest: {challenge.masked_phone}
                    </div>
                  </div>
                </div>
                <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-black/50 border border-white/10 text-emerald-300 font-mono text-xs font-bold">
                  <Clock className="w-3.5 h-3.5" />
                  <span>{formatTimer(secondsRemaining)}</span>
                </div>
              </div>

              {/* Twilio Carrier Notice Banner */}
              {isTwilioGateway && (
                <div className="p-4 rounded-2xl bg-cyan-950/20 border border-cyan-500/30 text-xs space-y-1.5">
                  <div className="font-semibold text-cyan-300 flex items-center gap-2">
                    <Zap className="w-4 h-4 text-cyan-400" />
                    <span>Carrier SMS Dispatched via Twilio Verify</span>
                  </div>
                  <p className="text-[var(--text-secondary)] text-[11px] leading-relaxed">
                    Check your mobile phone (<b className="text-white font-mono">{challenge.masked_phone}</b>).
                    Enter the 6-digit code received via SMS.
                  </p>
                </div>
              )}

              {/* Simulated Customer Handset Push Notification Banner (Demo Mode) */}
              {(demoMode || !isTwilioGateway) && challenge.token && (
                <div className="rounded-2xl border border-amber-500/30 bg-gradient-to-b from-amber-950/20 to-slate-900/60 p-4 space-y-3 shadow-md">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 text-xs font-semibold text-amber-300 uppercase tracking-wider">
                      <Bell className="w-3.5 h-3.5 text-amber-400" />
                      <span>Simulated Customer Handset (Demo Mode)</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={handleCopyDemoOtp}
                        className="text-xs text-amber-300 hover:text-white flex items-center gap-1 px-2.5 py-1 rounded-lg bg-amber-500/10 border border-amber-500/20 transition-colors cursor-pointer"
                      >
                        {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                        <span>{copied ? 'Copied' : 'Copy'}</span>
                      </button>
                      <button
                        type="button"
                        onClick={handleAutoFillOtp}
                        className="text-xs font-bold text-black bg-amber-400 hover:bg-amber-300 px-3 py-1 rounded-lg transition-colors flex items-center gap-1.5 cursor-pointer shadow-sm"
                      >
                        <Sparkles className="w-3 h-3" />
                        <span>Auto-Fill &amp; Verify</span>
                      </button>
                    </div>
                  </div>

                  {/* Realistic iOS / Android Push Notification Card */}
                  <div className="p-3.5 rounded-xl bg-black/70 border border-white/[0.10] text-xs space-y-1 shadow-inner">
                    <div className="flex items-center justify-between text-[10px] text-[var(--text-muted)] font-mono">
                      <span className="flex items-center gap-1.5 text-white font-semibold">
                        <MessageSquare className="w-3 h-3 text-emerald-400" />
                        <span>MESSAGES &middot; SONARA SECURITY</span>
                      </span>
                      <span>just now</span>
                    </div>
                    <p className="text-white font-mono text-xs leading-relaxed">
                      SONARA: Your secondary verification code is{' '}
                      <b className="text-amber-300 text-sm font-extrabold tracking-widest underline decoration-amber-400">
                        {challenge.token}
                      </b>
                      . Valid for 3 minutes.
                    </p>
                  </div>
                </div>
              )}

              {/* Segmented 6-Digit Code Entry Box */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <label className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Enter 6-Digit Code Stated by Caller
                  </label>
                  <span className="text-[11px] font-mono text-[var(--text-muted)]">
                    Single-use verification token
                  </span>
                </div>

                <div className="flex justify-center gap-2 sm:gap-3">
                  {digits.map((digit, idx) => (
                    <input
                      key={idx}
                      ref={(el) => { inputRefs.current[idx] = el; }}
                      type="text"
                      inputMode="numeric"
                      maxLength={idx === 0 ? 6 : 1}
                      value={digit}
                      onChange={(e) => handleDigitChange(idx, e.target.value)}
                      onKeyDown={(e) => handleKeyDown(idx, e)}
                      className={`w-11 h-14 sm:w-13 sm:h-15 text-center text-2xl font-mono font-bold rounded-2xl border bg-black/40 text-white outline-none transition-all ${
                        digit
                          ? 'border-emerald-500/80 ring-2 ring-emerald-500/20 bg-emerald-950/20'
                          : 'border-white/[0.12] focus:border-cyan-400 focus:ring-2 focus:ring-cyan-400/20'
                      }`}
                    />
                  ))}
                </div>

                <div className="pt-2 flex justify-center">
                  <button
                    type="button"
                    disabled={currentCode.length !== 6 || secondsRemaining <= 0}
                    onClick={() => triggerVerification(currentCode)}
                    className="px-8 py-3 rounded-full text-xs font-semibold bg-emerald-500 hover:bg-emerald-400 text-black shadow-[0_0_24px_rgba(16,185,129,0.35)] transition-all cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                  >
                    Verify Token
                  </button>
                </div>
              </div>

              {secondsRemaining <= 0 && (
                <div className="text-xs text-rose-400 font-bold text-center bg-rose-500/10 p-3 rounded-xl border border-rose-500/20">
                  Verification token has expired (180s TTL elapsed). Please re-dispatch challenge.
                </div>
              )}
            </div>
          )}

          {/* State 4: Verifying */}
          {modalState === 'verifying' && (
            <div className="py-16 text-center space-y-4">
              <div className="w-10 h-10 border-2 border-emerald-400 border-t-transparent rounded-full animate-spin mx-auto" />
              <div className="space-y-1">
                <div className="text-sm font-semibold text-white">
                  Validating Cryptographic Token...
                </div>
                <div className="text-xs text-[var(--text-muted)] font-mono">
                  Burning challenge record to prevent replay attacks
                </div>
              </div>
            </div>
          )}

          {/* State 5: Result Screen */}
          {modalState === 'result' && verifyResult && (
            <div className="space-y-6 text-center py-4">
              {verifyResult.verified ? (
                <div className="space-y-5">
                  <div className="w-16 h-16 rounded-2xl bg-emerald-500/20 border border-emerald-500/40 flex items-center justify-center text-emerald-400 mx-auto shadow-[0_0_24px_rgba(16,185,129,0.25)]">
                    <CheckCircle2 className="w-8 h-8" />
                  </div>
                  <div className="space-y-1.5">
                    <h3 className="text-xl font-bold text-white tracking-tight">
                      Identity Possession Confirmed
                    </h3>
                    <p className="text-xs text-[var(--text-secondary)] max-w-md mx-auto leading-relaxed">
                      Customer demonstrated possession of registered secondary channel ({challenge?.masked_phone}).
                    </p>
                  </div>

                  <div className="bg-emerald-950/20 p-4 rounded-2xl border border-emerald-500/30 text-xs text-left space-y-1.5">
                    <div className="font-semibold text-emerald-400 flex items-center gap-1.5">
                      <ShieldCheck className="w-4 h-4" />
                      <span>Zero-Replay Security Attestation</span>
                    </div>
                    <p className="text-[var(--text-secondary)] text-[11px] leading-relaxed">
                      The single-use cryptographic token has been burned server-side. Subsequent verification attempts with this code will be rejected to protect against relay attacks.
                    </p>
                  </div>
                </div>
              ) : (
                <div className="space-y-5">
                  <div className="w-16 h-16 rounded-2xl bg-rose-500/20 border border-rose-500/40 flex items-center justify-center text-rose-400 mx-auto shadow-[0_0_24px_rgba(244,63,94,0.25)]">
                    <XCircle className="w-8 h-8" />
                  </div>
                  <div className="space-y-1.5">
                    <h3 className="text-xl font-bold text-rose-300 tracking-tight">
                      Secondary Verification Failed
                    </h3>
                    <p className="text-xs text-[var(--text-secondary)] max-w-md mx-auto leading-relaxed">
                      {verifyResult.message || 'Incorrect verification token submitted by caller.'}
                    </p>
                  </div>

                  <div className="bg-rose-500/10 p-4 rounded-2xl border border-rose-500/25 text-xs text-left space-y-1.5 text-rose-200">
                    <div className="font-semibold text-rose-300">Operator Defensive Advisory</div>
                    <p className="text-[11px] leading-relaxed text-rose-200/80">
                      Caller could not prove possession of the registered phone number. Maintain defensive posture. Do NOT release wire transfers or credentials without supervisor authorization.
                    </p>
                  </div>
                </div>
              )}

              <div className="pt-2 flex justify-center gap-3">
                {!verifyResult.verified && (
                  <button
                    type="button"
                    onClick={() => {
                      setModalState('configure');
                      setDigits(['', '', '', '', '', '']);
                    }}
                    className="px-5 py-2.5 rounded-full text-xs font-medium text-slate-300 hover:text-white bg-white/5 hover:bg-white/10 border border-white/10 transition-colors cursor-pointer"
                  >
                    Try Again
                  </button>
                )}
                <button
                  type="button"
                  onClick={onClose}
                  className="px-8 py-2.5 rounded-full text-xs font-semibold bg-white text-black hover:bg-slate-200 transition-colors cursor-pointer"
                >
                  Done
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
