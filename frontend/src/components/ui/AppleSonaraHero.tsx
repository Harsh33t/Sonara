"use client";

import React from "react";
import { motion } from "motion/react";
import {
  Mic,
  MicOff,
  UploadCloud,
  PhoneCall,
  ShieldCheck,
  RotateCcw,
  Lock,
  Radio,
  Cpu,
  Fingerprint,
  ArrowUpRight,
  Activity,
  Clock,
} from "lucide-react";
import { useNavigate } from "react-router-dom";
import { ChunkResult, RiskBand, SessionSummary } from "../../types/sonara";
import { formatProbability, formatSeconds } from "../../lib/formatters";
import { SignalBadge } from "../feedback/SignalBadge";
import { VoicePresenceVisualizer } from "../feedback/VoicePresenceVisualizer";

export interface AppleSonaraHeroProps {
  hasActiveSession: boolean;
  isMicActive: boolean;
  isUploading: boolean;
  protectionState: string;
  currentBand?: RiskBand;
  currentChunk?: ChunkResult | null;
  sessionSummary?: SessionSummary | null;
  history: ChunkResult[];
  callElapsedSeconds: number;
  onToggleMicrophone: () => void;
  onFileUpload: (file: File) => void;
  onRequestChallenge: () => void;
  onResetSession: () => void;
  fileInputRef?: React.RefObject<HTMLInputElement | null>;
}

/**
 * Apple & Palantir Precision Defense Hero
 * Combines Aceternity coordinate photon beam lines with Apple SF Pro typography,
 * liquid glass chassis, and a live 3D product telemetry cockpit.
 */
export const AppleSonaraHero: React.FC<AppleSonaraHeroProps> = ({
  hasActiveSession,
  isMicActive,
  isUploading,
  protectionState,
  currentBand = "NO ACTION",
  currentChunk,
  sessionSummary,
  history,
  callElapsedSeconds,
  onToggleMicrophone,
  onFileUpload,
  onRequestChallenge,
  onResetSession,
  fileInputRef,
}) => {
  const navigate = useNavigate();

  const headlineText = !hasActiveSession
    ? "Protect the next important decision."
    : protectionState === "not_enough_evidence"
    ? "Not enough evidence yet."
    : protectionState === "no_action"
    ? "Speech authenticity confirmed."
    : protectionState === "elevated"
    ? "Elevated synthetic risk detected."
    : protectionState === "recommend_verification"
    ? "Verification recommended immediately."
    : protectionState === "analyzing"
    ? "Analyzing speech stream in real time..."
    : "Protection session complete.";

  const leadDescription = !hasActiveSession
    ? "Voice evidence, identity vault, and request intent in one view. Evaluates live audio for generative vocoders and real-time speech cloning."
    : protectionState === "not_enough_evidence"
    ? "Keep the caller speaking naturally. Sonara requires 4.0s sliding speech windows to calibrate neural acoustic baselines."
    : protectionState === "recommend_verification"
    ? "The voice signal remained elevated across consecutive speech windows. Verify caller identity before releasing funds or credentials."
    : protectionState === "elevated"
    ? "Acoustic markers show elevated synthetic probability. Continue monitoring and issue active biometric verification if funds are requested."
    : "Calibrated probabilities remain well within bonafide baselines. Zero vocoder synthesis artifacts observed.";

  const words = headlineText.split(" ");

  return (
    <div className="relative mx-auto my-4 sm:my-6 flex max-w-6xl flex-col items-center justify-center select-none">
      {/* ─── PALANTIR COORDINATE LASER HAIRLINES WITH TRAVELING PHOTON BEAMS ─── */}
      {/* Left border & traveling vertical laser */}
      <div className="absolute inset-y-0 left-0 h-full w-px bg-[var(--border-hairline)] pointer-events-none">
        <div className="absolute h-48 w-px bg-gradient-to-b from-transparent via-[var(--accent-blue)] to-transparent animate-laser-y" />
      </div>

      {/* Right border & traveling vertical laser */}
      <div className="absolute inset-y-0 right-0 h-full w-px bg-[var(--border-hairline)] pointer-events-none">
        <div className="absolute h-48 w-px bg-gradient-to-b from-transparent via-[var(--signal-cyan)] to-transparent animate-laser-y-delayed" />
      </div>

      {/* Bottom border & traveling horizontal laser */}
      <div className="absolute inset-x-0 bottom-0 h-px w-full bg-[var(--border-hairline)] pointer-events-none">
        <div className="absolute h-px w-64 bg-gradient-to-r from-transparent via-[var(--accent-blue)] to-transparent animate-laser-x" />
      </div>

      {/* Corner coordinate crosshairs (Hardware schematics) */}
      <span className="absolute -top-2 -left-2 text-[var(--text-muted)] font-mono text-xs select-none opacity-50 z-20">
        +
      </span>
      <span className="absolute -top-2 -right-2 text-[var(--text-muted)] font-mono text-xs select-none opacity-50 z-20">
        +
      </span>
      <span className="absolute -bottom-2 -left-2 text-[var(--text-muted)] font-mono text-xs select-none opacity-50 z-20">
        +
      </span>
      <span className="absolute -bottom-2 -right-2 text-[var(--text-muted)] font-mono text-xs select-none opacity-50 z-20">
        +
      </span>

      {/* ─── HERO CONTENT STAGE ────────────────────────────────────────── */}
      <div className="w-full px-6 sm:px-10 py-10 sm:py-14 text-center relative z-10 flex flex-col items-center">
        {/* Eyebrow Capsule (Apple Hardware Badge) */}
        <motion.div
          initial={{ opacity: 0, y: -6 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3 }}
          className="inline-flex items-center gap-2.5 px-3.5 py-1 rounded-full text-xs font-medium border border-[var(--border-glass)] bg-[var(--bg-surface-glass)] backdrop-blur-xl mb-6 shadow-xs"
        >
          <span className="relative flex h-2 w-2">
            <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${isMicActive ? 'bg-[var(--signal-coral)]' : 'bg-[var(--signal-green)]'}`} />
            <span className={`relative inline-flex rounded-full h-2 w-2 ${isMicActive ? 'bg-[var(--signal-coral)]' : 'bg-[var(--signal-green)]'}`} />
          </span>
          <span className="font-mono text-[11px] text-[var(--text-secondary)] tracking-wider uppercase">
            {isMicActive
              ? `Live Stream • ${formatSeconds(callElapsedSeconds)}`
              : "AASIST Neural Engine • Real-Time Voice Protection"}
          </span>
          {hasActiveSession && (
            <span className="border-l border-[var(--border-hairline)] pl-2">
              <SignalBadge type="band" value={currentBand} />
            </span>
          )}
        </motion.div>

        {/* Dynamic Editorial Headline with Word-by-Word Blur-In */}
        <h1 className="relative z-10 mx-auto max-w-4xl text-center font-display font-semibold tracking-tight text-3xl sm:text-5xl lg:text-6xl text-[var(--text-primary)] leading-[1.08] min-h-[70px] sm:min-h-[110px] flex flex-wrap justify-center items-center">
          {words.map((word, index) => (
            <motion.span
              key={`${headlineText}-${index}`}
              initial={{ opacity: 0, filter: "blur(6px)", y: 8 }}
              animate={{ opacity: 1, filter: "blur(0px)", y: 0 }}
              transition={{
                duration: 0.32,
                delay: index * 0.05,
                ease: [0.16, 1, 0.3, 1],
              }}
              className="mr-2.5 inline-block"
            >
              {word}
            </motion.span>
          ))}
        </h1>

        {/* Editorial Subheadline */}
        <motion.p
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.35, delay: 0.2 }}
          className="relative z-10 mx-auto max-w-2xl py-4 text-center text-sm sm:text-base text-[var(--text-secondary)] leading-relaxed font-normal"
        >
          {leadDescription}
        </motion.p>

        {/* Apple Action Button Capsule Row */}
        <motion.div
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.35, delay: 0.3 }}
          className="relative z-10 mt-6 flex flex-wrap items-center justify-center gap-3.5"
        >
          {!hasActiveSession ? (
            <>
              {/* Primary Action Button */}
              <button
                onClick={onToggleMicrophone}
                className="inline-flex items-center justify-center gap-2.5 px-7 py-3 text-sm font-medium tracking-tight rounded-full bg-[var(--accent-blue)] hover:bg-[var(--accent-blue-hover)] text-white shadow-md transition-all duration-200 hover:-translate-y-0.5 active:scale-[0.98] cursor-pointer"
              >
                <Mic className="w-4 h-4" />
                <span>Start live protection</span>
              </button>

              {/* Secondary Upload Button */}
              <label
                htmlFor="apple-hero-upload-input"
                className="inline-flex items-center justify-center gap-2 px-6 py-3 text-sm font-medium tracking-tight rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl text-[var(--text-primary)] hover:border-[var(--border-glass-hover)] shadow-xs transition-all duration-200 hover:-translate-y-0.5 active:scale-[0.98] cursor-pointer select-none"
              >
                <UploadCloud className="w-4 h-4 text-[var(--accent-blue)]" />
                <span>Analyze a recording</span>
                <input
                  ref={fileInputRef}
                  id="apple-hero-upload-input"
                  type="file"
                  accept="audio/*"
                  className="sr-only"
                  onChange={(e) => {
                    if (e.target.files && e.target.files[0]) {
                      onFileUpload(e.target.files[0]);
                      e.target.value = "";
                    }
                  }}
                />
              </label>

              {/* Tertiary Phone Defense Button */}
              <button
                onClick={() => navigate("/call")}
                className="inline-flex items-center justify-center gap-2 px-6 py-3 text-sm font-medium tracking-tight rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-glass-hover)] shadow-xs transition-all duration-200 hover:-translate-y-0.5 active:scale-[0.98] cursor-pointer"
              >
                <PhoneCall className="w-4 h-4 text-[var(--accent-blue)]" />
                <span>Phone Call Defense</span>
              </button>
            </>
          ) : (
            <>
              {isMicActive ? (
                <button
                  onClick={onToggleMicrophone}
                  className="inline-flex items-center justify-center gap-2 px-6 py-2.5 text-sm font-medium tracking-tight rounded-full bg-[var(--signal-coral)] hover:brightness-110 text-white shadow-md transition-all duration-200 hover:-translate-y-0.5 active:scale-[0.98] cursor-pointer"
                >
                  <MicOff className="w-4 h-4" />
                  <span>Stop stream</span>
                </button>
              ) : (
                <button
                  onClick={onToggleMicrophone}
                  className="inline-flex items-center justify-center gap-2 px-6 py-2.5 text-sm font-medium tracking-tight rounded-full bg-[var(--accent-blue)] hover:bg-[var(--accent-blue-hover)] text-white shadow-md transition-all duration-200 hover:-translate-y-0.5 active:scale-[0.98] cursor-pointer"
                >
                  <Mic className="w-4 h-4" />
                  <span>Resume stream</span>
                </button>
              )}

              <button
                onClick={onRequestChallenge}
                className="inline-flex items-center justify-center gap-2 px-6 py-2.5 text-sm font-medium tracking-tight rounded-full border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl text-[var(--text-primary)] hover:border-[var(--border-glass-hover)] shadow-xs transition-all duration-200 hover:-translate-y-0.5 active:scale-[0.98] cursor-pointer"
              >
                <ShieldCheck className="w-4 h-4 text-[var(--accent-blue)]" />
                <span>Request challenge</span>
              </button>

              <button
                onClick={onResetSession}
                className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-medium tracking-tight rounded-full border border-[var(--border-hairline)] bg-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--border-subtle)] transition-all duration-200 active:scale-[0.98] cursor-pointer"
              >
                <RotateCcw className="w-4 h-4" />
                <span>Reset</span>
              </button>
            </>
          )}
        </motion.div>

        {/* Privacy Preserved Micro-Notice */}
        <div className="mt-4 flex items-center gap-2 text-xs text-[var(--text-muted)]">
          <Lock className="w-3.5 h-3.5 text-[var(--accent-blue)]" />
          <span>Raw speech is evaluated in RAM and discarded immediately.</span>
        </div>

        {/* ─── GOATED 3D HARDWARE SHOWCASE STAGE (LIVE TELEMETRY COCKPIT) ──── */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.4, ease: [0.16, 1, 0.3, 1] }}
          className="relative z-10 mt-10 sm:mt-14 w-full max-w-4xl glass-chassis-3d rounded-3xl p-4 sm:p-6 overflow-hidden border border-[var(--border-glass)]"
        >
          {/* Mac / VisionOS Hardware Chrome Header */}
          <div className="flex items-center justify-between pb-4 mb-4 border-b border-[var(--border-hairline)]">
            <div className="flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-[var(--text-muted)]/30" />
              <span className="w-2.5 h-2.5 rounded-full bg-[var(--text-muted)]/30" />
              <span className="w-2.5 h-2.5 rounded-full bg-[var(--text-muted)]/30" />
            </div>
            <div className="inline-flex items-center gap-1.5 px-3 py-0.5 rounded-full text-[11px] font-mono bg-[var(--bg-surface-subtle)] text-[var(--text-secondary)] border border-[var(--border-subtle)]">
              <Radio className="w-3 h-3 text-[var(--accent-blue)] animate-pulse" />
              <span>SONARA ACOUSTIC RADAR // LIVE TELEMETRY</span>
            </div>
            <div className="text-[11px] font-mono text-[var(--text-muted)] hidden sm:block">
              AASIST-WIDEBAND // 60 FPS
            </div>
          </div>

          {/* Interactive Core: Waveform & Dual Telemetry Readouts */}
          <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-center p-2 sm:p-4">
            {/* Left: Waveform Visualizer Stage */}
            <div className="md:col-span-6 flex flex-col items-center justify-center space-y-4">
              <VoicePresenceVisualizer
                isLive={isMicActive || isUploading}
                riskScore={currentChunk?.smoothed ?? 0}
              />
              <div className="text-center space-y-1">
                <div className="text-sm font-display font-medium text-[var(--text-primary)]">
                  {!hasActiveSession
                    ? "Standby Mode"
                    : isMicActive
                    ? "Listening to Live Stream..."
                    : "Analysis Complete"}
                </div>
                <div className="text-xs text-[var(--text-muted)] font-mono">
                  {!hasActiveSession
                    ? "Waiting for microphone stream or file upload"
                    : `${history.length} speech windows evaluated (${formatSeconds(
                        currentChunk?.speech_s || sessionSummary?.speech_s
                      )})`}
                </div>
              </div>
            </div>

            {/* Right: Real-time Telemetry Tiles */}
            <div className="md:col-span-6 grid grid-cols-2 gap-3 font-mono text-xs">
              {/* Tile 1: Current Risk */}
              <div className="p-3.5 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider block">
                  Current Risk
                </span>
                <span className="text-2xl font-semibold text-[var(--text-primary)] tabular-nums block">
                  {currentChunk?.smoothed != null
                    ? formatProbability(currentChunk.smoothed)
                    : "—"}
                </span>
                <span className="text-[10px] text-[var(--text-secondary)] block">
                  {currentChunk?.smoothed != null && currentChunk.smoothed >= 0.7
                    ? "Synthetic marker"
                    : currentChunk?.smoothed != null
                    ? "Authentic human"
                    : "Awaiting audio"}
                </span>
              </div>

              {/* Tile 2: Peak Risk */}
              <div className="p-3.5 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider block">
                  Peak Risk
                </span>
                <span className="text-2xl font-semibold text-[var(--text-primary)] tabular-nums block">
                  {currentChunk?.peak != null || sessionSummary?.peak != null
                    ? formatProbability(currentChunk?.peak || sessionSummary?.peak)
                    : "—"}
                </span>
                <span className="text-[10px] text-[var(--text-secondary)] block">
                  Max sustained score
                </span>
              </div>

              {/* Tile 3: Biometric Passband */}
              <div className="p-3.5 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider flex items-center gap-1">
                  <Fingerprint className="w-3 h-3 text-[var(--text-muted)]" />
                  <span>Biometric</span>
                </span>
                <span className="text-sm font-semibold text-[var(--text-primary)] block">
                  {hasActiveSession ? "Unenrolled" : "Standby"}
                </span>
                <span className="text-[10px] text-[var(--text-muted)] block">
                  Passive passband
                </span>
              </div>

              {/* Tile 4: Model Head */}
              <div className="p-3.5 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider flex items-center gap-1">
                  <Cpu className="w-3 h-3 text-[var(--text-muted)]" />
                  <span>Engine</span>
                </span>
                <span className="text-sm font-semibold text-[var(--text-primary)] truncate block">
                  AASIST.pt
                </span>
                <span className="text-[10px] text-[var(--signal-green)] block">
                  Ready // Calibrated
                </span>
              </div>
            </div>
          </div>
        </motion.div>

        {/* ─── FEATURED PLATFORM SUITES (QUICK LAUNCH CARDS) ─────────────────── */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.5, ease: [0.16, 1, 0.3, 1] }}
          className="mt-14 sm:mt-18 w-full max-w-4xl text-left"
        >
          <div className="flex items-center justify-between mb-5 px-1">
            <div>
              <h3 className="font-display font-semibold text-lg sm:text-xl text-[var(--text-primary)] tracking-tight">
                Featured Defense Modules
              </h3>
              <p className="text-xs sm:text-sm text-[var(--text-secondary)] mt-0.5">
                Access deep telemetry, two-party call interception, and forensic evidence suites.
              </p>
            </div>
            <span className="text-[11px] font-mono text-[var(--text-muted)] hidden sm:block">
              INTEGRATED WORKSPACE
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {/* Card 1: Call Defense */}
            <button
              onClick={() => navigate("/call")}
              className="group p-5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl hover:border-[var(--accent-blue)]/50 transition-all duration-200 hover:-translate-y-1 text-left flex flex-col justify-between min-h-[160px] cursor-pointer shadow-xs"
            >
              <div>
                <div className="w-8 h-8 rounded-xl bg-[var(--accent-blue-subtle)] flex items-center justify-center text-[var(--accent-blue)] mb-3 group-hover:scale-105 transition-transform">
                  <PhoneCall className="w-4 h-4" />
                </div>
                <h4 className="font-display font-semibold text-sm text-[var(--text-primary)] tracking-tight flex items-center justify-between">
                  <span>Call Defense</span>
                  <ArrowUpRight className="w-3.5 h-3.5 text-[var(--text-muted)] group-hover:text-[var(--accent-blue)] transition-colors" />
                </h4>
                <p className="text-xs text-[var(--text-muted)] mt-1.5 leading-relaxed">
                  Real-time two-party phone interception with mobile QR code sync.
                </p>
              </div>
              <div className="pt-3 border-t border-[var(--border-hairline)] text-[11px] font-mono text-[var(--accent-blue)]">
                Launch Call &rarr;
              </div>
            </button>

            {/* Card 2: Operator Console */}
            <button
              onClick={() => navigate("/ops")}
              className="group p-5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl hover:border-[var(--accent-blue)]/50 transition-all duration-200 hover:-translate-y-1 text-left flex flex-col justify-between min-h-[160px] cursor-pointer shadow-xs"
            >
              <div>
                <div className="w-8 h-8 rounded-xl bg-[var(--accent-blue-subtle)] flex items-center justify-center text-[var(--accent-blue)] mb-3 group-hover:scale-105 transition-transform">
                  <Activity className="w-4 h-4" />
                </div>
                <h4 className="font-display font-semibold text-sm text-[var(--text-primary)] tracking-tight flex items-center justify-between">
                  <span>Operator Console</span>
                  <ArrowUpRight className="w-3.5 h-3.5 text-[var(--text-muted)] group-hover:text-[var(--accent-blue)] transition-colors" />
                </h4>
                <p className="text-xs text-[var(--text-muted)] mt-1.5 leading-relaxed">
                  Multi-call inspection queue, policy thresholds, and active challenge triage.
                </p>
              </div>
              <div className="pt-3 border-t border-[var(--border-hairline)] text-[11px] font-mono text-[var(--accent-blue)]">
                Open Console &rarr;
              </div>
            </button>

            {/* Card 3: Forensic Evidence */}
            <button
              onClick={() => navigate("/evidence")}
              className="group p-5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl hover:border-[var(--accent-blue)]/50 transition-all duration-200 hover:-translate-y-1 text-left flex flex-col justify-between min-h-[160px] cursor-pointer shadow-xs"
            >
              <div>
                <div className="w-8 h-8 rounded-xl bg-[var(--badge-amber-bg)] flex items-center justify-center text-[var(--signal-amber)] mb-3 group-hover:scale-105 transition-transform">
                  <ShieldCheck className="w-4 h-4" />
                </div>
                <h4 className="font-display font-semibold text-sm text-[var(--text-primary)] tracking-tight flex items-center justify-between">
                  <span>Evidence &amp; Telemetry</span>
                  <ArrowUpRight className="w-3.5 h-3.5 text-[var(--text-muted)] group-hover:text-[var(--signal-amber)] transition-colors" />
                </h4>
                <p className="text-xs text-[var(--text-muted)] mt-1.5 leading-relaxed">
                  AASIST feature decomposition, radar, and benchmark split EER validation.
                </p>
              </div>
              <div className="pt-3 border-t border-[var(--border-hairline)] text-[11px] font-mono text-[var(--signal-amber)]">
                Inspect Evidence &rarr;
              </div>
            </button>

            {/* Card 4: Call History */}
            <button
              onClick={() => navigate("/history")}
              className="group p-5 rounded-2xl border border-[var(--border-hairline)] bg-[var(--bg-surface-glass)] backdrop-blur-xl hover:border-[var(--accent-blue)]/50 transition-all duration-200 hover:-translate-y-1 text-left flex flex-col justify-between min-h-[160px] cursor-pointer shadow-xs"
            >
              <div>
                <div className="w-8 h-8 rounded-xl bg-[var(--border-subtle)] flex items-center justify-center text-[var(--text-muted)] mb-3 group-hover:scale-105 transition-transform">
                  <Clock className="w-4 h-4" />
                </div>
                <h4 className="font-display font-semibold text-sm text-[var(--text-primary)] tracking-tight flex items-center justify-between">
                  <span>Call History</span>
                  <ArrowUpRight className="w-3.5 h-3.5 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition-colors" />
                </h4>
                <p className="text-xs text-[var(--text-muted)] mt-1.5 leading-relaxed">
                  Historic call records, forensic transcripts, and challenge audit logs.
                </p>
              </div>
              <div className="pt-3 border-t border-[var(--border-hairline)] text-[11px] font-mono text-[var(--text-muted)] group-hover:text-[var(--text-primary)] transition-colors">
                View Ledger &rarr;
              </div>
            </button>
          </div>
        </motion.div>
      </div>
    </div>
  );
};

export default AppleSonaraHero;
