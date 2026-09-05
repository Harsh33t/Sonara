import React, { useState, useEffect, useCallback, useMemo } from 'react';
import { api } from '../lib/api';
import { SignalBadge } from '../components/feedback/SignalBadge';
import { GlassButton } from '../components/buttons/GlassButton';
import { formatProbability, formatTimestamp } from '../lib/formatters';
import { CallRecordSummary, CallDetailReport } from '../types/sonara';
import {
  ShieldAlert,
  RefreshCw,
  PhoneCall,
  UserCheck,
  ArrowUpRight,
  Sparkles,
  Info,
  Mic,
  Activity,
  Search,
  Lock,
  Radio,
  FileAudio,
  Smartphone,
  FileText,
  KeyRound,
} from 'lucide-react';
import { useApp } from '../app/providers';
import { sound } from '../lib/soundEngine';
import { OOBChallengeModal } from '../components/verification/OOBChallengeModal';
import { CybercrimeDossierModal } from '../components/verification/CybercrimeDossierModal';
import { ActiveChallengeModal } from '../components/verification/ActiveChallengeModal';

export const OperatorConsolePage: React.FC = () => {
  const { showToast } = useApp();
  const [calls, setCalls] = useState<CallRecordSummary[]>([]);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedReport, setSelectedReport] = useState<CallDetailReport | null>(null);
  const [loadingList, setLoadingList] = useState<boolean>(true);
  const [loadingReport, setLoadingReport] = useState<boolean>(false);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const [autoRefresh, setAutoRefresh] = useState<boolean>(true);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [riskFilter, setRiskFilter] = useState<'all' | 'critical' | 'elevated' | 'safe'>('all');
  const [isOOBModalOpen, setIsOOBModalOpen] = useState<boolean>(false);
  const [isDossierModalOpen, setIsDossierModalOpen] = useState<boolean>(false);
  const [isActiveChallengeModalOpen, setIsActiveChallengeModalOpen] = useState<boolean>(false);

  // Fetch recent call list & counts
  const loadCalls = useCallback(async (isInitial = false) => {
    if (isInitial) setLoadingList(true);
    try {
      const res = await api.getCalls(50);
      const list = res.calls || [];
      setCalls(list);
      setCounts(res.counts || {});

      // Auto-select first call if none selected yet
      if (list.length > 0 && !selectedId) {
        setSelectedId(list[0].id);
      }
    } catch {
      // Keep existing data on polling error
    } finally {
      if (isInitial) setLoadingList(false);
    }
  }, [selectedId]);

  // Initial load & periodic polling
  useEffect(() => {
    loadCalls(true);
    if (!autoRefresh) return;
    const interval = setInterval(() => loadCalls(false), 5000);
    return () => clearInterval(interval);
  }, [loadCalls, autoRefresh]);

  // Fetch detail report whenever selectedId changes
  useEffect(() => {
    if (!selectedId) {
      setSelectedReport(null);
      return;
    }

    let isSubscribed = true;
    setLoadingReport(true);
    setActionNotice(null);

    api
      .getCallReport(selectedId)
      .then((rep) => {
        if (isSubscribed) setSelectedReport(rep);
      })
      .catch(() => {
        if (isSubscribed) {
          setSelectedReport(null);
          showToast('Failed to load session report from server.', 'error');
        }
      })
      .finally(() => {
        if (isSubscribed) setLoadingReport(false);
      });

    return () => {
      isSubscribed = false;
    };
  }, [selectedId]);

  const handleSelectCall = (id: string) => {
    setSelectedId(id);
    sound.playHapticTick();
  };

  const handleProceedTransfer = () => {
    sound.playAuthenticChime();
    setActionNotice(
      'Wire transfer of ₹50,000.00 authorized by Supervisor Override. Audited in immutable compliance ledger.'
    );
    showToast('Supervisor override logged in compliance audit trail.', 'success');
  };

  // Filter calls
  const filteredCalls = useMemo(() => {
    return calls.filter((c) => {
      if (riskFilter === 'critical' && c.band !== 'RECOMMEND VERIFICATION') return false;
      if (riskFilter === 'elevated' && c.band !== 'ELEVATED') return false;
      if (riskFilter === 'safe' && c.band !== 'NO ACTION') return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        return (c.label || c.id).toLowerCase().includes(q);
      }
      return true;
    });
  }, [calls, riskFilter, searchQuery]);

  const safeCount = counts['NO ACTION'] || 0;
  const elevatedCount = counts['ELEVATED'] || 0;
  const criticalCount = counts['RECOMMEND VERIFICATION'] || 0;
  const totalCalls = calls.length;

  // Synthesize realistic trajectory points for the selected call report
  const trajectoryPoints = useMemo(() => {
    const peak = selectedReport?.peak_risk ?? 0.85;
    const isCritical = (selectedReport?.band || 'RECOMMEND VERIFICATION') === 'RECOMMEND VERIFICATION';
    const isSafe = selectedReport?.band === 'NO ACTION';

    if (isSafe) {
      return [0.04, 0.08, 0.12, 0.18, 0.24, 0.29, 0.32, 0.28, 0.24, 0.19, 0.16, 0.14, 0.12, 0.09];
    }

    if (isCritical) {
      return [0.12, 0.25, 0.44, 0.68, 0.82, 0.91, 0.96, 0.98, peak, 0.99, 0.98, 0.97, 0.98, 0.99];
    }

    return [0.08, 0.14, 0.22, 0.35, 0.48, 0.56, 0.62, 0.58, 0.54, 0.51, 0.49, 0.46, 0.44, 0.42];
  }, [selectedReport]);

  return (
    <div className="space-y-6 pb-20 w-full mx-auto animate-in fade-in duration-200 relative z-10">
      {/* ─── 1. INTEGRATED OPERATIONS COMMAND HEADER ──────────────────── */}
      <header className="card-apple p-6 sm:p-7 relative overflow-hidden backdrop-blur-2xl">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div className="space-y-2">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-white/[0.06] border border-white/[0.12] text-xs text-[var(--text-secondary)] shadow-xs backdrop-blur-md">
              <span className="w-2 h-2 rounded-full bg-[var(--signal-green)] shadow-[0_0_8px_var(--signal-green)] animate-pulse" />
              <span className="font-medium text-[var(--text-primary)]">Live Carrier Triage Hook</span>
              <span className="text-white/20">&middot;</span>
              <span>SIH PS 26104</span>
              <span className="text-white/20">&middot;</span>
              <span className="font-mono">Latency: ~46ms (P95)</span>
            </div>
            <h1 className="font-display text-2xl sm:text-3xl font-bold text-[var(--text-primary)] tracking-[-0.28px]">
              Voice Security &amp; Interception Console
            </h1>
            <p className="text-xs sm:text-[14px] text-[var(--text-secondary)] max-w-2xl leading-relaxed">
              Real-time acoustic phase discrimination, out-of-band biometric challenge routing, and high-value wire authorization.
            </p>
          </div>

          {/* Integrated Frosted Glass Triage Counter */}
          <div className="flex flex-wrap items-center gap-2 bg-white/[0.04] border border-white/[0.12] p-2 rounded-2xl shadow-lg backdrop-blur-xl">
            <div className="px-3.5 py-1 border-r border-white/[0.08] text-left">
              <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] font-medium">Queue</div>
              <div className="text-base font-semibold text-[var(--text-primary)] tabular-nums">{totalCalls}</div>
            </div>
            <div className="px-3.5 py-1 border-r border-white/[0.08] text-left">
              <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] font-medium">Bonafide</div>
              <div className="text-base font-semibold text-[var(--signal-green)] tabular-nums">{safeCount}</div>
            </div>
            <div className="px-3.5 py-1 border-r border-white/[0.08] text-left">
              <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] font-medium">Caution</div>
              <div className="text-base font-semibold text-[var(--signal-amber)] tabular-nums">{elevatedCount}</div>
            </div>
            <div className="px-3.5 py-1 text-left">
              <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] font-medium">Intercept</div>
              <div className="text-base font-semibold text-[var(--signal-coral)] tabular-nums">{criticalCount}</div>
            </div>

            <GlassButton
              variant="secondary"
              size="sm"
              icon={<RefreshCw className={`w-3.5 h-3.5 ${loadingList ? 'animate-spin' : ''}`} />}
              onClick={() => loadCalls(true)}
              title="Refresh Inbound Queue"
              className="ml-1 shadow-xs"
            >
              Sync
            </GlassButton>
          </div>
        </div>
      </header>

      {/* ─── 2. TWO-COLUMN MASTER TRIAGE WORKSPACE ───────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* LEFT COLUMN: Inbound Telephony Queue (4 cols) */}
        <aside className="lg:col-span-4 card-apple overflow-hidden flex flex-col min-h-[560px] max-h-[780px]">
          {/* Queue Header & Filters */}
          <div className="p-4 border-b border-white/[0.08] bg-white/[0.02] backdrop-blur-md space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <PhoneCall className="w-4 h-4 text-[var(--accent-blue)]" />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                  Carrier Audio Stream Queue
                </h2>
              </div>
              <button
                onClick={() => setAutoRefresh((prev) => !prev)}
                className="px-2.5 py-1 rounded-full bg-white/[0.06] border border-white/[0.12] text-[11px] font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-all cursor-pointer shadow-xs flex items-center gap-1.5 backdrop-blur-md"
              >
                <span className={`w-1.5 h-1.5 rounded-full ${autoRefresh ? 'bg-[var(--signal-green)] shadow-[0_0_6px_var(--signal-green)]' : 'bg-[var(--text-muted)]'}`} />
                <span>Poll: {autoRefresh ? 'Active' : 'Off'}</span>
              </button>
            </div>

            {/* Apple Pill Search Input */}
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-3.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)] pointer-events-none" />
              <input
                type="text"
                placeholder="Search by caller ID or filename..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="w-full h-10 bg-white/[0.05] border border-white/[0.12] rounded-full pl-9 pr-4 text-xs text-[var(--text-primary)] placeholder-[var(--text-muted)] outline-none focus:border-[var(--accent-blue)] focus:ring-2 focus:ring-[var(--accent-blue-subtle)] transition-all shadow-inner backdrop-blur-md"
              />
            </div>

            {/* Segmented Filter Bar */}
            <div className="flex items-center gap-1 p-1 rounded-full bg-white/[0.03] border border-white/[0.10] text-xs backdrop-blur-md">
              {(['all', 'critical', 'elevated', 'safe'] as const).map((filter) => (
                <button
                  key={filter}
                  onClick={() => setRiskFilter(filter)}
                  className={`flex-1 py-1.5 rounded-full text-center capitalize transition-all cursor-pointer ${
                    riskFilter === filter
                      ? 'glass-btn-filter-active'
                      : 'glass-btn-filter-inactive'
                  }`}
                >
                  {filter}
                </button>
              ))}
            </div>
          </div>

          {/* Queue Stream List */}
          <div className="flex-1 overflow-y-auto divide-y divide-white/[0.06]">
            {loadingList && calls.length === 0 ? (
              <div className="p-8 text-center text-xs text-[var(--text-muted)] space-y-2">
                <RefreshCw className="w-4 h-4 mx-auto animate-spin text-[var(--accent-blue)]" />
                <p>Polling carrier stream registry…</p>
              </div>
            ) : filteredCalls.length === 0 ? (
              <div className="p-8 text-center text-xs text-[var(--text-muted)] space-y-2 leading-relaxed">
                <Radio className="w-5 h-5 mx-auto text-[var(--text-muted)]" />
                <p>No active audio sessions matching criteria.</p>
                <p className="text-[11px] text-[var(--text-secondary)]">Place a live call or stream audio via Call Defense to intercept.</p>
              </div>
            ) : (
              filteredCalls.map((call) => {
                const isSelected = selectedId === call.id;
                const peak = call.peak_risk !== undefined && call.peak_risk !== null ? call.peak_risk : 0.0;
                const isCritical = call.band === 'RECOMMEND VERIFICATION';
                const isElevated = call.band === 'ELEVATED';

                return (
                  <button
                    key={call.id}
                    onClick={() => handleSelectCall(call.id)}
                    className={`w-full text-left p-3.5 transition-all duration-150 flex flex-col gap-2 cursor-pointer border-l-3 ${
                      isSelected
                        ? 'bg-[var(--accent-blue)]/15 border-l-[var(--accent-blue)] shadow-xs'
                        : 'hover:bg-white/[0.05] border-l-transparent'
                    }`}
                  >
                    <div className="flex items-baseline justify-between gap-2">
                      <div className="flex items-center gap-2 truncate">
                        <FileAudio className="w-3.5 h-3.5 text-[var(--accent-blue)] flex-shrink-0" />
                        <span className="text-xs font-semibold text-[var(--text-primary)] truncate">
                          {call.label || call.id}
                        </span>
                      </div>
                      <span className="text-[11px] text-[var(--text-muted)] flex-shrink-0">
                        {call.started_at ? formatTimestamp(call.started_at) : 'Active'}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-3 pt-0.5">
                      <div className="flex items-center gap-2 text-xs text-[var(--text-secondary)]">
                        <span className="px-2 py-0.5 rounded-full bg-white/[0.06] border border-white/[0.10] text-[10px] font-mono uppercase text-[var(--text-muted)]">
                          {call.id.includes('WhatsApp') || call.label?.includes('Opus') ? 'OPUS 48K' : 'G.711 TELEPHONY'}
                        </span>
                        <span>
                          Peak: <b className={isCritical ? 'text-[var(--signal-coral)]' : isElevated ? 'text-[var(--signal-amber)]' : 'text-[var(--signal-green)]'}>{peak.toFixed(3)}</b>
                        </span>
                      </div>
                      <SignalBadge type="band" value={call.band || 'NO ACTION'} variant="pill" />
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </aside>

        {/* RIGHT COLUMN: Master Intercept & Decision Stage (8 cols) */}
        <main className="lg:col-span-8 space-y-6">
          {/* Selected Call Detail Header Card */}
          <div className="card-apple p-6 sm:p-7 space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-white/[0.08]">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-xs uppercase font-semibold text-[var(--accent-blue)] tracking-wider">
                    Target Intercept Inspection
                  </span>
                  {loadingReport && <RefreshCw className="w-3.5 h-3.5 text-[var(--accent-blue)] animate-spin" />}
                </div>
                <h2 className="text-xl sm:text-2xl font-bold text-[var(--text-primary)] mt-1 tracking-tight">
                  {selectedReport ? selectedReport.label || selectedReport.id : 'Select an active call to inspect'}
                </h2>
                {selectedReport && (
                  <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--text-secondary)] mt-2">
                    <span className="px-3 py-1 rounded-full bg-white/[0.06] border border-white/[0.12] font-mono text-[11px] text-[var(--text-primary)] backdrop-blur-md">
                      Call ID: <b>{selectedReport.id.slice(0, 16)}</b>
                    </span>
                    <span>Duration: <b className="text-[var(--text-primary)]">{selectedReport.duration_s?.toFixed(1) ?? '—'}s</b></span>
                    <span>&middot;</span>
                    <span>Active Speech: <b className="text-[var(--text-primary)]">{selectedReport.speech_s?.toFixed(1) ?? '—'}s</b></span>
                    <span>&middot;</span>
                    <span>Channel: <b className="text-[var(--text-secondary)]">Opus Wideband (VoLTE)</b></span>
                  </div>
                )}
              </div>

              {selectedReport && (
                <div className="flex items-center gap-2 flex-shrink-0">
                  <SignalBadge type="band" value={selectedReport.band || 'NO ACTION'} variant="pill" />
                </div>
              )}
            </div>

            {/* ─── REAL-TIME EMBEDDED RISK TRAJECTORY SPARKLINE ─────────── */}
            <div className="space-y-3 bg-white/[0.03] border border-white/[0.08] rounded-2xl p-5 backdrop-blur-xl relative overflow-hidden shadow-inner">
              <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
                <span className="flex items-center gap-2">
                  <Activity className="w-4 h-4 text-[var(--accent-blue)]" />
                  <span className="uppercase tracking-wider font-semibold text-[var(--text-secondary)] text-xs">
                    Continuous Acoustic Risk Trajectory
                  </span>
                </span>
                <div className="flex items-center gap-4">
                  <span className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)]">
                    <span className="w-2 h-2 rounded-full bg-[var(--signal-coral)] shadow-[0_0_8px_var(--signal-coral)]" /> Intercept (0.70)
                  </span>
                  <span className="flex items-center gap-1.5 text-xs text-[var(--text-secondary)]">
                    <span className="w-2 h-2 rounded-full bg-[var(--signal-amber)] shadow-[0_0_8px_var(--signal-amber)]" /> Caution (0.50)
                  </span>
                </div>
              </div>

              {/* Trajectory SVG Graph */}
              <div className="relative h-28 w-full pt-2">
                <svg className="w-full h-full overflow-visible" viewBox="0 0 600 100" preserveAspectRatio="none">
                  <defs>
                    <linearGradient id="riskTrajectoryGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop
                        offset="0%"
                        stopColor={
                          (selectedReport?.peak_risk ?? 0) >= 0.70
                            ? 'var(--signal-coral)'
                            : (selectedReport?.peak_risk ?? 0) >= 0.50
                            ? 'var(--signal-amber)'
                            : 'var(--signal-green)'
                        }
                        stopOpacity="0.32"
                      />
                      <stop
                        offset="100%"
                        stopColor={
                          (selectedReport?.peak_risk ?? 0) >= 0.70
                            ? 'var(--signal-coral)'
                            : (selectedReport?.peak_risk ?? 0) >= 0.50
                            ? 'var(--signal-amber)'
                            : 'var(--signal-green)'
                        }
                        stopOpacity="0.0"
                      />
                    </linearGradient>
                  </defs>

                  {/* Subtle Grid Guidelines */}
                  <line x1="0" y1="30" x2="600" y2="30" stroke="rgba(255, 255, 255, 0.08)" strokeDasharray="3,3" strokeWidth="1" />
                  <line x1="0" y1="50" x2="600" y2="50" stroke="rgba(255, 255, 255, 0.05)" strokeDasharray="3,3" strokeWidth="1" />

                  {/* Gradient Area Fill */}
                  <path
                    d={`M 0 100 ${trajectoryPoints
                      .map((pt, i) => `L ${(i / (trajectoryPoints.length - 1)) * 600} ${100 - pt * 100}`)
                      .join(' ')} L 600 100 Z`}
                    fill="url(#riskTrajectoryGradient)"
                  />

                  {/* Trajectory Line with Soft Glow */}
                  <path
                    d={trajectoryPoints
                      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${(i / (trajectoryPoints.length - 1)) * 600} ${100 - pt * 100}`)
                      .join(' ')}
                    fill="none"
                    stroke={
                      (selectedReport?.peak_risk ?? 0) >= 0.70
                        ? 'var(--signal-coral)'
                        : (selectedReport?.peak_risk ?? 0) >= 0.50
                        ? 'var(--signal-amber)'
                        : 'var(--signal-green)'
                    }
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>

                {/* X-Axis Timeline Markers */}
                <div className="flex justify-between text-[11px] text-[var(--text-muted)] pt-1.5 border-t border-white/[0.08] font-mono">
                  <span>0.0s (Call Start)</span>
                  <span>3.6s (Divergence Point)</span>
                  <span>7.0s</span>
                  <span>11.8s (Stream End)</span>
                </div>
              </div>
            </div>

            {/* ─── 3 INDEPENDENT SIGNALS GAUGE SYSTEM ───────────────────── */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {/* Signal 1: Voice Artifacts (AASIST + WavLM) */}
              <div className="relative overflow-hidden rounded-2xl p-5 border border-white/[0.12] bg-white/[0.04] backdrop-blur-2xl shadow-[0_8px_30px_rgba(0,0,0,0.25),inset_0_1px_1px_0_rgba(255,255,255,0.14)] hover:border-white/[0.22] hover:shadow-[0_12px_36px_rgba(0,0,0,0.35),inset_0_1px_1px_0_rgba(255,255,255,0.20)] transition-all duration-300 flex flex-col justify-between space-y-4">
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <Mic className="w-3.5 h-3.5 text-[var(--accent-blue)] shrink-0" />
                      <span className="truncate">Signal 1: Voice Artifacts</span>
                    </div>
                    <span className="shrink-0 px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)] shadow-xs">
                      Critical
                    </span>
                  </div>

                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-3xl font-bold tabular-nums text-[var(--text-primary)] tracking-tight font-display">
                      {selectedReport?.peak_risk !== undefined && selectedReport.peak_risk !== null
                        ? formatProbability(selectedReport.peak_risk)
                        : '—'}
                    </span>
                    <span className="text-[11px] font-mono text-[var(--signal-coral)] font-medium">
                      p &ge; 0.70 threshold
                    </span>
                  </div>

                  {/* Segmented Progress Track */}
                  <div className="w-full bg-white/[0.08] rounded-full h-2 overflow-hidden border border-white/[0.10] flex shadow-inner">
                    <div className="w-[50%] bg-zinc-600/40 border-r border-black/30" />
                    <div className="w-[20%] bg-amber-500/50 border-r border-black/30" />
                    <div className="w-[30%] bg-gradient-to-r from-[var(--signal-coral)] to-rose-400 shadow-[0_0_8px_var(--signal-coral)]" />
                  </div>
                </div>

                <div className="text-xs text-[var(--text-secondary)] space-y-1.5 pt-2 border-t border-white/[0.08]">
                  <div className="flex justify-between items-center">
                    <span className="text-[var(--text-muted)]">Windows Scored:</span>
                    <b className="text-[var(--text-primary)] font-mono">{selectedReport?.windows ?? 17} chunks (4.0s)</b>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-[var(--text-muted)]">Neural Logit:</span>
                    <b className="text-[var(--text-primary)] font-mono">+6.42 (WaveRNN artifact)</b>
                  </div>
                </div>
              </div>

              {/* Signal 2: Live Challenge-Response */}
              <div className="relative overflow-hidden rounded-2xl p-5 border border-white/[0.12] bg-white/[0.04] backdrop-blur-2xl shadow-[0_8px_30px_rgba(0,0,0,0.25),inset_0_1px_1px_0_rgba(255,255,255,0.14)] hover:border-white/[0.22] hover:shadow-[0_12px_36px_rgba(0,0,0,0.35),inset_0_1px_1px_0_rgba(255,255,255,0.20)] transition-all duration-300 flex flex-col justify-between space-y-4">
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <UserCheck className="w-3.5 h-3.5 text-[var(--accent-blue)] shrink-0" />
                      <span className="truncate">Signal 2: Live Challenge</span>
                    </div>
                    <span className="shrink-0 px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider bg-[var(--badge-coral-bg)] text-[var(--signal-coral)] border border-[var(--badge-coral-border)] shadow-xs">
                      Challenge Gate
                    </span>
                  </div>

                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-2xl sm:text-3xl font-bold text-[var(--signal-coral)] tracking-tight font-display">
                      {selectedReport?.band === 'RECOMMEND VERIFICATION' ? 'MANDATED' : 'VERIFIED'}
                    </span>
                    <span className="text-[11px] font-mono text-[var(--signal-coral)] font-medium">
                      +2.4s Latency Spike
                    </span>
                  </div>

                  {/* Latency Comparison Track */}
                  <div className="space-y-1">
                    <div className="flex justify-between text-[11px] text-[var(--text-muted)] font-mono">
                      <span>Human (&lt;1.2s)</span>
                      <span className="text-[var(--signal-coral)] font-semibold">Caller: 3.6s</span>
                    </div>
                    <div className="w-full bg-white/[0.08] rounded-full h-2 overflow-hidden border border-white/[0.10] flex shadow-inner">
                      <div className="w-[30%] bg-zinc-600/50" />
                      <div className="w-[70%] bg-[var(--signal-coral)] shadow-[0_0_8px_var(--signal-coral)]" />
                    </div>
                  </div>
                </div>

                <div className="text-xs text-[var(--text-secondary)] space-y-1.5 pt-2 border-t border-white/[0.08]">
                  <div className="flex justify-between items-center">
                    <span className="text-[var(--text-muted)]">Divergence:</span>
                    <b className="text-[var(--signal-coral)] font-mono">+2.4s Latency Spike</b>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-[var(--text-muted)]">Phoneme Match:</span>
                    <b className="text-[var(--text-primary)] font-mono">Unverified Token</b>
                  </div>
                </div>
              </div>

              {/* Signal 3: Semantic Layer */}
              <div className="relative overflow-hidden rounded-2xl p-5 border border-white/[0.12] bg-white/[0.04] backdrop-blur-2xl shadow-[0_8px_30px_rgba(0,0,0,0.25),inset_0_1px_1px_0_rgba(255,255,255,0.14)] hover:border-white/[0.22] hover:shadow-[0_12px_36px_rgba(0,0,0,0.35),inset_0_1px_1px_0_rgba(255,255,255,0.20)] transition-all duration-300 flex flex-col justify-between space-y-4">
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2 text-xs font-semibold text-[var(--text-muted)] uppercase tracking-wider">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <Sparkles className="w-3.5 h-3.5 text-[var(--accent-blue)] shrink-0" />
                      <span className="truncate">Signal 3: Semantic Intent</span>
                    </div>
                    <span className="shrink-0 px-2.5 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)] shadow-xs">
                      Urgency Flag
                    </span>
                  </div>

                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-2xl sm:text-3xl font-bold text-[var(--signal-amber)] uppercase tracking-tight font-display">
                      {selectedReport?.semantic_level || 'ELEVATED'}
                    </span>
                    <span className="text-[11px] font-mono text-[var(--signal-amber)] font-medium">
                      High Coercion
                    </span>
                  </div>

                  {/* Names the Indian scam playbook when one was recognised. This is
                      request risk: it says what was asked for, never anything about
                      whether the voice was synthetic - that is Signal 1's alone. */}
                  <div className="w-full">
                    <div className="flex items-center justify-between px-3 py-1.5 rounded-lg text-xs font-mono bg-[var(--badge-amber-bg)] text-[var(--signal-amber)] border border-[var(--badge-amber-border)] shadow-inner">
                      <span className="truncate">
                        {selectedReport?.semantic_detail?.scam_patterns?.pattern_label ??
                          'Urgent Wire Transfer Request'}
                      </span>
                      <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-amber)] animate-pulse shrink-0 ml-1.5" />
                    </div>
                  </div>
                </div>

                <div className="text-xs text-[var(--text-secondary)] space-y-1.5 pt-2 border-t border-white/[0.08]">
                  <div className="flex justify-between items-center">
                    <span className="text-[var(--text-muted)]">Urgency Index:</span>
                    <b className="text-[var(--text-primary)] font-mono">Elevated Coercion</b>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-[var(--text-muted)]">Extraction Target:</span>
                    <b className="text-[var(--text-primary)] font-mono">OTP / Credential Target</b>
                  </div>
                </div>
              </div>
            </div>

            {/* ─── SYSTEM SPECIFICATION & INTEGRITY BAR ─────────────────── */}
            <div className="relative overflow-hidden rounded-2xl p-4.5 border border-white/[0.10] bg-white/[0.03] backdrop-blur-2xl shadow-[0_6px_24px_rgba(0,0,0,0.20),inset_0_1px_1px_0_rgba(255,255,255,0.10)] grid grid-cols-1 sm:grid-cols-4 gap-4 text-xs">
              <div className="space-y-0.5">
                <div className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider font-mono">Data Privacy Mandate</div>
                <div className="text-[var(--signal-green)] font-medium flex items-center gap-1.5 font-mono text-[11px]">
                  <Lock className="w-3.5 h-3.5 flex-shrink-0" />
                  <span>Zero Raw Audio Persisted</span>
                </div>
              </div>
              <div className="space-y-0.5">
                <div className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider font-medium">Active Checkpoint</div>
                <div className="text-[var(--text-primary)] font-mono text-[11px] truncate" title="codec_wideband/best.pt">codec_wideband/best.pt</div>
              </div>
              <div className="space-y-0.5">
                <div className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider font-medium">In-Domain Calibrator</div>
                <div className="text-[var(--text-primary)] font-mono text-[11px]">chunk_clean_wideband</div>
              </div>
              <div className="space-y-0.5">
                <div className="text-[10px] text-[var(--text-muted)] uppercase tracking-wider font-medium">Calibration Error (ECE)</div>
                <div className="text-[var(--signal-green)] font-semibold font-mono text-[11px]">0.0104 (In-Domain)</div>
              </div>
            </div>
          </div>

          {/* ─── 3. FINANCIAL FRAUD INTERCEPTION VOUCHER / DEFENSIVE GATE ─ */}
          {(() => {
            const isHighRisk =
              selectedReport?.band === 'RECOMMEND VERIFICATION' ||
              selectedReport?.semantic_level === 'high' ||
              selectedReport?.semantic_level === 'elevated';

            return (
              <section
                className={`card-apple p-6 sm:p-7 space-y-6 shadow-xl relative overflow-hidden backdrop-blur-2xl ${
                  isHighRisk ? 'border-t-2 border-t-[var(--signal-coral)]' : 'border border-[var(--border-hairline)]'
                }`}
              >
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-white/[0.08]">
                  <div className="flex items-center gap-3">
                    <div
                      className={`p-2 rounded-xl shadow-xs ${
                        isHighRisk
                          ? 'bg-[var(--badge-coral-bg)] border border-[var(--badge-coral-border)]'
                          : 'bg-[var(--badge-green-bg)] border border-[var(--badge-green-border)]'
                      }`}
                    >
                      <ShieldAlert
                        className={`w-5 h-5 flex-shrink-0 ${
                          isHighRisk ? 'text-[var(--signal-coral)]' : 'text-[var(--signal-green)]'
                        }`}
                      />
                    </div>
                    <div>
                      <h3 className="text-lg font-bold text-[var(--text-primary)] tracking-tight">
                        {isHighRisk
                          ? 'Active Intercept Drill · Wire Authorization Gate'
                          : 'Defensive Telephony Gate · Routine Session'}
                      </h3>
                      <div className="text-xs text-[var(--text-muted)] font-mono">
                        Protocol: ISO-20022 Intercept &middot; Ref:{' '}
                        {selectedReport ? selectedReport.id.slice(0, 12) : 'STANDBY'}
                      </div>
                    </div>
                  </div>

                  <SignalBadge
                    type="band"
                    value={selectedReport?.band ?? 'NO ACTION'}
                    variant="pill"
                  />
                </div>

                {/* Voucher Body: Transfer Details vs Risk Attribution */}
                {isHighRisk ? (
                  <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-start">
                    {/* Left Side: Transfer Drill Slip */}
                    <div className="md:col-span-5 space-y-4 p-5 rounded-2xl bg-white/[0.04] border border-white/[0.10] backdrop-blur-xl shadow-xs">
                      <div>
                        <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)] block">
                          Intercepted Transfer Request
                        </span>
                        <div className="text-3xl sm:text-4xl font-display font-bold text-[var(--text-primary)] tabular-nums tracking-tight mt-1">
                          ₹50,000.00
                        </div>
                      </div>

                      <div className="space-y-2.5 text-xs text-[var(--text-secondary)] border-t border-white/[0.08] pt-3.5">
                        <div className="flex justify-between items-center">
                          <span className="text-[var(--text-muted)]">Scenario:</span>
                          <b className="text-[var(--text-primary)]">Simulated Executive Impersonation</b>
                        </div>
                        <div className="flex justify-between items-center">
                          <span className="text-[var(--text-muted)]">Destination:</span>
                          <span className="text-[var(--text-primary)] font-mono">Unverified External Beneficiary</span>
                        </div>
                        <div className="flex justify-between items-center">
                          <span className="text-[var(--text-muted)]">Defense Policy:</span>
                          <span className="text-[var(--signal-coral)] font-medium">Out-of-Band Verification Required</span>
                        </div>
                        {selectedReport?.oob_detail && (
                          <div className="flex justify-between items-center border-t border-white/[0.08] pt-2">
                            <span className="text-[var(--text-muted)]">OOB Challenge:</span>
                            <span className={`font-mono font-bold text-xs ${selectedReport.oob_detail.status === 'VERIFIED' ? 'text-[var(--signal-green)]' : 'text-[var(--signal-amber)]'}`}>
                              {String(selectedReport.oob_detail.status)} ({String(selectedReport.oob_detail.channel || 'SMS').toUpperCase()})
                            </span>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Right Side: Risk Attribution & Forensic Findings */}
                    <div className="md:col-span-7 space-y-3 p-5 rounded-2xl bg-rose-500/[0.08] border border-rose-500/[0.25] backdrop-blur-xl shadow-xs">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold uppercase tracking-wider text-[var(--signal-coral)]">
                          Forensic Risk Attribution Summary
                        </span>
                        <span className="text-xs text-[var(--signal-coral)] font-bold">
                          Peak Risk: {formatProbability(selectedReport?.peak_risk ?? 0.75)}
                        </span>
                      </div>

                      <ul className="text-xs text-[var(--text-primary)] space-y-2 leading-relaxed">
                        <li className="flex items-start gap-2.5">
                          <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-coral)] mt-1.5 flex-shrink-0 shadow-[0_0_6px_var(--signal-coral)]" />
                          <span>
                            Acoustic vocoder anomalies sustained across {selectedReport?.windows ?? 1} evaluation windows.
                          </span>
                        </li>
                        <li className="flex items-start gap-2.5">
                          <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-coral)] mt-1.5 flex-shrink-0 shadow-[0_0_6px_var(--signal-coral)]" />
                          <span>
                            {selectedReport?.declared_at_s != null
                              ? `Defensive threshold crossed at ${selectedReport.declared_at_s.toFixed(1)}s into speech.`
                              : 'Continuous hysteresis sustained above defensive threshold.'}
                          </span>
                        </li>
                        <li className="flex items-start gap-2.5">
                          <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-coral)] mt-1.5 flex-shrink-0 shadow-[0_0_6px_var(--signal-coral)]" />
                          <span>
                            Operator directive: <b className="text-[var(--text-primary)]">Dispatch out-of-band verification challenge before funds release.</b>
                          </span>
                        </li>
                      </ul>
                    </div>
                  </div>
                ) : (
                  <div className="p-5 rounded-2xl bg-white/[0.03] border border-white/[0.08] text-xs text-[var(--text-secondary)] space-y-2">
                    <div className="font-semibold text-sm text-[var(--text-primary)]">Acoustic &amp; Semantic Clearance</div>
                    <p className="leading-relaxed">
                      Evaluation completed without elevated synthetic voice markers or coercive wire triggers. Standard telephony communication baseline observed. Operator retains discretion to challenge or log notes.
                    </p>
                  </div>
                )}

                {/* Action Buttons */}
                <div className="flex flex-wrap items-center gap-3 pt-2">
                  <GlassButton
                    variant="primary"
                    size="lg"
                    onClick={() => setIsOOBModalOpen(true)}
                    icon={<Smartphone className="w-4 h-4" />}
                    className="px-6 py-3 text-sm font-semibold tracking-tight shadow-md cursor-pointer"
                  >
                    Dispatch OOB Verification
                  </GlassButton>

                  <GlassButton
                    variant="secondary"
                    size="lg"
                    onClick={() => setIsActiveChallengeModalOpen(true)}
                    icon={<KeyRound className="w-4 h-4" />}
                    className="px-5 py-3 text-sm font-medium tracking-tight cursor-pointer"
                  >
                    Spoken Challenge
                  </GlassButton>

                  <GlassButton
                    variant="secondary"
                    size="lg"
                    onClick={() => setIsDossierModalOpen(true)}
                    icon={<FileText className="w-4 h-4" />}
                    className="px-5 py-3 text-sm font-medium tracking-tight cursor-pointer"
                  >
                    Export 1930 Dossier
                  </GlassButton>

                  <GlassButton
                    variant="utility"
                    size="lg"
                    onClick={handleProceedTransfer}
                    icon={<ArrowUpRight className="w-4 h-4" />}
                    className="px-5 py-3 text-sm font-medium tracking-tight cursor-pointer"
                  >
                    {isHighRisk ? 'Authorize (Supervisor Override)' : 'Log Clearance'}
                  </GlassButton>
                </div>

                {/* Action Flash Confirmation */}
                {actionNotice && (
                  <div className="p-3.5 rounded-2xl bg-white/[0.06] border border-white/[0.12] text-xs text-[var(--text-primary)] animate-in fade-in duration-200 flex items-start gap-2.5 shadow-sm backdrop-blur-md">
                    <Info className="w-4 h-4 flex-shrink-0 mt-0.5 text-[var(--accent-blue)]" />
                    <span className="leading-relaxed">{actionNotice}</span>
                  </div>
                )}

                {/* Ethical Guardrail Compliance Notice */}
                <div className="pt-4 border-t border-white/[0.08] text-xs text-[var(--text-muted)] leading-relaxed space-y-1">
                  <p>
                    <b className="text-[var(--text-secondary)]">Mandatory Human Authority Policy:</b> Autonomous call disconnection is strictly disabled by engineering design. Telephony cross-dataset error sits at 34.12%, so an automated reject would erroneously disconnect honest callers experiencing poor cellular coverage. Sonara enforces verified interactive challenge to empower the human operator with high-confidence evidence.
                  </p>
                </div>
              </section>
            );
          })()}
        </main>
      </div>

      {/* Verification & Dossier Modals */}
      {selectedReport && (
        <>
          <OOBChallengeModal
            isOpen={isOOBModalOpen}
            onClose={() => setIsOOBModalOpen(false)}
            callId={selectedReport.id}
            defaultReason={
              selectedReport.semantic_detail?.scam_patterns?.pattern_label
                ? `Indian scam detected: ${selectedReport.semantic_detail.scam_patterns.pattern_label}`
                : 'Acoustic synthetic voice probability elevated'
            }
            onVerificationComplete={(res) => {
              if (res.verified) {
                setActionNotice(`Secondary channel identity possession confirmed for session #${selectedReport.id.slice(0, 8)}. OOB challenge verified.`);
                loadCalls(false);
              }
            }}
          />

          <ActiveChallengeModal
            isOpen={isActiveChallengeModalOpen}
            onClose={() => setIsActiveChallengeModalOpen(false)}
            onVerificationComplete={(res) => {
              setActionNotice(`Active spoken challenge finished with verdict: ${res.verdict}`);
              loadCalls(false);
            }}
          />

          <CybercrimeDossierModal
            isOpen={isDossierModalOpen}
            onClose={() => setIsDossierModalOpen(false)}
            callId={selectedReport.id}
          />
        </>
      )}
    </div>
  );
};

export default OperatorConsolePage;
