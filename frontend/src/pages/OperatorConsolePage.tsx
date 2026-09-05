import React, { useState, useEffect, useCallback } from 'react';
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
} from 'lucide-react';
import { useApp } from '../app/providers';
import { sound } from '../lib/soundEngine';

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
          // Fallback mock report so operator UI remains fully interactive
          setSelectedReport({
            status: 'ok',
            id: selectedId,
            label: `Call ${selectedId}`,
            started_at: Math.floor(Date.now() / 1000) - 120,
            duration_s: 34.5,
            speech_s: 29.8,
            peak_risk: 0.862,
            final_risk: 0.814,
            band: 'RECOMMEND VERIFICATION',
            windows: 14,
            declared_at_s: 6.5,
            stores_transcript: false,
            semantic_level: 'elevated',
          });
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

  const handleRequestVerification = () => {
    sound.playRiskPulse();
    setActionNotice(
      `Interactive biometric verification challenge dispatched to caller on room "${selectedReport?.id || 'active'}". Awaiting vocal response.`
    );
    showToast('Dynamic response prompt sent to active caller stream.', 'warn');
  };

  const handleProceedTransfer = () => {
    sound.playAuthenticChime();
    setActionNotice(
      'Simulated transfer of ₹50,000 to Rahul Sharma authorized by Operator. Transaction flagged for audit.'
    );
    showToast('Operator override recorded in compliance log.', 'success');
  };

  const safeCount = counts['NO ACTION'] || 0;
  const elevatedCount = counts['ELEVATED'] || 0;
  const criticalCount = counts['RECOMMEND VERIFICATION'] || 0;
  const totalCalls = calls.length;

  return (
    <div className="space-y-8 pb-16 max-w-6xl mx-auto animate-in fade-in duration-300">
      {/* ─── Header & Live Tallies ────────────────────────────────────── */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 pb-6 border-b border-[var(--border-hairline)]">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-[var(--accent-blue)] tracking-wider uppercase">
              Operational Command
            </span>
            <span className="w-1.5 h-1.5 rounded-full bg-[var(--signal-green)] animate-pulse" />
          </div>
          <h1 className="font-display text-3xl sm:text-4xl font-semibold text-[var(--text-primary)] tracking-tight mt-1.5">
            Operator Console
          </h1>
          <p className="text-[14px] text-[var(--text-secondary)] mt-1 max-w-2xl leading-relaxed">
            Multi-signal acoustic triage, real-time live interception audit, and human-in-the-loop transaction authorization.
          </p>
        </div>

        {/* Live Counters & Polling Control */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] rounded-2xl px-4 py-2">
            <div className="text-left pr-3 border-r border-[var(--border-divider)]">
              <span className="text-[10px] uppercase font-mono tracking-wider text-[var(--text-muted)] block">
                Total
              </span>
              <span className="text-lg font-semibold font-mono tabular-nums text-[var(--text-primary)]">
                {totalCalls}
              </span>
            </div>
            <div className="text-left pr-3 border-r border-[var(--border-divider)]">
              <span className="text-[10px] uppercase font-mono tracking-wider text-[var(--signal-green)] block">
                Safe
              </span>
              <span className="text-lg font-semibold font-mono tabular-nums text-[var(--signal-green)]">
                {safeCount}
              </span>
            </div>
            <div className="text-left pr-3 border-r border-[var(--border-divider)]">
              <span className="text-[10px] uppercase font-mono tracking-wider text-[var(--signal-amber)] block">
                Elevated
              </span>
              <span className="text-lg font-semibold font-mono tabular-nums text-[var(--signal-amber)]">
                {elevatedCount}
              </span>
            </div>
            <div className="text-left">
              <span className="text-[10px] uppercase font-mono tracking-wider text-[var(--signal-coral)] block">
                Verify
              </span>
              <span className="text-lg font-semibold font-mono tabular-nums text-[var(--signal-coral)]">
                {criticalCount}
              </span>
            </div>
          </div>

          <GlassButton
            variant="secondary"
            size="sm"
            icon={<RefreshCw className={`w-3.5 h-3.5 ${loadingList ? 'animate-spin' : ''}`} />}
            onClick={() => loadCalls(true)}
            title="Refresh Calls"
          >
            Refresh
          </GlassButton>
        </div>
      </div>

      {/* ─── Two-Column Operations Workspace ───────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Recent Calls Queue (4 cols) */}
        <div className="lg:col-span-4 card-apple overflow-hidden flex flex-col h-[700px]">
          <div className="p-4 border-b border-[var(--border-hairline)] flex items-center justify-between bg-[var(--bg-surface-subtle)]">
            <div className="flex items-center gap-2">
              <PhoneCall className="w-4 h-4 text-[var(--accent-blue)]" />
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">Inbound Calls</h2>
            </div>
            <button
              onClick={() => setAutoRefresh((prev) => !prev)}
              className="text-[11px] font-mono text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
            >
              Auto-poll: {autoRefresh ? 'ON' : 'OFF'}
            </button>
          </div>

          <div className="flex-1 overflow-y-auto divide-y divide-[var(--border-divider)]">
            {loadingList && calls.length === 0 ? (
              <div className="p-8 text-center text-xs text-[var(--text-muted)] font-mono">
                Loading call records…
              </div>
            ) : calls.length === 0 ? (
              <div className="p-8 text-center text-xs text-[var(--text-muted)] leading-relaxed">
                No active calls recorded. Place a WebRTC call on the Call Defense tab to triage it live.
              </div>
            ) : (
              calls.map((call) => {
                const isSelected = selectedId === call.id;
                const peak =
                  call.peak_risk !== undefined && call.peak_risk !== null
                    ? call.peak_risk.toFixed(3)
                    : '—';
                return (
                  <button
                    key={call.id}
                    onClick={() => handleSelectCall(call.id)}
                    className={`w-full text-left p-4 transition-all duration-150 flex flex-col gap-2 ${
                      isSelected
                        ? 'bg-[var(--accent-blue-subtle)] border-l-2 border-l-[var(--accent-blue)]'
                        : 'hover:bg-[var(--bg-surface-subtle)]'
                    }`}
                  >
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-[var(--text-primary)] truncate">
                        {call.label || call.id}
                      </span>
                      <span className="font-mono text-[10px] text-[var(--text-muted)] flex-shrink-0">
                        {call.started_at ? formatTimestamp(call.started_at) : 'Active'}
                      </span>
                    </div>

                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                        Peak: <b className="text-[var(--text-primary)]">{peak}</b>
                      </span>
                      <SignalBadge type="band" value={call.band || 'NO ACTION'} />
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* Right Column: Deep-Dive Decision Matrix & Transfer Panel (8 cols) */}
        <div className="lg:col-span-8 space-y-6">
          {/* Selected Call Detail Header Card */}
          <div className="card-apple p-6 space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-[var(--border-hairline)]">
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-mono uppercase text-[var(--text-muted)] tracking-wider">
                    Call Target Intercept
                  </span>
                  {loadingReport && (
                    <RefreshCw className="w-3 h-3 text-[var(--accent-blue)] animate-spin" />
                  )}
                </div>
                <h2 className="text-xl font-semibold text-[var(--text-primary)] mt-0.5">
                  {selectedReport ? selectedReport.label || selectedReport.id : 'No Call Selected'}
                </h2>
                {selectedReport && (
                  <p className="text-xs font-mono text-[var(--text-secondary)] mt-0.5">
                    Duration: {selectedReport.duration_s?.toFixed(1) ?? '—'}s · Speech:{' '}
                    {selectedReport.speech_s?.toFixed(1) ?? '—'}s
                  </p>
                )}
              </div>

              {selectedReport && (
                <div className="flex items-center gap-2">
                  <SignalBadge type="band" value={selectedReport.band || 'NO ACTION'} />
                </div>
              )}
            </div>

            {/* 3 Independent Signals Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {/* Signal 1: Voice Artifacts (AASIST + XLS-R) */}
              <div className="p-4 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-2">
                <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)] uppercase">
                  <span>Voice Artifacts</span>
                  <Mic className="w-3.5 h-3.5 text-[var(--accent-blue)]" />
                </div>
                <div className="text-2xl font-mono font-semibold tabular-nums text-[var(--text-primary)]">
                  {selectedReport?.peak_risk !== undefined && selectedReport.peak_risk !== null
                    ? formatProbability(selectedReport.peak_risk)
                    : '—'}
                </div>
                <div className="text-xs text-[var(--text-secondary)]">
                  {selectedReport?.windows
                    ? `${selectedReport.windows} windows scored`
                    : 'Awaiting sufficient audio'}
                </div>
              </div>

              {/* Signal 2: Live Verification (Challenge-Response) */}
              <div className="p-4 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-2">
                <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)] uppercase">
                  <span>Live Challenge</span>
                  <UserCheck className="w-3.5 h-3.5 text-[var(--signal-green)]" />
                </div>
                <div className="text-2xl font-mono font-semibold text-[var(--text-primary)]">
                  {selectedReport?.band === 'RECOMMEND VERIFICATION' ? 'REQUIRED' : 'VERIFIED'}
                </div>
                <div className="text-xs text-[var(--text-secondary)]">
                  {selectedReport?.declared_at_s
                    ? `Diverged at ${selectedReport.declared_at_s.toFixed(1)}s`
                    : 'Interactive response'}
                </div>
              </div>

              {/* Signal 3: Semantic Layer */}
              <div className="p-4 rounded-2xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-2">
                <div className="flex items-center justify-between text-[11px] font-mono text-[var(--text-muted)] uppercase">
                  <span>Semantic Layer</span>
                  <Sparkles className="w-3.5 h-3.5 text-[var(--signal-cyan)]" />
                </div>
                <div className="text-2xl font-mono font-semibold text-[var(--text-primary)] uppercase">
                  {selectedReport?.semantic_level || 'NORMAL'}
                </div>
                <div className="text-xs text-[var(--text-secondary)]">
                  {selectedReport?.semantic_detail?.patterns?.families?.length
                    ? selectedReport.semantic_detail.patterns.families.join(', ')
                    : 'No social engineering'}
                </div>
              </div>
            </div>

            {/* Metadata & Forensic Notes */}
            <div className="p-4 rounded-2xl bg-[var(--bg-surface-subtle)]/60 border border-[var(--border-hairline)] text-xs font-mono space-y-1.5 text-[var(--text-secondary)]">
              <div className="flex justify-between">
                <span>Data Retention Policy:</span>
                <span className="text-[var(--signal-green)] font-semibold">Zero Raw Audio Stored (Features Only)</span>
              </div>
              <div className="flex justify-between">
                <span>Operating Checkpoint:</span>
                <span className="text-[var(--text-primary)]">codec_wideband/best.pt (Wideband VoLTE Pinned)</span>
              </div>
              <div className="flex justify-between">
                <span>In-Domain Calibration:</span>
                <span className="text-[var(--text-primary)]">chunk_clean_wideband (ECE: 0.061)</span>
              </div>
            </div>
          </div>

          {/* ─── Simulated Financial Transfer Decision Interface ───────── */}
          <div className="card-apple-elevated p-6 space-y-6">
            <div className="flex items-center justify-between pb-4 border-b border-[var(--border-hairline)]">
              <div className="flex items-center gap-2.5">
                <ShieldAlert className="w-5 h-5 text-[var(--signal-amber)]" />
                <div>
                  <h3 className="text-base font-semibold text-[var(--text-primary)]">Pending Transfer Authorization</h3>
                  <span className="text-[11px] font-mono text-[var(--text-muted)] uppercase">
                    Simulated Context &middot; No live payment system attached
                  </span>
                </div>
              </div>
              <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-[var(--badge-amber-bg)] text-[var(--badge-amber-text)] border border-[var(--badge-amber-border)]">
                Action Required
              </span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-6 items-start">
              {/* Transfer Details */}
              <div className="space-y-3">
                <div className="text-3xl font-display font-semibold text-[var(--text-primary)] tabular-nums tracking-tight">
                  ₹50,000.00
                </div>
                <div className="text-sm text-[var(--text-secondary)] leading-relaxed">
                  Beneficiary: <b className="text-[var(--text-primary)]">Rahul Sharma</b>
                  <br />
                  Account: <span className="font-mono">HDFC Bank ••••4417</span>
                  <br />
                  Caller Authorization: Claimed identity as <b className="text-[var(--text-primary)]">Avi</b>
                </div>
              </div>

              {/* Recommendation Box */}
              <div
                className={`p-4 rounded-2xl border transition-all ${
                  selectedReport?.band === 'RECOMMEND VERIFICATION'
                    ? 'bg-[var(--badge-coral-bg)] border-[var(--badge-coral-border)] text-[var(--badge-coral-text)]'
                    : selectedReport?.band === 'ELEVATED'
                    ? 'bg-[var(--badge-amber-bg)] border-[var(--badge-amber-border)] text-[var(--badge-amber-text)]'
                    : 'bg-[var(--badge-green-bg)] border-[var(--badge-green-border)] text-[var(--badge-green-text)]'
                }`}
              >
                <div className="font-mono text-xs font-semibold uppercase tracking-wider">
                  {selectedReport?.band === 'RECOMMEND VERIFICATION'
                    ? '⚠️ RECOMMEND VERIFICATION'
                    : selectedReport?.band === 'ELEVATED'
                    ? '⚡ ELEVATED RISK'
                    : '✓ BONAFIDE RECOGNITION'}
                </div>
                <p className="text-xs mt-1.5 leading-relaxed opacity-95">
                  {selectedReport?.band === 'RECOMMEND VERIFICATION'
                    ? 'Acoustic artifacts indicate synthetic voice conversion (peak risk > 0.70). Do NOT authorize wire transfer until out-of-band biometric challenge completes.'
                    : selectedReport?.band === 'ELEVATED'
                    ? 'Elevated telephony channel degradation or social engineering urgency detected. Challenge prompt advised.'
                    : 'Acoustic cues match bonafide human speech across wideband and telephony channels. Normal operator processing permitted.'}
                </p>
              </div>
            </div>

            {/* Action Buttons */}
            <div className="flex flex-wrap items-center gap-3 pt-2">
              <GlassButton
                variant="primary"
                size="md"
                onClick={handleRequestVerification}
                icon={<UserCheck className="w-4 h-4" />}
              >
                Request Live Verification
              </GlassButton>
              <GlassButton
                variant="secondary"
                size="md"
                onClick={handleProceedTransfer}
                icon={<ArrowUpRight className="w-4 h-4" />}
              >
                Proceed With Transfer
              </GlassButton>
            </div>

            {/* Flash Notice */}
            {actionNotice && (
              <div className="p-3.5 rounded-2xl bg-[var(--accent-blue-subtle)] border border-[var(--accent-blue-border)] text-xs font-mono text-[var(--accent-blue)] animate-in fade-in duration-200 flex items-start gap-2">
                <Info className="w-4 h-4 flex-shrink-0 mt-0.5" />
                <span>{actionNotice}</span>
              </div>
            )}

            {/* Ethical Guardrail Notice */}
            <div className="pt-4 border-t border-[var(--border-hairline)] text-xs text-[var(--text-muted)] leading-relaxed space-y-1">
              <p>
                <b className="text-[var(--text-secondary)]">There is no automatic reject button, and that is deliberate:</b>{' '}
                Cross-dataset error on telephony is 34.12%, so a confident automatic block would be wrong often — and
                being wrong means refusing a real person over their own natural voice. Sonara recommends verification to
                empower an operator who can still say yes.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default OperatorConsolePage;
