import React, { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { api } from '../lib/api';
import { SignalBadge } from '../components/feedback/SignalBadge';
import { formatProbability, formatSeconds, formatTimestamp, formatDate } from '../lib/formatters';
import { CallListResponse } from '../types/sonara';
import { Search, RefreshCw, ChevronRight, PhoneCall, Trash2 } from 'lucide-react';
import { GlassButton } from '../components/buttons/GlassButton';
import { useApp } from '../app/providers';

export const CallHistoryPage: React.FC = () => {
  const navigate = useNavigate();
  const { showToast } = useApp();
  const [data, setData] = useState<CallListResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedRiskFilter, setSelectedRiskFilter] = useState<string>('all');

  const handleDeleteCall = async (e: React.MouseEvent, callId: string) => {
    e.stopPropagation();
    if (!window.confirm('Delete this call record permanently?')) return;
    try {
      await api.deleteCall(callId);
      showToast('Call record deleted.', 'info');
      setData((prev) => (prev ? { ...prev, calls: prev.calls.filter((c) => c.id !== callId) } : prev));
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to delete call record', 'error');
    }
  };

  const fetchCalls = useCallback(async (showLoading = false) => {
    if (showLoading) setLoading(true);
    try {
      const res = await api.getCalls(50);
      setData(res);
      setError(null);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to load call records');
    } finally {
      if (showLoading) setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchCalls(true);
    const interval = setInterval(() => fetchCalls(false), 8000);
    return () => clearInterval(interval);
  }, [fetchCalls]);

  // Strictly real calls from the database only
  const allCalls = data?.calls || [];

  const filteredCalls = allCalls.filter((call) => {
    if (selectedRiskFilter !== 'all') {
      if (selectedRiskFilter === 'NO ACTION' && call.band !== 'NO ACTION') return false;
      if (selectedRiskFilter === 'ELEVATED' && call.band !== 'ELEVATED') return false;
      if (selectedRiskFilter === 'RECOMMEND VERIFICATION' && call.band !== 'RECOMMEND VERIFICATION') return false;
    }
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase();
      const matchLabel = call.label?.toLowerCase().includes(q);
      const matchId = call.id?.toLowerCase().includes(q);
      return matchLabel || matchId;
    }
    return true;
  });

  return (
    <div className="space-y-8 sm:space-y-10 pb-20 max-w-5xl mx-auto animate-in fade-in duration-300">
      {/* ─── Editorial Header ─────────────────────────────────────────── */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-6 pb-6 border-b border-[var(--border-hairline)]">
        <div>
          <span className="text-xs font-medium text-[var(--accent-blue)] tracking-wide uppercase">
            Audit Ledger
          </span>
          <h1 className="font-display text-3xl sm:text-4xl lg:text-5xl font-semibold text-[var(--text-primary)] tracking-tight mt-1.5 leading-[1.15]">
            Call History &amp; Audit
          </h1>
          <p className="text-[15px] text-[var(--text-secondary)] mt-2 max-w-2xl leading-relaxed">
            Evaluated voice streams, calibrated acoustic risk trajectories, and verification outcomes.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <GlassButton
            variant="secondary"
            size="sm"
            icon={<RefreshCw className="w-3.5 h-3.5" />}
            onClick={() => fetchCalls(true)}
          >
            Refresh
          </GlassButton>
        </div>
      </div>

      {/* ─── Search & Clean Filter Bar (No Pill Capsules) ─────────────── */}
      <div className="flex flex-col sm:flex-row items-center justify-between gap-4">
        <div className="relative w-full sm:w-80">
          <Search className="w-4 h-4 text-[var(--text-muted)] absolute left-3.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search by caller, label, or ID..."
            className="w-full pl-9 pr-4 py-2.5 rounded-full text-xs bg-[var(--btn-secondary-bg)] border border-[var(--btn-secondary-border)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]/60 focus:outline-none focus:border-[var(--accent-blue)] transition-colors shadow-xs"
          />
        </div>

        {/* Clean Standard Filter Selector */}
        <div className="flex items-center gap-2 w-full sm:w-auto">
          <span className="text-xs text-[var(--text-muted)] font-medium hidden sm:inline">Filter by:</span>
          <select
            value={selectedRiskFilter}
            onChange={(e) => setSelectedRiskFilter(e.target.value)}
            aria-label="Filter sessions by risk level"
            className="px-4 py-2 rounded-full text-xs font-medium text-[var(--text-primary)] bg-[var(--btn-secondary-bg)] border border-[var(--btn-secondary-border)] focus:outline-none cursor-pointer"
          >
            <option value="all">All Sessions ({allCalls.length})</option>
            <option value="NO ACTION">Authentic Baselines</option>
            <option value="ELEVATED">Elevated Risk</option>
            <option value="RECOMMEND VERIFICATION">Verification Recommended</option>
          </select>
        </div>
      </div>

      {/* ─── Full-Width Call Activity List ────────────────────────────── */}
      {loading ? (
        <div className="space-y-3">
          {[...Array(2)].map((_, i) => (
            <div key={i} className="h-24 card-apple animate-pulse" />
          ))}
        </div>
      ) : error ? (
        <div className="card-apple p-10 text-center space-y-3">
          <div className="text-[var(--signal-coral)] text-sm font-medium">{error}</div>
          <GlassButton variant="secondary" size="sm" onClick={() => fetchCalls(true)}>
            Retry
          </GlassButton>
        </div>
      ) : filteredCalls.length === 0 ? (
        <div className="card-apple p-14 text-center space-y-4 max-w-md mx-auto">
          <div className="w-14 h-14 rounded-2xl bg-[var(--border-subtle)] flex items-center justify-center text-[var(--text-muted)] mx-auto">
            <PhoneCall className="w-6 h-6" />
          </div>
          <div className="space-y-1.5">
            <h3 className="font-display font-semibold text-xl text-[var(--text-primary)]">No Records Found</h3>
            <p className="text-xs text-[var(--text-muted)] leading-relaxed">
              Start live protection or analyze a recording to evaluate calls and populate the ledger.
            </p>
          </div>
          <div className="pt-2">
            <GlassButton variant="primary" onClick={() => navigate('/live')}>
              Start live protection
            </GlassButton>
          </div>
        </div>
      ) : (
        <div className="space-y-3">
          {filteredCalls.map((call) => (
            <div
              key={call.id}
              onClick={() => navigate(`/report/${call.id}`)}
              className="card-apple p-6 flex flex-col md:flex-row md:items-center justify-between gap-5 transition-all duration-150 cursor-pointer group hover:bg-[var(--bg-surface-subtle)]"
            >
              {/* Left Column: Caller Identity & Time */}
              <div className="flex items-start sm:items-center gap-4 min-w-0">
                <div className="w-11 h-11 rounded-2xl bg-[var(--accent-blue-subtle)] flex items-center justify-center text-[var(--accent-blue)] flex-shrink-0 group-hover:scale-105 transition-transform">
                  <PhoneCall className="w-5 h-5" />
                </div>
                <div className="min-w-0 space-y-1">
                  <div className="font-semibold text-base text-[var(--text-primary)] tracking-tight truncate">
                    {call.label || 'Protected Voice Call'}
                  </div>
                  <div className="text-xs text-[var(--text-muted)] flex flex-wrap items-center gap-2 font-mono">
                    <span>{formatDate(call.started_at)}</span>
                    <span>&middot;</span>
                    <span>{formatTimestamp(call.started_at)}</span>
                    {call.duration_s != null && (
                      <>
                        <span>&middot;</span>
                        <span>{formatSeconds(call.duration_s)} duration</span>
                      </>
                    )}
                  </div>
                </div>
              </div>

              {/* Right Column: Score & Status */}
              <div className="flex items-center justify-between md:justify-end gap-6 pt-3 md:pt-0 border-t md:border-t-0 border-[var(--border-hairline)]">
                <div className="text-left md:text-right">
                  <span className="text-[10px] uppercase font-mono font-medium text-[var(--text-muted)] block">Peak Risk</span>
                  <span className="font-display text-xl font-bold tabular-nums text-[var(--text-primary)]">
                    {formatProbability(call.peak_risk)}
                  </span>
                </div>

                <div className="flex items-center gap-3">
                  <SignalBadge type="band" value={call.band} />
                  <button
                    type="button"
                    onClick={(e) => handleDeleteCall(e, call.id)}
                    title="Delete call record"
                    className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--signal-coral)] hover:bg-[var(--signal-coral)]/10 transition-colors"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                  <ChevronRight className="w-4 h-4 text-[var(--text-muted)] group-hover:text-[var(--text-primary)] group-hover:translate-x-0.5 transition-all" />
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
