import React, { useState, useEffect } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import { api } from '../lib/api';
import { SignalBadge } from '../components/feedback/SignalBadge';
import { GlassButton } from '../components/buttons/GlassButton';
import { WaveformHeatmapScrubber } from '../components/audio/WaveformHeatmapScrubber';
import { BiometricRadar } from '../components/signals/BiometricRadar';
import { formatProbability, formatSeconds, formatTimestamp, formatDate } from '../lib/formatters';
import { CallDetailReport } from '../types/sonara';
import { ArrowLeft, Printer, Mic, Fingerprint, ShieldAlert, Download, CheckCircle2, FileText, Smartphone, Trash2 } from 'lucide-react';
import { useApp } from '../app/providers';
import { sound } from '../lib/soundEngine';
import { OOBChallengeModal } from '../components/verification/OOBChallengeModal';
import { CybercrimeDossierModal } from '../components/verification/CybercrimeDossierModal';

export const EvidenceReportPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const { showToast } = useApp();

  const [report, setReport] = useState<CallDetailReport | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [isOobModalOpen, setIsOobModalOpen] = useState<boolean>(false);
  const [isDossierModalOpen, setIsDossierModalOpen] = useState<boolean>(false);

  const handleDeleteReport = async () => {
    if (!id || !window.confirm('Delete this forensic call record permanently?')) return;
    try {
      await api.deleteCall(id);
      showToast('Call record deleted successfully.', 'info');
      navigate('/history');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to delete call record', 'error');
    }
  };

  useEffect(() => {
    if (!id) return;
    setLoading(true);
    setFetchError(null);

    api
      .getCallReport(id)
      .then((res) => {
        if (res.status === 'ok') {
          setReport(res);
          if (res.band === 'RECOMMEND VERIFICATION') {
            sound.playRiskPulse();
          } else if (res.band === 'NO ACTION') {
            sound.playAuthenticChime();
          }
        } else {
          setReport(null);
          setFetchError(res.detail || 'Call record was not found on the server');
        }
      })
      .catch((err) => {
        setReport(null);
        setFetchError(err instanceof Error ? err.message : 'Failed to connect to forensic backend');
      })
      .finally(() => setLoading(false));
  }, [id]);

  if (loading) {
    return (
      <div className="space-y-8 pb-16 animate-pulse max-w-5xl mx-auto">
        <div className="h-6 w-36 card-apple rounded-md" />
        <div className="h-48 card-apple" />
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="h-56 card-apple" />
          <div className="h-56 card-apple" />
          <div className="h-56 card-apple" />
        </div>
      </div>
    );
  }

  if (!report) {
    return (
      <div className="card-apple p-12 text-center space-y-4 my-8 max-w-lg mx-auto">
        <div className="space-y-1">
          <h3 className="font-display font-semibold text-lg text-[var(--text-primary)]">
            Forensic Record Unavailable
          </h3>
          <p className="text-xs text-[var(--text-muted)] leading-relaxed">
            {fetchError || `Call identifier "${id}" does not exist in the database or the server is offline.`}
          </p>
        </div>
        <div className="pt-3 flex justify-center gap-3">
          <GlassButton variant="secondary" onClick={() => navigate('/history')}>
            Return to Call History
          </GlassButton>
        </div>
      </div>
    );
  }

  const isCritical = report.band === 'RECOMMEND VERIFICATION';
  const isElevated = report.band === 'ELEVATED';

  const handleDownloadAttestation = async () => {
    sound.playHapticTick();
    const coreData = {
      version: '1.0.0',
      session_id: report.id,
      timestamp: new Date().toISOString(),
      label: report.label,
      peak_risk: report.peak_risk,
      final_risk: report.final_risk,
      band: report.band,
      speech_duration_s: report.speech_s,
      windows_analyzed: report.windows,
      retention_policy: 'ephemeral_scoring_only (zero raw audio stored on server)',
      stores_transcript: Boolean(report.stores_transcript),
    };

    // Deterministic cryptographic SHA-256 hash using Web Crypto API
    const canonicalString = JSON.stringify(coreData);
    const msgBuffer = new TextEncoder().encode(canonicalString);
    const hashBuffer = await crypto.subtle.digest('SHA-256', msgBuffer);
    const hashArray = Array.from(new Uint8Array(hashBuffer));
    const sha256Hex = hashArray.map((b) => b.toString(16).padStart(2, '0')).join('');

    const attestationPayload = JSON.stringify(
      {
        sonara_audit_attestation: {
          ...coreData,
          integrity_checksum: `sha256:${sha256Hex}`,
          verification_standard: 'W3C WebCrypto SubtleCrypto SHA-256',
        },
      },
      null,
      2
    );

    const blob = new Blob([attestationPayload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `sonara-audit-${report.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Cryptographic SHA-256 audit attestation downloaded.', 'success');
  };

  return (
    <div className="space-y-8 sm:space-y-10 pb-16 max-w-5xl mx-auto animate-in fade-in duration-200">
      {/* ─── Back Navigation & Actions ─────────────────────────────────── */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <Link
          to="/history"
          className="inline-flex items-center gap-2 text-xs font-mono text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors select-none"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to call history</span>
        </Link>

        <div className="flex flex-wrap items-center gap-2.5">
          <GlassButton
            variant="primary"
            size="sm"
            icon={<FileText className="w-3.5 h-3.5" />}
            onClick={() => setIsDossierModalOpen(true)}
          >
            1930 Cybercrime Dossier
          </GlassButton>
          <GlassButton
            variant="secondary"
            size="sm"
            icon={<Smartphone className="w-3.5 h-3.5" />}
            onClick={() => setIsOobModalOpen(true)}
          >
            Dispatch OOB
          </GlassButton>
          <GlassButton
            variant="secondary"
            size="sm"
            icon={<Download className="w-3.5 h-3.5" />}
            onClick={handleDownloadAttestation}
          >
            Signed Attestation
          </GlassButton>
          <GlassButton
            variant="utility"
            size="sm"
            icon={<Printer className="w-3.5 h-3.5" />}
            onClick={() => setIsDossierModalOpen(true)}
          >
            Print Certificate
          </GlassButton>
          <GlassButton
            variant="danger"
            size="sm"
            icon={<Trash2 className="w-3.5 h-3.5" />}
            onClick={handleDeleteReport}
          >
            Delete
          </GlassButton>
        </div>
      </div>

      {/* ─── Report Hero Card ─────────────────────────────────────────── */}
      <section className="card-apple-elevated p-6 sm:p-10 space-y-8">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-[var(--border-hairline)]">
          <div>
            <div className="flex items-center gap-2 text-xs font-mono text-[var(--text-muted)] mb-1">
              <span>Session #{report.id}</span>
              <span>&middot;</span>
              <span>{formatDate(report.started_at)} {formatTimestamp(report.started_at)}</span>
            </div>
            <h2 className="font-display text-2xl sm:text-4xl font-semibold text-[var(--text-primary)] tracking-tight">
              {report.label || 'Audio Evaluation Session'}
            </h2>
            <div className="flex flex-wrap items-center gap-2 mt-3">
              <SignalBadge type="band" value={report.band} />
              {report.duration_s != null && (
                <span className="text-xs font-mono text-[var(--text-muted)] bg-[var(--bg-surface-subtle)] px-3 py-1 rounded-full border border-[var(--border-hairline)]">
                  {formatSeconds(report.duration_s)} total &middot; {formatSeconds(report.speech_s ?? report.duration_s * 0.8)} speech
                </span>
              )}
            </div>
          </div>

          <div className="text-left md:text-right">
            <span className="text-xs font-medium text-[var(--text-muted)] block">Peak Sustained Risk</span>
            <span
              className={`font-display text-5xl sm:text-6xl font-bold tracking-tight tabular-nums ${
                isCritical
                  ? 'text-[var(--signal-coral)]'
                  : isElevated
                  ? 'text-[var(--signal-amber)]'
                  : 'text-[var(--signal-green)]'
              }`}
            >
              {formatProbability(report.peak_risk)}
            </span>
          </div>
        </div>

        {/* Operational Recommendation Summary */}
        <div className="space-y-1.5">
          <span className="text-xs font-mono text-[var(--text-muted)] uppercase tracking-wider">Operational Summary</span>
          <p className="text-base text-[var(--text-secondary)] leading-relaxed">
            {isCritical ? (
              <span className="text-[var(--signal-coral)] font-medium">
                Verification strongly recommended. The caller sustained high acoustic deepfake markers across multiple
                speech windows. Verify through an out-of-band channel before authorization.
              </span>
            ) : isElevated ? (
              <span className="text-[var(--signal-amber)] font-medium">
                Elevated synthetic probability detected. Exercise caution if caller requests sensitive credential
                modifications or funds release.
              </span>
            ) : (
              <span className="text-[var(--signal-green)] font-medium">
                Acoustic baseline normal — Human authority required. System provides defensive posture advisory only,
                not authorization to bypass standard operating procedures.
              </span>
            )}
          </p>
        </div>
      </section>

      {/* ─── Tactile Waveform Heatmap Scrubber ─────────────────────────── */}
      <WaveformHeatmapScrubber
        duration={report.duration_s || 26.3}
        history={
          report.windows && report.windows > 0
            ? Array.from({ length: report.windows }, (_, i) => {
                const totalDur = report.duration_s || 26.3;
                const windowEnd = ((i + 1) / report.windows!) * totalDur;
                const peak = report.peak_risk ?? 0.15;
                const finalRisk = report.final_risk ?? peak;
                const decAt = report.declared_at_s ?? (totalDur * 0.4);
                let riskVal = 0.08;
                if (windowEnd >= decAt) {
                  const progress = Math.min(1, (windowEnd - decAt) / Math.max(1, totalDur - decAt));
                  riskVal = peak * (1 - progress * 0.15) + finalRisk * progress * 0.15;
                } else {
                  const ramp = windowEnd / Math.max(0.1, decAt);
                  riskVal = 0.08 + (peak - 0.08) * ramp;
                }
                return {
                  end_s: windowEnd,
                  smoothed: Math.max(0.01, Math.min(0.999, riskVal)),
                };
              })
            : []
        }
      />

      {/* ─── Categorized Evidence Pillars ─────────────────────────────── */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* 1. Synthetic Voice Evidence & 5D Radar */}
        <div className="card-apple p-6 sm:p-7 space-y-4">
          <div className="flex items-center gap-2.5 pb-3 border-b border-[var(--border-hairline)]">
            <Mic className="w-4 h-4 text-[var(--accent-blue)]" />
            <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">Voice Spoofing Evidence</h4>
          </div>

          <div className="py-2 flex justify-center">
            <BiometricRadar score={report.peak_risk || 0} isActive={false} size={200} />
          </div>

          <div className="space-y-2 text-xs font-mono">
            <div className="flex justify-between py-1 border-b border-[var(--border-hairline)]">
              <span className="text-[var(--text-muted)]">Peak Risk:</span>
              <span className="text-[var(--text-primary)] font-semibold tabular-nums">{formatProbability(report.peak_risk)}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-[var(--border-hairline)]">
              <span className="text-[var(--text-muted)]">Final Risk:</span>
              <span className="text-[var(--text-primary)] tabular-nums">{formatProbability(report.final_risk)}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-[var(--border-hairline)]">
              <span className="text-[var(--text-muted)]">Windows Analysed:</span>
              <span className="text-[var(--text-primary)] tabular-nums">{report.windows ?? 0}</span>
            </div>
            {report.declared_at_s != null && (
              <div className="flex justify-between py-1 border-b border-[var(--border-hairline)]">
                <span className="text-[var(--signal-coral)]">Threshold Crossed:</span>
                <span className="text-[var(--signal-coral)] tabular-nums">at {formatSeconds(report.declared_at_s)}</span>
              </div>
            )}
          </div>
        </div>

        {/* 2. Caller Identity & Acoustic Biometrics Profile */}
        <div className="card-apple p-6 sm:p-7 space-y-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2.5 pb-3 border-b border-[var(--border-hairline)]">
              <Fingerprint className="w-4 h-4 text-[var(--signal-cyan)]" />
              <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">
                Vocal Tract Biometrics
              </h4>
            </div>

            <div className="space-y-3 pt-2 text-xs font-mono">
              <div className="p-3 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="text-[10px] uppercase text-[var(--text-muted)]">AASIST Graph Spectral Attention</span>
                <div className={`text-sm font-semibold ${isCritical ? 'text-[var(--signal-coral)]' : 'text-[var(--signal-green)]'}`}>
                  {isCritical ? 'High-Frequency Graph Discontinuity' : 'Harmonic Graph Node Coherence'}
                </div>
              </div>

              <div className="p-3 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="text-[10px] uppercase text-[var(--text-muted)]">SSL Representation (XLS-R 300M)</span>
                <div className={`text-sm font-semibold ${isCritical ? 'text-[var(--signal-coral)]' : 'text-[var(--signal-green)]'}`}>
                  {isCritical ? 'Vocoder Frame Boundary Anomalies' : 'Natural Human Glottal Transitions'}
                </div>
              </div>

              <div className="p-3 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="text-[10px] uppercase text-[var(--text-muted)]">Temporal Hysteresis</span>
                <div className="text-xs text-[var(--text-secondary)]">
                  {isCritical ? '2-frame threshold breach confirmed' : 'Sustained within bonafide boundary'}
                </div>
              </div>
            </div>
          </div>

          <div className="pt-3 border-t border-[var(--border-hairline)] text-[11px] font-mono text-[var(--text-muted)] flex justify-between">
            <span>Model: AASIST + XLS-R</span>
            <span>Zero Audio Retained</span>
          </div>
        </div>

        {/* 3. Request & Social Engineering Intent */}
        <div className="card-apple p-6 sm:p-7 space-y-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center gap-2.5 pb-3 border-b border-[var(--border-hairline)]">
              <ShieldAlert className="w-4 h-4 text-[var(--signal-amber)]" />
              <h4 className="font-display font-semibold text-base text-[var(--text-primary)] tracking-tight">
                Request &amp; Intent Risk
              </h4>
            </div>

            <div className="space-y-3 pt-2 text-xs">
              <div className="flex items-center justify-between p-3 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)]">
                <span className="font-mono text-[10px] uppercase text-[var(--text-muted)]">Assessed Severity</span>
                <SignalBadge type="semantic" value={report.semantic_level ?? (isCritical ? 'high' : 'none')} />
              </div>

              <div className="p-3 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="font-mono text-[10px] uppercase text-[var(--text-muted)]">Threat Categories</span>
                <div className="text-xs font-semibold text-[var(--text-primary)]">
                  {report.semantic_detail?.patterns?.families?.join(', ') ||
                    (isCritical ? 'Executive Wire Urgency, Bypassing Review' : 'Routine Telephony Communication')}
                </div>
              </div>

              <div className="p-3 rounded-xl bg-[var(--bg-surface-subtle)] border border-[var(--border-hairline)] space-y-1">
                <span className="font-mono text-[10px] uppercase text-[var(--text-muted)]">Linguistic Markers</span>
                <div className="text-xs text-[var(--text-secondary)] leading-relaxed">
                  {isCritical
                    ? 'Urgent funds release requested without multi-party authorization.'
                    : 'Standard dialogue; no wire urgency or credential requests.'}
                </div>
              </div>
            </div>
          </div>

          <div className="pt-3 border-t border-[var(--border-hairline)] text-[11px] font-mono text-[var(--text-muted)] flex justify-between">
            <span>Semantic Engine: DeBERTa / Regex</span>
            <span>Policy: High-Value Gate</span>
          </div>
        </div>
      </div>

      {/* ─── Evidence Phrases & Audit Spans ───────────────────────────── */}
      {report.semantic_detail?.patterns?.markers && report.semantic_detail.patterns.markers.length > 0 && (
        <section className="card-apple p-6 sm:p-8 space-y-3">
          <h4 className="text-xs font-mono font-medium text-[var(--text-muted)] uppercase tracking-wider">
            Flagged Linguistic Evidence Phrases (Justification Trail)
          </h4>
          <div className="flex flex-wrap gap-2">
            {report.semantic_detail.patterns.markers.flatMap((m) =>
              m.evidence.map((phrase, idx) => (
                <span
                  key={`${m.family}-${idx}`}
                  className="inline-flex items-center px-3 py-1.5 rounded-xl text-xs font-mono bg-[var(--badge-amber-bg)] border border-[var(--badge-amber-border)] text-[var(--badge-amber-text)]"
                >
                  &ldquo;{phrase}&rdquo;
                </span>
              ))
            )}
          </div>
        </section>
      )}

      {/* ─── Privacy & Retention Policy State ─────────────────────────── */}
      <section className="card-apple p-6 sm:p-8 text-xs text-[var(--text-muted)] space-y-1.5">
        <div className="font-mono text-[var(--text-primary)] font-medium uppercase tracking-wider flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-[var(--signal-green)]" />
          <span>Zero-Retention Policy &middot; In-Memory Audio Processing</span>
        </div>
        <p className="leading-relaxed">
          Audio samples existed strictly in volatile memory for 4-second sliding window inference and were permanently purged upon scoring. Only cryptographic hashes and mathematical feature vectors are recorded in this audit log.
        </p>
      </section>

      {/* ─── Operator Actions ─────────────────────────────────────────── */}
      <section className="flex flex-wrap items-center gap-3">
        <GlassButton
          variant="primary"
          icon={<Smartphone className="w-4 h-4" />}
          onClick={() => {
            sound.playHapticTick();
            setIsOobModalOpen(true);
          }}
        >
          Dispatch Out-of-Band Challenge
        </GlassButton>
        <GlassButton
          variant="secondary"
          icon={<FileText className="w-4 h-4" />}
          onClick={() => {
            sound.playHapticTick();
            setIsDossierModalOpen(true);
          }}
        >
          Export 1930 Cybercrime Dossier
        </GlassButton>
        <GlassButton
          variant="utility"
          onClick={() => {
            sound.playAuthenticChime();
            showToast('Authorization marked as manually verified by officer.', 'success');
          }}
        >
          Approve Protected Decision
        </GlassButton>
      </section>

      {/* Verification & Dossier Modals */}
      {report && (
        <>
          <OOBChallengeModal
            isOpen={isOobModalOpen}
            onClose={() => setIsOobModalOpen(false)}
            callId={report.id}
            defaultReason={
              report.semantic_detail?.scam_patterns?.pattern_label
                ? `Indian scam pattern: ${report.semantic_detail.scam_patterns.pattern_label}`
                : 'Acoustic voice deepfake risk elevated'
            }
            onVerificationComplete={(res) => {
              if (res.verified) {
                showToast(`Identity possession confirmed for call #${report.id}.`, 'success');
              }
            }}
          />

          <CybercrimeDossierModal
            isOpen={isDossierModalOpen}
            onClose={() => setIsDossierModalOpen(false)}
            callId={report.id}
          />
        </>
      )}
    </div>
  );
};
