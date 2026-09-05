import React, { useState, useEffect } from 'react';
import { api } from '../../lib/api';
import { CybercrimeDossier } from '../../types/sonara';
import {
  FileText,
  Download,
  Printer,
  ShieldCheck,
  Lock,
  Copy,
  Check,
  X,
  AlertCircle,
  ExternalLink,
  ShieldAlert,
  Cpu,
  FileCode,
  Landmark,
  Scale,
  Zap,
} from 'lucide-react';
import { useApp } from '../../app/providers';
import { sound } from '../../lib/soundEngine';
import {
  printDossierCertificate,
  downloadDossierHtmlCertificate,
} from '../../lib/dossierPrintEngine';

export interface CybercrimeDossierModalProps {
  isOpen: boolean;
  onClose: () => void;
  callId: string;
}

export const CybercrimeDossierModal: React.FC<CybercrimeDossierModalProps> = ({
  isOpen,
  onClose,
  callId,
}) => {
  const { showToast } = useApp();
  const [loading, setLoading] = useState<boolean>(true);
  const [dossier, setDossier] = useState<CybercrimeDossier | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copiedHash, setCopiedHash] = useState<boolean>(false);
  const [copiedRef, setCopiedRef] = useState<boolean>(false);
  const [copiedFir, setCopiedFir] = useState<boolean>(false);

  useEffect(() => {
    if (!isOpen || !callId) return;

    let mounted = true;
    setLoading(true);
    setError(null);

    api
      .getCybercrimeDossier(callId)
      .then((res) => {
        if (mounted) {
          if (res.status === 'ok' && res.dossier) {
            setDossier(res.dossier);
          } else {
            setError('Could not generate 1930 dossier for this call.');
          }
          setLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (mounted) {
          setError(err instanceof Error ? err.message : 'Failed to fetch dossier');
          setLoading(false);
        }
      });

    return () => {
      mounted = false;
    };
  }, [isOpen, callId]);

  if (!isOpen) return null;

  const handleCopyHash = () => {
    if (!dossier?.digital_integrity_seal?.checksum) return;
    navigator.clipboard.writeText(dossier.digital_integrity_seal.checksum);
    setCopiedHash(true);
    sound.playHapticTick();
    setTimeout(() => setCopiedHash(false), 2000);
    showToast('Integrity SHA-256 seal copied to clipboard', 'info');
  };

  const handleCopyRef = () => {
    if (!dossier?.incident_reference) return;
    navigator.clipboard.writeText(dossier.incident_reference);
    setCopiedRef(true);
    sound.playHapticTick();
    setTimeout(() => setCopiedRef(false), 2000);
    showToast('Incident Reference copied to clipboard', 'info');
  };

  const handleCopyFirText = () => {
    if (!dossier?.ai_legal_fir_brief) return;
    const brief = dossier.ai_legal_fir_brief;
    const sectionsText = brief.statutory_offences
      ?.map((s) => `• ${s.section} (${s.act}): ${s.offence} - ${s.applicability}`)
      .join('\n');
    const actionsText = brief.recommended_police_actions?.map((a) => `• ${a}`).join('\n');
    const text = `COMPLAINT UNDER SECTION 65B IEA / SECTION 63 BSA\nINCIDENT REF: ${dossier.incident_reference}\n\nEXECUTIVE COMPLAINT STATEMENT:\n${brief.executive_synopsis}\n\nMODUS OPERANDI:\n${brief.modus_operandi}\n\nSTATUTORY PENAL OFFENCES:\n${sectionsText || 'None registered'}\n\nPOLICE ACTION DIRECTIVES:\n${actionsText || 'None recorded'}\n\nFORENSIC INTEGRITY SEAL:\n${dossier.digital_integrity_seal.checksum}`;
    navigator.clipboard.writeText(text);
    setCopiedFir(true);
    sound.playHapticTick();
    setTimeout(() => setCopiedFir(false), 2000);
    showToast('Legal Police FIR Brief copied to clipboard', 'success');
  };

  const handleDownloadJson = () => {
    if (!dossier) return;
    sound.playHapticTick();
    const blob = new Blob([JSON.stringify(dossier, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `1930_NCRP_Dossier_${callId}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast('Official 1930 NCRP JSON Dossier downloaded', 'success');
  };

  const handlePrint = () => {
    if (!dossier) return;
    sound.playHapticTick();
    printDossierCertificate(dossier);
    showToast('Opening official Government Section 65B Print Certificate...', 'info');
  };

  const handleDownloadHtml = () => {
    if (!dossier) return;
    sound.playHapticTick();
    downloadDossierHtmlCertificate(dossier);
    showToast('Downloaded standalone Section 65B Evidence Certificate (HTML)', 'success');
  };

  return (
    <div
      className="fixed inset-0 z-[100] flex items-center justify-center p-3 sm:p-6 bg-black/80 backdrop-blur-2xl animate-in fade-in duration-200"
      role="dialog"
      aria-modal="true"
      aria-labelledby="dossier-modal-title"
    >
      <div className="w-full max-w-4xl max-h-[90vh] overflow-hidden shadow-[0_32px_96px_-16px_rgba(0,0,0,0.95),0_0_0_1px_rgba(255,255,255,0.08)_inset] flex flex-col border border-white/10 bg-[#090d16]/95 backdrop-blur-3xl text-[var(--text-primary)] rounded-3xl">
        {/* Specular Edge Highlight */}
        <div className="h-[1px] w-full bg-gradient-to-r from-transparent via-indigo-400/30 to-transparent" />

        {/* Modal Header */}
        <div className="px-6 py-4.5 border-b border-white/[0.08] flex items-center justify-between bg-white/[0.02] shrink-0">
          <div className="flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-2xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center text-indigo-400 shadow-[0_0_16px_rgba(99,102,241,0.2)_inset]">
              <FileText className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 id="dossier-modal-title" className="text-base font-semibold text-white tracking-tight">
                  1930 / NCRP Cybercrime Complaint Dossier
                </h2>
                <span className="text-[10px] uppercase font-mono font-semibold tracking-wider px-2 py-0.5 rounded-full bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
                  BSA Sec 63 / 65B
                </span>
                <span className="hidden sm:inline-block text-[10px] uppercase font-mono tracking-wider px-2 py-0.5 rounded-full bg-white/5 text-[var(--text-muted)] border border-white/10">
                  Schema v1930.2026.1
                </span>
              </div>
              <div className="text-xs text-[var(--text-muted)] mt-0.5">
                Official Incident Telemetry &middot; National Cyber Crime Reporting Portal (cybercrime.gov.in)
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

        {/* Scrollable Body */}
        <div className="p-5 sm:p-7 overflow-y-auto space-y-6 flex-1 text-left">
          {loading && (
            <div className="py-24 text-center space-y-3">
              <div className="w-10 h-10 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin mx-auto" />
              <div className="text-sm font-semibold text-white">
                Compiling Section 65B BSA Forensic Dossier &amp; Cryptographic SHA-256 Seal...
              </div>
            </div>
          )}

          {error && (
            <div className="p-4 rounded-2xl bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs flex items-center gap-3">
              <AlertCircle className="w-5 h-5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {!loading && dossier && (
            <div className="space-y-5">
              {/* Government Official Banner */}
              <div className="relative overflow-hidden rounded-2xl border border-indigo-500/25 bg-gradient-to-b from-indigo-950/40 via-[#0d1222] to-[#090d16] p-5 shadow-lg space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-indigo-500/15 pb-3.5">
                  <div className="space-y-0.5">
                    <div className="text-[11px] uppercase tracking-widest font-semibold text-indigo-300 flex items-center gap-1.5">
                      <Landmark className="w-3.5 h-3.5 text-indigo-400" />
                      <span>Ministry of Home Affairs &middot; Government of India</span>
                    </div>
                    <div className="text-base sm:text-lg font-bold text-white tracking-tight">
                      National Cyber Crime Reporting Portal (NCRP) Telephony Evidence
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={handleCopyRef}
                    className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-indigo-500/10 hover:bg-indigo-500/15 border border-indigo-500/25 transition-colors cursor-pointer group"
                  >
                    <div className="text-left font-mono">
                      <div className="text-[9px] text-[var(--text-muted)] uppercase tracking-wider">INCIDENT REF</div>
                      <div className="text-xs font-bold text-indigo-200 tracking-wider">
                        {dossier.incident_reference}
                      </div>
                    </div>
                    {copiedRef ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5 text-indigo-300 group-hover:text-white" />}
                  </button>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
                  <div className="p-3 rounded-xl bg-black/40 border border-white/[0.06]">
                    <span className="text-[10px] text-[var(--text-muted)] block uppercase font-mono">Jurisdiction</span>
                    <span className="font-semibold text-white truncate block">{dossier.jurisdiction}</span>
                  </div>
                  <div className="p-3 rounded-xl bg-black/40 border border-white/[0.06]">
                    <span className="text-[10px] text-[var(--text-muted)] block uppercase font-mono">Reporting Core</span>
                    <span className="font-semibold text-white truncate block">Sonara Unified Telephony</span>
                  </div>
                  <div className="p-3 rounded-xl bg-black/40 border border-white/[0.06]">
                    <span className="text-[10px] text-[var(--text-muted)] block uppercase font-mono">Duty Examiner</span>
                    <span className="font-semibold text-white truncate block">{dossier.operator_id}</span>
                  </div>
                  <div className="p-3 rounded-xl bg-black/40 border border-white/[0.06]">
                    <span className="text-[10px] text-[var(--text-muted)] block uppercase font-mono">Recorded UTC</span>
                    <span className="font-mono text-[11px] text-indigo-200 truncate block">
                      {new Date(dossier.recorded_timestamp_utc).toLocaleDateString()} {new Date(dossier.recorded_timestamp_utc).toLocaleTimeString()}
                    </span>
                  </div>
                </div>
              </div>

              {/* Digital Integrity Seal (Section 65B BSA) */}
              <div className="bg-emerald-950/15 border border-emerald-500/30 rounded-2xl p-4.5 space-y-3 shadow-sm">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-xs font-semibold text-emerald-400 uppercase tracking-wider">
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    <span>Digital Cryptographic Seal &middot; Section 65B Indian Evidence Act</span>
                  </div>
                  <button
                    type="button"
                    onClick={handleCopyHash}
                    className="text-xs text-emerald-400 hover:text-emerald-300 flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-emerald-500/10 border border-emerald-500/20 transition-colors cursor-pointer"
                  >
                    {copiedHash ? <Check className="w-3.5 h-3.5 text-emerald-300" /> : <Copy className="w-3.5 h-3.5" />}
                    <span>{copiedHash ? 'Copied' : 'Copy Seal'}</span>
                  </button>
                </div>
                <div className="bg-black/60 p-3 rounded-xl font-mono text-xs text-emerald-300 break-all select-all border border-emerald-500/20 shadow-inner">
                  {dossier.digital_integrity_seal.checksum}
                </div>
                <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                  {dossier.digital_integrity_seal.attestation_statement}
                </p>
              </div>

              {/* AI Legal FIR Brief & Statutory Complaint (Groq LPU / BSA Sec 63) */}
              {dossier.ai_legal_fir_brief && (
                <div className="p-5 rounded-2xl border border-indigo-500/30 bg-gradient-to-b from-indigo-500/[0.08] to-purple-500/[0.03] space-y-4 shadow-[0_12px_32px_rgba(99,102,241,0.12)]">
                  <div className="flex items-center justify-between flex-wrap gap-2">
                    <div className="flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-amber-400 animate-pulse shadow-[0_0_8px_rgba(251,191,36,0.6)]" />
                      <span className="text-xs font-bold uppercase tracking-wider text-indigo-300 flex items-center gap-1.5">
                        <Scale className="w-4 h-4 text-amber-400" />
                        <span>Police FIR Legal Brief &middot; {dossier.ai_legal_fir_brief.engine}</span>
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={handleCopyFirText}
                      className="text-xs text-indigo-200 hover:text-white flex items-center gap-1.5 px-3 py-1 rounded-lg bg-indigo-500/20 border border-indigo-500/30 transition-all hover:border-indigo-400 cursor-pointer shadow-sm"
                    >
                      {copiedFir ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      <span>{copiedFir ? 'Copied FIR Text' : 'Copy FIR Text'}</span>
                    </button>
                  </div>

                  {/* Executive Police Complaint Synopsis */}
                  <div className="bg-black/50 p-4 rounded-xl border border-indigo-500/20 space-y-2">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-indigo-300/90 font-bold block flex items-center gap-1">
                      <Zap className="w-3 h-3 text-amber-400" />
                      <span>Formal Complaint Narrative (cybercrime.gov.in / 1930 Portal)</span>
                    </span>
                    <p className="text-xs text-white/95 leading-relaxed font-sans select-text">
                      {dossier.ai_legal_fir_brief.executive_synopsis}
                    </p>
                  </div>

                  {/* Statutory Penal Codes Grid */}
                  {dossier.ai_legal_fir_brief.statutory_offences && dossier.ai_legal_fir_brief.statutory_offences.length > 0 && (
                    <div className="space-y-2">
                      <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)] font-bold block">
                        Statutory Penal Offence Matrix (BNS 2023 & IT Act 2000)
                      </span>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        {dossier.ai_legal_fir_brief.statutory_offences.map((off, idx) => (
                          <div key={idx} className="p-3 rounded-xl bg-white/[0.03] border border-white/[0.08] text-xs space-y-1">
                            <div className="flex items-center justify-between">
                              <span className="font-bold text-amber-300 text-[11px] font-mono">{off.section}</span>
                              <span className="text-[9px] font-mono text-indigo-300 bg-indigo-500/15 px-1.5 py-0.5 rounded border border-indigo-500/20">{off.act}</span>
                            </div>
                            <div className="font-semibold text-white/95 text-[11px]">{off.offence}</div>
                            <div className="text-[10px] text-[var(--text-secondary)] leading-normal">{off.applicability}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Recommended Police Actions */}
                  {dossier.ai_legal_fir_brief.recommended_police_actions && (
                    <div className="p-3.5 rounded-xl bg-black/40 border border-white/[0.06] space-y-1.5">
                      <span className="text-[10px] font-mono uppercase tracking-wider text-amber-300 font-bold block">
                        Urgent Law Enforcement Directives (For Duty Cyber Cell Officer)
                      </span>
                      <ul className="text-xs text-[var(--text-secondary)] space-y-1 list-disc list-inside">
                        {dossier.ai_legal_fir_brief.recommended_police_actions.map((act, idx) => (
                          <li key={idx} className="leading-snug">{act}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {/* Grid: Scam Playbook + Acoustic Telemetry */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {/* Left: Playbook & Threat Classification */}
                <div className="p-5 rounded-2xl border border-white/[0.08] bg-white/[0.02] space-y-3 flex flex-col justify-between">
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)] flex items-center gap-1.5">
                        <ShieldAlert className="w-3.5 h-3.5 text-rose-400" />
                        <span>Scam Playbook Assessment</span>
                      </span>
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider bg-rose-500/15 text-rose-300 border border-rose-500/30">
                        {dossier.incident_classification.assessed_threat_severity} SEVERITY
                      </span>
                    </div>

                    <div className="space-y-1">
                      <div className="text-base font-bold text-rose-300">
                        {dossier.incident_classification.indian_scam_playbook}
                      </div>
                      <div className="text-xs font-mono text-[var(--text-muted)]">
                        Family Code: {dossier.incident_classification.playbook_family_code}
                      </div>
                    </div>

                    {dossier.incident_classification.coercion_pressure_axes.length > 0 && (
                      <div className="space-y-1.5">
                        <span className="text-[10px] uppercase font-mono text-[var(--text-muted)]">Coercion Vectors</span>
                        <div className="flex flex-wrap gap-1.5">
                          {dossier.incident_classification.coercion_pressure_axes.map((axis, idx) => (
                            <span
                              key={idx}
                              className="px-2 py-0.5 rounded-md bg-rose-500/10 text-rose-300 border border-rose-500/20 text-[11px] font-mono"
                            >
                              {axis}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  {dossier.incident_classification.coercion_explanation && (
                    <p className="text-xs text-[var(--text-secondary)] italic bg-black/40 p-3 rounded-xl border border-white/[0.06] mt-2">
                      &ldquo;{dossier.incident_classification.coercion_explanation}&rdquo;
                    </p>
                  )}
                </div>

                {/* Right: Voice Biometrics Evidence */}
                <div className="p-5 rounded-2xl border border-white/[0.08] bg-white/[0.02] space-y-3 flex flex-col justify-between">
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)] flex items-center gap-1.5">
                        <Cpu className="w-3.5 h-3.5 text-cyan-400" />
                        <span>Acoustic Forensics (S1)</span>
                      </span>
                      <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                        {dossier.voice_biometrics_forensics.risk_band}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 gap-3 text-xs">
                      <div className="p-3 rounded-xl bg-black/40 border border-white/[0.06]">
                        <span className="text-[10px] text-[var(--text-muted)] block uppercase font-mono">Synthetic Prob</span>
                        <span className="text-xl font-bold font-mono text-rose-400">
                          {(dossier.voice_biometrics_forensics.peak_synthetic_probability * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="p-3 rounded-xl bg-black/40 border border-white/[0.06]">
                        <span className="text-[10px] text-[var(--text-muted)] block uppercase font-mono">Vocoder Anomalies</span>
                        <span className="text-xl font-bold font-mono text-amber-300">
                          {dossier.voice_biometrics_forensics.vocoder_anomalies_detected ? 'DETECTED' : 'CLEAN'}
                        </span>
                      </div>
                    </div>

                    <div className="space-y-1 text-xs text-[var(--text-secondary)]">
                      <div className="flex justify-between">
                        <span className="text-[var(--text-muted)]">Model Architecture:</span>
                        <span className="font-mono text-white text-[11px]">{dossier.voice_biometrics_forensics.model_architecture}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-[var(--text-muted)]">Speech / Call Duration:</span>
                        <span className="font-mono text-white text-[11px]">
                          {dossier.voice_biometrics_forensics.speech_duration_seconds}s / {dossier.voice_biometrics_forensics.total_call_duration_seconds}s
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="text-[11px] font-mono text-[var(--text-muted)] bg-black/40 p-2.5 rounded-xl border border-white/[0.06]">
                    Baseline Calibrator: {dossier.voice_biometrics_forensics.calibration_reference}
                  </div>
                </div>
              </div>

              {/* Redacted Linguistic Evidence Table */}
              <div className="p-5 rounded-2xl border border-white/[0.08] bg-white/[0.02] space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Redacted Linguistic Indicators (S3)
                  </h3>
                  <span className="text-[10px] font-mono text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
                    Zero PII Disclosure &middot; DPDP Act Compliant
                  </span>
                </div>

                {dossier.redacted_linguistic_evidence && dossier.redacted_linguistic_evidence.length > 0 ? (
                  <div className="space-y-2">
                    {dossier.redacted_linguistic_evidence.map((item, idx) => (
                      <div
                        key={idx}
                        className="bg-black/40 p-3 rounded-xl border border-white/[0.06] flex items-start gap-3 text-xs"
                      >
                        <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono text-[10px] uppercase shrink-0">
                          {item.category}
                        </span>
                        <span className="font-mono text-[var(--text-secondary)] break-words leading-relaxed">
                          &ldquo;{item.redacted_span}&rdquo;
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-xs text-[var(--text-muted)] italic p-3 bg-black/30 rounded-xl">
                    No explicit high-risk coercive phrase matches identified in call transcript.
                  </div>
                )}
              </div>

              {/* Defensive Interventions & Privacy */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                <div className="p-4 rounded-2xl border border-white/[0.08] bg-white/[0.02] space-y-1.5">
                  <div className="font-semibold text-white uppercase tracking-wider text-[11px]">
                    Interventions Audit
                  </div>
                  <div className="space-y-1 text-[var(--text-secondary)]">
                    <div>Active Spoken Challenge: <b className="text-white font-mono">{dossier.defensive_interventions.active_challenge_verdict || 'NOT ISSUED'}</b></div>
                    <div>Out-of-Band Verification: <b className="text-white font-mono">{dossier.defensive_interventions.out_of_band_status || 'NOT DISPATCHED'}</b></div>
                  </div>
                </div>

                <div className="p-4 rounded-2xl border border-white/[0.08] bg-white/[0.02] space-y-1.5">
                  <div className="font-semibold text-white uppercase tracking-wider text-[11px] flex items-center gap-1.5">
                    <Lock className="w-3.5 h-3.5 text-indigo-400" />
                    <span>Data Protection Act Certification</span>
                  </div>
                  <p className="text-[var(--text-muted)] text-[11px] leading-relaxed">
                    Zero raw audio retained. In-memory volatile analysis only. Complies with DPDP Act 2023 and CERT-In evidence guidelines.
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Modal Footer */}
        <div className="px-6 py-4 border-t border-white/[0.08] flex flex-wrap items-center justify-between gap-3 bg-white/[0.02] shrink-0">
          <a
            href="https://cybercrime.gov.in"
            target="_blank"
            rel="noopener noreferrer"
            className="text-xs text-indigo-400 hover:text-indigo-300 flex items-center gap-1 transition-colors"
          >
            <span>cybercrime.gov.in (Helpline 1930)</span>
            <ExternalLink className="w-3 h-3" />
          </a>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleDownloadHtml}
              disabled={!dossier}
              className="px-3.5 py-2 rounded-full text-xs font-medium text-slate-300 hover:text-white bg-white/5 hover:bg-white/10 border border-white/10 transition-colors flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
            >
              <FileCode className="w-3.5 h-3.5" />
              <span>Save Certificate</span>
            </button>
            <button
              type="button"
              onClick={handleDownloadJson}
              disabled={!dossier}
              className="px-3.5 py-2 rounded-full text-xs font-medium text-slate-300 hover:text-white bg-white/5 hover:bg-white/10 border border-white/10 transition-colors flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Export JSON</span>
            </button>
            <button
              type="button"
              onClick={handlePrint}
              disabled={!dossier}
              className="px-4.5 py-2 rounded-full text-xs font-semibold bg-white text-black hover:bg-slate-200 transition-colors flex items-center gap-1.5 cursor-pointer disabled:opacity-40 shadow-[0_0_20px_rgba(255,255,255,0.2)] active:scale-98"
            >
              <Printer className="w-3.5 h-3.5" />
              <span>Print / Save PDF</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
