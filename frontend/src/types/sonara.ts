export type RiskBand = 'NO ACTION' | 'ELEVATED' | 'RECOMMEND VERIFICATION' | 'unscored';

export type ChallengeVerdict = 'PASSED' | 'SUSPICIOUS' | 'FAILED' | 'INVALID';

export type SemanticLevel = 'none' | 'notable' | 'elevated' | 'high';

export type ProtectionState =
  | 'connecting'
  | 'engine_unavailable'
  | 'engine_ready'
  | 'waiting_for_audio'
  | 'not_enough_evidence'
  | 'analyzing'
  | 'no_action'
  | 'elevated'
  | 'recommend_verification'
  | 'verification_completed';

export interface HealthResponse {
  status: 'ready' | 'model_not_trained' | string;
  detail?: string | null;
  checkpoint?: string;
  epoch?: number;
  dev_eer?: number;
  calibrator?: string;
  note?: string;
  models?: { asr?: string; llm?: string; fallback?: string };
  groq?: { configured?: boolean; available?: boolean; asr_model?: string; llm_model?: string; mode?: string };
  bonafide_prior?: number;
  bands?: Record<string, number>;
}

export interface ChunkResult {
  index: number;
  end_s: number;
  speech_s: number;
  instant: number;
  smoothed: number;
  peak: number;
  peak_instant?: number;
  band: RiskBand;
  declared_at: number | null;
  confidence?: number;
  evidence_db?: number;
  eer_tier?: string;
  cumulative_risk?: number;
  is_warmup?: boolean;
}

export interface SessionSummary {
  windows: number;
  speech_s: number;
  peak: number;
  peak_instant?: number;
  final: number;
  band: RiskBand;
  declared_at: number | null;
  confidence?: number;
  evidence_db?: number;
  eer_tier?: string;
  cumulative_risk?: number;
}

export interface AnalyzeResponse {
  status: 'ok' | 'insufficient_audio' | 'unreadable_audio' | 'model_not_trained' | string;
  call_id?: string;
  filename?: string;
  duration_s?: number;
  summary?: SessionSummary;
  history?: ChunkResult[];
  detail?: string;
}

export interface ChallengeIssueResponse {
  status: 'ok' | 'bad_challenge' | string;
  challenge_id: string;
  kind: string;
  prompt: string;
  spoken_length: number;
  detail?: string;
}

export interface ChallengeVerifyResponse {
  status: 'ok' | 'unknown_challenge' | 'unreadable_audio' | string;
  verdict: ChallengeVerdict;
  content_score: number;
  onset_s: number | null;
  passive_risk: number | null;
  heard?: string;
  expected?: string;
  roundtrip_latency_s?: number;
  reasons?: string[];
  detail?: string;
}

export interface SemanticMarker {
  family: string;
  description?: string;
  /** Not emitted by the backend, which sends the evidence spans themselves. */
  count?: number;
  evidence: string[];
}

export interface SemanticPatternAssessment {
  level: SemanticLevel;
  families: string[];
  markers: SemanticMarker[];
  rationale?: string[];
  caveat?: string;
}

/** One recognised Indian scam playbook, and what in the transcript fired it. */
export interface ScamFamilyMatch {
  family: string;
  label: string;
  explanation: string;
  level: SemanticLevel;
  evidence: string[];
  corroborating_axes: string[];
  /** True when a hook fired that has no ordinary use in a live call. */
  definitive: boolean;
}

/**
 * India-specific scam-script intelligence. This is request risk, on the same four-point
 * scale as the rest of S3 - never a voice-authenticity judgement and never a probability.
 */
export interface ScamPatternAssessment {
  level: SemanticLevel;
  matches: ScamFamilyMatch[];
  primary_family: string | null;
  pattern_label: string | null;
  axes: string[];
  rationale: string[];
  /** The transcript reads as discussing or warning about these scams, so the level is capped. */
  awareness_context: boolean;
  caveat?: string;
}

export interface SemanticLanguageModelAssessment {
  level: SemanticLevel;
  rationale: string;
  indicators: string[];
  available?: boolean;
  scam_family?: string | null;
  indian_scam_pattern?: boolean;
  pattern_label?: string;
}

export interface SemanticResponse {
  status: 'ok' | 'no_transcript' | 'unreadable_audio' | string;
  transcript: string;
  level: SemanticLevel;
  provenance: string;
  patterns?: SemanticPatternAssessment;
  scam_patterns?: ScamPatternAssessment;
  language_model?: SemanticLanguageModelAssessment;
  oob_eligible?: boolean;
  oob_reason?: string;
  detail?: string;
}

export interface CallRecordSummary {
  id: string;
  started_at: number;
  label?: string;
  duration_s?: number;
  windows?: number;
  speech_s?: number;
  peak_risk?: number;
  final_risk?: number;
  band?: RiskBand;
  declared_at_s?: number;
  challenge_verdict?: ChallengeVerdict;
  semantic_level?: SemanticLevel;
  oob_detail?: Record<string, unknown> | null;
  stores_transcript: boolean;
}

export interface CallListResponse {
  status: 'ok' | string;
  counts: Record<string, number>;
  calls: CallRecordSummary[];
  stores_transcripts: boolean;
}

export interface CallDetailReport extends CallRecordSummary {
  status: 'ok' | 'unknown_call' | string;
  challenge_detail?: {
    heard?: string;
    verdict?: ChallengeVerdict;
    reasons?: string[];
    content_score?: number;
    onset_s?: number | null;
    passive_risk?: number | null;
    [key: string]: unknown;
  } | null;
  semantic_detail?: {
    patterns?: SemanticPatternAssessment;
    scam_patterns?: ScamPatternAssessment;
    language_model?: SemanticLanguageModelAssessment;
    [key: string]: unknown;
  } | null;
  detail?: string;
}

export interface ToastItem {
  id: string;
  type: 'info' | 'success' | 'warn' | 'error';
  title?: string;
  message: string;
  duration?: number;
}

export type OOBChannel = 'sms' | 'whatsapp';
export type OOBStatus = 'DISPATCHED' | 'VERIFIED' | 'EXPIRED' | 'FAILED';

export interface OOBChallengeData {
  id: string;
  channel: OOBChannel;
  recipient_phone: string;
  masked_phone: string;
  call_id?: string | null;
  issued_at: number;
  expires_in_s: number;
  status: OOBStatus;
  gateway: 'simulated' | 'webhook' | 'twilio_verify' | 'twilio_sms' | string;
  delivery_id: string;
  is_live_carrier?: boolean;
  reason: string;
  message: string;
  token?: string;
}

export interface OOBDispatchResponse {
  status: 'ok' | 'error' | string;
  challenge: OOBChallengeData;
  demo_mode: boolean;
  gateway?: string;
  delivery_id?: string;
  is_live_carrier?: boolean;
}

export interface OOBVerifyResponse {
  status: 'ok' | 'failed' | string;
  verified: boolean;
  message: string;
  challenge?: OOBChallengeData | null;
}

export interface CybercrimeDossier {
  ncrp_schema_version: string;
  jurisdiction: string;
  incident_reference: string;
  session_id: string;
  recorded_timestamp_utc: string;
  dossier_generated_utc: string;
  reporting_organization: string;
  operator_id: string;
  legal_admissibility: string;
  incident_classification: {
    primary_category: string;
    indian_scam_playbook: string;
    playbook_family_code: string;
    assessed_threat_severity: string;
    coercion_pressure_axes: string[];
    coercion_explanation: string;
  };
  voice_biometrics_forensics: {
    model_architecture: string;
    calibration_reference: string;
    risk_band: string;
    peak_synthetic_probability: number;
    final_window_probability: number;
    speech_duration_seconds: number;
    total_call_duration_seconds: number;
    windows_analyzed: number;
    threshold_breach_timestamp_s?: number | null;
    vocoder_anomalies_detected: boolean;
  };
  redacted_linguistic_evidence: Array<{
    category: string;
    redacted_span: string;
  }>;
  defensive_interventions: {
    active_challenge_issued: boolean;
    active_challenge_verdict?: string | null;
    active_challenge_latency_s?: number | null;
    out_of_band_dispatched: boolean;
    out_of_band_channel?: string | null;
    out_of_band_status?: string | null;
    out_of_band_delivery_id?: string | null;
  };
  data_retention_certification: {
    raw_audio_persisted: boolean;
    verbatim_transcript_persisted: boolean;
    privacy_standard: string;
  };
  ai_legal_fir_brief?: AiLegalFirBrief;
  digital_integrity_seal: {
    hash_algorithm: string;
    checksum: string;
    attestation_statement: string;
  };
}

export interface StatutoryOffence {
  act: string;
  section: string;
  offence: string;
  applicability: string;
}

export interface AiLegalFirBrief {
  engine: string;
  generated_at: string;
  executive_synopsis: string;
  statutory_offences: StatutoryOffence[];
  modus_operandi: string;
  telemetry_evidence_summary: string;
  recommended_police_actions: string[];
}

export interface GroqBenchmarkResult {
  status: string;
  available?: boolean;
  latency_ms?: number | null;
  error?: string;
  models?: {
    asr: string;
    llm: string;
    fallback: string;
  };
  sample_response?: string;
}

export interface GroqStatusResponse {
  status: string;
  configured: boolean;
  available: boolean;
  masked_key?: string | null;
  models: {
    asr: string;
    llm: string;
  };
  benchmark: GroqBenchmarkResult;
}

export interface CybercrimeDossierResponse {
  status: 'ok' | string;
  dossier: CybercrimeDossier;
}
