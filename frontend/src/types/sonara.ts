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
}

export interface ChunkResult {
  index: number;
  end_s: number;
  speech_s: number;
  instant: number;
  smoothed: number;
  peak: number;
  band: RiskBand;
  declared_at: number | null;
}

export interface SessionSummary {
  windows: number;
  speech_s: number;
  peak: number;
  final: number;
  band: RiskBand;
  declared_at: number | null;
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
