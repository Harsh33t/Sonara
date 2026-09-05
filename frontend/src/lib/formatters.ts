import { ChallengeVerdict, RiskBand, SemanticLevel } from '../types/sonara';

export function formatProbability(val: number | null | undefined): string {
  if (val === null || val === undefined || isNaN(val)) return '—';
  if (val === 0) return '0.0%';
  if (val > 0 && val < 0.001) return '< 0.1%';
  return (val * 100).toFixed(1) + '%';
}

export function formatScore3(val: number | null | undefined): string {
  if (val === null || val === undefined || isNaN(val)) return '—';
  return val.toFixed(3);
}

export function formatSeconds(s: number | null | undefined): string {
  if (s === null || s === undefined || isNaN(s)) return '—';
  return `${s.toFixed(1)}s`;
}

export function formatTimestamp(unixSeconds: number | null | undefined): string {
  if (!unixSeconds) return '—';
  const date = new Date(unixSeconds * 1000);
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export function formatDate(unixSeconds: number | null | undefined): string {
  if (!unixSeconds) return '—';
  const date = new Date(unixSeconds * 1000);
  return date.toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' });
}

export function getBandBadgeClasses(band?: RiskBand | string | null): {
  bg: string;
  text: string;
  border: string;
  dot: string;
  label: string;
} {
  switch (band) {
    case 'NO ACTION':
      return {
        bg: 'bg-success-green/10',
        text: 'text-success-green',
        border: 'border-success-green/30',
        dot: 'bg-success-green',
        label: 'No action recommended',
      };
    case 'ELEVATED':
      return {
        bg: 'bg-amber-caution/10',
        text: 'text-amber-caution',
        border: 'border-amber-caution/30',
        dot: 'bg-amber-caution',
        label: 'Elevated risk',
      };
    case 'RECOMMEND VERIFICATION':
      return {
        bg: 'bg-coral-urgent/10',
        text: 'text-coral-urgent',
        border: 'border-coral-urgent/30',
        dot: 'bg-coral-urgent',
        label: 'Verification recommended',
      };
    default:
      return {
        bg: 'bg-white/5',
        text: 'text-text-muted',
        border: 'border-white/10',
        dot: 'bg-text-muted',
        label: 'Unscored',
      };
  }
}

export function getChallengeVerdictClasses(verdict?: ChallengeVerdict | string | null): {
  bg: string;
  text: string;
  border: string;
  label: string;
} {
  switch (verdict) {
    case 'PASSED':
      return {
        bg: 'bg-success-green/10',
        text: 'text-success-green',
        border: 'border-success-green/30',
        label: 'Challenge passed',
      };
    case 'SUSPICIOUS':
      return {
        bg: 'bg-amber-caution/10',
        text: 'text-amber-caution',
        border: 'border-amber-caution/30',
        label: 'Suspicious timing',
      };
    case 'FAILED':
      return {
        bg: 'bg-coral-urgent/10',
        text: 'text-coral-urgent',
        border: 'border-coral-urgent/30',
        label: 'Challenge failed',
      };
    default:
      return {
        bg: 'bg-white/5',
        text: 'text-text-muted',
        border: 'border-white/10',
        label: 'No challenge',
      };
  }
}

export function getSemanticLevelClasses(level?: SemanticLevel | string | null): {
  bg: string;
  text: string;
  border: string;
  label: string;
} {
  switch (level) {
    case 'none':
      return {
        bg: 'bg-success-green/10',
        text: 'text-success-green',
        border: 'border-success-green/30',
        label: 'Low request risk',
      };
    case 'notable':
    case 'elevated':
      return {
        bg: 'bg-amber-caution/10',
        text: 'text-amber-caution',
        border: 'border-amber-caution/30',
        label: 'Elevated request risk',
      };
    case 'high':
      return {
        bg: 'bg-coral-urgent/10',
        text: 'text-coral-urgent',
        border: 'border-coral-urgent/30',
        label: 'High request risk',
      };
    default:
      return {
        bg: 'bg-white/5',
        text: 'text-text-muted',
        border: 'border-white/10',
        label: 'Not analysed',
      };
  }
}
