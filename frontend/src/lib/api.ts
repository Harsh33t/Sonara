import {
  AnalyzeResponse,
  CallDetailReport,
  CallListResponse,
  ChallengeIssueResponse,
  ChallengeVerifyResponse,
  HealthResponse,
  SemanticResponse,
} from '../types/kavach';

export class ApiError extends Error {
  status?: number;
  code?: string;
  detail?: string;

  constructor(message: string, status?: number, code?: string, detail?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  try {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => null);

    if (!res.ok) {
      const detail = data?.detail || data?.status || res.statusText;
      throw new ApiError(detail || `Request failed with status ${res.status}`, res.status, data?.status, detail);
    }

    return data as T;
  } catch (err: unknown) {
    if (err instanceof ApiError) throw err;
    if (err instanceof Error) {
      throw new ApiError(err.message || 'Network connection failed');
    }
    throw new ApiError('An unexpected network error occurred');
  }
}

export const api = {
  async getHealth(): Promise<HealthResponse> {
    return request<HealthResponse>('/health');
  },

  async analyzeAudio(file: File): Promise<AnalyzeResponse> {
    const formData = new FormData();
    formData.append('file', file);
    return request<AnalyzeResponse>('/analyze', {
      method: 'POST',
      body: formData,
    });
  },

  async getCalls(limit: number = 50): Promise<CallListResponse> {
    return request<CallListResponse>(`/calls?limit=${encodeURIComponent(limit)}`);
  },

  async getCallReport(callId: string): Promise<CallDetailReport> {
    return request<CallDetailReport>(`/call/${encodeURIComponent(callId)}/report`);
  },

  async issueChallenge(kind: string = 'digits', length: number = 5): Promise<ChallengeIssueResponse> {
    return request<ChallengeIssueResponse>(`/challenge?kind=${encodeURIComponent(kind)}&length=${encodeURIComponent(length)}`, {
      method: 'POST',
    });
  },

  async verifyChallenge(challengeId: string, audioBlob: Blob): Promise<ChallengeVerifyResponse> {
    const formData = new FormData();
    formData.append('challenge_id', challengeId);
    formData.append('file', audioBlob, 'response.wav');
    return request<ChallengeVerifyResponse>('/challenge/verify', {
      method: 'POST',
      body: formData,
    });
  },

  async analyzeSemantic(transcript: string, file?: File): Promise<SemanticResponse> {
    const formData = new FormData();
    formData.append('transcript', transcript);
    if (file) {
      formData.append('file', file);
    }
    return request<SemanticResponse>('/semantic', {
      method: 'POST',
      body: formData,
    });
  },

  async getNetworkAddresses(): Promise<{ status: string; addresses: string[] }> {
    return request<{ status: string; addresses: string[] }>('/net');
  },
};
