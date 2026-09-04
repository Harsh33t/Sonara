import { ChunkResult, SessionSummary } from '../types/kavach';

export interface StreamCallbacks {
  onReady?: (meta: Record<string, unknown>) => void;
  onChunk?: (chunk: ChunkResult) => void;
  onSummary?: (summary: SessionSummary) => void;
  onError?: (error: Error | string) => void;
  onClose?: () => void;
}

export class AudioStreamClient {
  private ws: WebSocket | null = null;
  private audioCtx: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private processor: ScriptProcessorNode | null = null;
  private callbacks: StreamCallbacks = {};
  private isStreaming = false;

  constructor(callbacks: StreamCallbacks) {
    this.callbacks = callbacks;
  }

  public get active(): boolean {
    return this.isStreaming;
  }

  public async start(): Promise<void> {
    if (this.isStreaming) return;

    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
    } catch (err: unknown) {
      const errorMsg = err instanceof Error ? err.message : 'Microphone permission denied';
      this.callbacks.onError?.(new Error(errorMsg));
      throw new Error(errorMsg);
    }

    const AudioContextClass = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.audioCtx = new AudioContextClass();
    const sampleRate = this.audioCtx.sampleRate;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/stream`;
    this.ws = new WebSocket(wsUrl);
    this.ws.binaryType = 'arraybuffer';

    this.ws.onopen = () => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: 'config', sample_rate: sampleRate }));
        this.attachAudioGraph();
      }
    };

    this.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.status === 'ready') {
          this.callbacks.onReady?.(data);
        } else if (data.status === 'chunk') {
          this.callbacks.onChunk?.(data as ChunkResult);
        } else if (data.status === 'summary') {
          this.callbacks.onSummary?.(data as SessionSummary);
        } else if (data.status === 'model_not_trained' || data.status === 'error') {
          this.callbacks.onError?.(data.detail || data.status);
        }
      } catch (err) {
        console.error('Failed to parse WebSocket message:', err);
      }
    };

    this.ws.onerror = () => {
      this.callbacks.onError?.(new Error('WebSocket connection encountered an error'));
    };

    this.ws.onclose = () => {
      this.stop();
      this.callbacks.onClose?.();
    };

    this.isStreaming = true;
  }

  private attachAudioGraph(): void {
    if (!this.audioCtx || !this.mediaStream) return;

    const source = this.audioCtx.createMediaStreamSource(this.mediaStream);
    this.processor = this.audioCtx.createScriptProcessor(4096, 1, 1);

    this.processor.onaudioprocess = (event) => {
      if (!this.isStreaming || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      const channelData = event.inputBuffer.getChannelData(0);
      const float32 = new Float32Array(channelData);
      this.ws.send(float32.buffer);
    };

    source.connect(this.processor);
    this.processor.connect(this.audioCtx.destination);
  }

  public stop(): void {
    if (!this.isStreaming && !this.ws && !this.audioCtx) return;

    this.isStreaming = false;

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: 'end' }));
      } catch {
        // ignore on close
      }
    }

    if (this.processor) {
      this.processor.disconnect();
      this.processor = null;
    }

    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
    }

    if (this.audioCtx) {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }

    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}
