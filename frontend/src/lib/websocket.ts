import { ChunkResult, SessionSummary } from '../types/sonara';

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
  private analyser: AnalyserNode | null = null;
  private isStreaming = false;
  private isStopping = false;

  constructor(callbacks: StreamCallbacks) {
    this.callbacks = callbacks;
  }

  public get active(): boolean {
    return this.isStreaming;
  }

  public getAnalyser(): AnalyserNode | null {
    return this.analyser;
  }

  public async start(): Promise<void> {
    if (this.isStreaming) return;
    this.isStopping = false;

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
      if (this.isStopping) return;
      this.callbacks.onError?.(new Error('WebSocket connection encountered an error'));
    };

    this.ws.onclose = () => {
      if (this.isStopping) return;
      this.stop();
      this.callbacks.onClose?.();
    };

    this.isStreaming = true;
  }

  private attachAudioGraph(): void {
    if (!this.audioCtx || !this.mediaStream) return;

    const source = this.audioCtx.createMediaStreamSource(this.mediaStream);
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = 128;
    this.analyser.smoothingTimeConstant = 0.75;
    source.connect(this.analyser);

    this.processor = this.audioCtx.createScriptProcessor(4096, 1, 1);

    this.processor.onaudioprocess = (event) => {
      if (!this.isStreaming || this.isStopping || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      const channelData = event.inputBuffer.getChannelData(0);
      const float32 = new Float32Array(channelData);
      this.ws.send(float32.buffer);
    };

    source.connect(this.processor);
    const mute = this.audioCtx.createGain();
    mute.gain.value = 0;
    this.processor.connect(mute);
    mute.connect(this.audioCtx.destination);
  }

  public stop(): void {
    if (this.isStopping && !this.isStreaming && !this.ws) return;

    this.isStopping = true;
    this.isStreaming = false;

    if (this.analyser) {
      try {
        this.analyser.disconnect();
      } catch {}
      this.analyser = null;
    }

    if (this.processor) {
      try {
        this.processor.disconnect();
      } catch {}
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
      const socket = this.ws;
      this.ws = null;

      // Unbind handlers so closing doesn't trigger spurious onError
      socket.onerror = null;
      socket.onclose = null;
      socket.onmessage = null;

      if (socket.readyState === WebSocket.OPEN) {
        try {
          socket.send(JSON.stringify({ type: 'end' }));
        } catch {
          // ignore on close
        }
      }

      try {
        socket.close();
      } catch {}
    }
  }
}
