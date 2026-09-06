import { ChunkResult, SemanticResponse, SessionSummary } from '../types/sonara';

export interface StreamCallbacks {
  onReady?: (meta: Record<string, unknown>) => void;
  onChunk?: (chunk: ChunkResult) => void;
  onSummary?: (summary: SessionSummary) => void;
  /** Fired when the end-of-stream ASR + India scam analysis completes (Option A). */
  onSemantic?: (result: SemanticResponse) => void;
  onError?: (error: Error | string) => void;
  onClose?: () => void;
}

export class AudioStreamClient {
  private ws: WebSocket | null = null;
  private audioCtx: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private muteNode: GainNode | null = null;
  private processor: ScriptProcessorNode | null = null;
  private callbacks: StreamCallbacks = {};
  private analyser: AnalyserNode | null = null;
  private isStreaming = false;
  private isStopping = false;

  // Option B: secondary MediaRecorder on the same stream for periodic WAV blobs.
  private periodicRecorder: MediaRecorder | null = null;
  private periodicChunks: BlobPart[] = [];

  constructor(callbacks: StreamCallbacks) {
    this.callbacks = callbacks;
  }

  public get active(): boolean {
    return this.isStreaming;
  }

  public getAnalyser(): AnalyserNode | null {
    return this.analyser;
  }

  /**
   * Capture the last N seconds of audio as a Blob for periodic semantic scoring.
   * Restarts the internal MediaRecorder so the next call captures the next slice.
   * Returns null if no data is available or if recording is not active.
   */
  public capturePeriodicBlob(): Promise<Blob | null> {
    return new Promise((resolve) => {
      if (!this.periodicRecorder || this.periodicRecorder.state === 'inactive') {
        resolve(null);
        return;
      }
      const chunks = this.periodicChunks.splice(0); // take accumulated chunks
      if (chunks.length === 0) {
        resolve(null);
        return;
      }
      resolve(new Blob(chunks, { type: this.periodicRecorder.mimeType || 'audio/webm' }));
    });
  }

  public async start(): Promise<void> {
    if (this.isStreaming) return;
    this.isStopping = false;

    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
    } catch (err: unknown) {
      const errorMsg = err instanceof Error ? err.message : 'Microphone permission denied';
      this.callbacks.onError?.(new Error(errorMsg));
      throw new Error(errorMsg);
    }

    const AudioContextClass = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    try {
      this.audioCtx = new AudioContextClass({ sampleRate: 16000 });
    } catch {
      this.audioCtx = new AudioContextClass();
    }
    if (this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }
    this.audioCtx.onstatechange = () => {
      if (this.audioCtx?.state === 'suspended' && this.isStreaming && !this.isStopping) {
        this.audioCtx.resume().catch(() => {});
      }
    };
    const sampleRate = this.audioCtx.sampleRate;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/stream`;
    this.ws = new WebSocket(wsUrl);
    this.ws.binaryType = 'arraybuffer';

    this.ws.onopen = () => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: 'config', sample_rate: sampleRate }));
        this.attachAudioGraph();
        this.startPeriodicRecorder();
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
        } else if (data.status === 'semantic') {
          // Option A: end-of-stream India scam analysis result
          this.callbacks.onSemantic?.(data as SemanticResponse);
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
    if (this.audioCtx.state === 'suspended') {
      this.audioCtx.resume().catch(() => {});
    }

    this.sourceNode = this.audioCtx.createMediaStreamSource(this.mediaStream);
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = 128;
    this.analyser.smoothingTimeConstant = 0.75;
    this.sourceNode.connect(this.analyser);

    this.processor = this.audioCtx.createScriptProcessor(4096, 1, 1);

    this.processor.onaudioprocess = (event) => {
      if (!this.isStreaming || this.isStopping || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      const channelData = event.inputBuffer.getChannelData(0);
      const float32 = new Float32Array(channelData);
      this.ws.send(float32.buffer);
    };

    this.sourceNode.connect(this.processor);
    this.muteNode = this.audioCtx.createGain();
    this.muteNode.gain.value = 0;
    this.processor.connect(this.muteNode);
    this.muteNode.connect(this.audioCtx.destination);
  }

  /** Start a secondary MediaRecorder on the same stream for periodic blob capture (Option B). */
  private startPeriodicRecorder(): void {
    if (!this.mediaStream) return;

    // Pick the best supported format for audio-only recording
    const mimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', ''].find(
      (m) => !m || MediaRecorder.isTypeSupported(m)
    ) ?? '';

    try {
      this.periodicRecorder = new MediaRecorder(this.mediaStream, mimeType ? { mimeType } : {});
      this.periodicChunks = [];
      this.periodicRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) this.periodicChunks.push(e.data);
      };
      this.periodicRecorder.start(1000); // collect a datachunk every second
    } catch {
      // MediaRecorder is best-effort for Option B; acoustic streaming continues unaffected
      this.periodicRecorder = null;
    }
  }

  public stop(): void {
    if (this.isStopping && !this.isStreaming && !this.ws) return;

    this.isStopping = true;
    this.isStreaming = false;

    // Stop the periodic recorder for Option B
    if (this.periodicRecorder && this.periodicRecorder.state !== 'inactive') {
      try {
        this.periodicRecorder.stop();
      } catch {}
      this.periodicRecorder = null;
      this.periodicChunks = [];
    }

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

    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {}
      this.sourceNode = null;
    }

    if (this.muteNode) {
      try {
        this.muteNode.disconnect();
      } catch {}
      this.muteNode = null;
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

      // Send "end" BEFORE unbinding onmessage so the server's semantic response
      // (Option A) can still be delivered to the page via the existing handler.
      if (socket.readyState === WebSocket.OPEN) {
        try {
          socket.send(JSON.stringify({ type: 'end' }));
        } catch {
          // ignore on close
        }
      }

      let closeTimeout: number | undefined;

      const closeSocket = () => {
        if (closeTimeout) clearTimeout(closeTimeout);
        socket.onerror = null;
        socket.onclose = null;
        socket.onmessage = null;
        try {
          socket.close();
        } catch {}
      };

      // Ensure that when the semantic message arrives, we process it and then close cleanly
      const origOnMessage = socket.onmessage;
      socket.onmessage = (event) => {
        origOnMessage?.call(socket, event);
        try {
          const parsed = JSON.parse(event.data);
          if (parsed.status === 'semantic') {
            setTimeout(closeSocket, 400);
          }
        } catch {}
      };

      // If the socket closes naturally (server sends close frame after semantic), clean up.
      const origOnClose = socket.onclose;
      socket.onclose = (ev) => {
        origOnClose?.call(socket, ev);
        closeSocket();
      };

      // Fallback: close after 10 s in case ASR takes time on a long call.
      closeTimeout = window.setTimeout(closeSocket, 10000);
    }
  }
}
