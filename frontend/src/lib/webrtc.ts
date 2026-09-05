import { ChunkResult } from '../types/sonara';

export type CallStatusType =
  | 'idle'
  | 'requesting_permission'
  | 'connecting'
  | 'negotiating'
  | 'live'
  | 'peer_left'
  | 'failed'
  | 'error'
  | 'ended';

export interface CallStatus {
  type: CallStatusType;
  message: string;
  iceState?: RTCIceConnectionState;
  peerCount?: number;
  initiator?: boolean;
}

export interface WebRTCClientCallbacks {
  onStatusChange?: (status: CallStatus) => void;
  onRemoteStream?: (stream: MediaStream) => void;
  onChunk?: (chunk: ChunkResult) => void;
  onDurationTick?: (durationSeconds: number) => void;
  onError?: (err: Error | string) => void;
}

const OPUS_BPS = 48000;

/**
 * Pins Opus parameters on offer/answer SDP to ensure 48kHz wideband and usedtx=0.
 * Starved lines collapse real voice detection margin; pinning ensures high-fidelity input.
 */
export function pinOpus(sdp: string, bps: number = OPUS_BPS): string {
  const ours = ['maxaveragebitrate', 'stereo', 'useinbandfec', 'usedtx'];

  const opusPts = new Set<string>();
  const rtpmapMatches = sdp.matchAll(/a=rtpmap:(\d+) opus\/48000\/2/gi);
  for (const m of rtpmapMatches) {
    opusPts.add(m[1]);
  }
  if (opusPts.size === 0) {
    opusPts.add('111');
  }

  let result = sdp;
  for (const pt of opusPts) {
    const fmtpRegex = new RegExp(`a=fmtp:${pt} ([^\\r\\n]*)`, 'g');
    if (fmtpRegex.test(result)) {
      result = result.replace(
        new RegExp(`a=fmtp:${pt} ([^\\r\\n]*)`, 'g'),
        (_, params) => {
          const kept = params
            .split(';')
            .filter((kv: string) => kv.trim() !== '' && !ours.includes(kv.split('=')[0].trim()));
          kept.push(`maxaveragebitrate=${bps}`, 'stereo=0', 'useinbandfec=1', 'usedtx=0');
          return `a=fmtp:${pt} ${kept.join(';')}`;
        }
      );
    } else if (result.includes(`a=rtpmap:${pt}`)) {
      const rtpmapRegex = new RegExp(`(a=rtpmap:${pt} opus/48000/2[^\\r\\n]*)`, 'i');
      result = result.replace(
        rtpmapRegex,
        `$1\r\na=fmtp:${pt} maxaveragebitrate=${bps};stereo=0;useinbandfec=1;usedtx=0`
      );
    }
  }

  return result.replace(
    /a=fmtp:(\d+) ([^\r\n]*minptime[^\r\n]*)/g,
    (match, pt, params) => {
      if (opusPts.has(pt)) return match;
      const kept = params
        .split(';')
        .filter((kv: string) => !ours.includes(kv.split('=')[0].trim()));
      kept.push(`maxaveragebitrate=${bps}`, 'stereo=0', 'useinbandfec=1', 'usedtx=0');
      return `a=fmtp:${pt} ${kept.join(';')}`;
    }
  );
}

export class WebRTCCallClient {
  private pc: RTCPeerConnection | null = null;
  private sigWs: WebSocket | null = null;
  private scoreWs: WebSocket | null = null;
  private localStream: MediaStream | null = null;
  private remoteStream: MediaStream | null = null;
  private scoreAudioCtx: AudioContext | null = null;
  private scoreProcessor: ScriptProcessorNode | null = null;
  private timer: number | null = null;
  private startTime: number = 0;
  private callbacks: WebRTCClientCallbacks = {};
  private activeRoom: string = '';
  private isConnecting: boolean = false;
  private pendingCandidates: RTCIceCandidateInit[] = [];

  constructor(callbacks: WebRTCClientCallbacks) {
    this.callbacks = callbacks;
  }

  public get isLive(): boolean {
    return this.pc !== null && (this.pc.iceConnectionState === 'connected' || this.pc.iceConnectionState === 'completed');
  }

  public get currentRoom(): string {
    return this.activeRoom;
  }

  public get remoteAudioStream(): MediaStream | null {
    return this.remoteStream;
  }

  public async join(room: string): Promise<void> {
    const cleanRoom = (room || 'sonara').trim();
    this.activeRoom = cleanRoom;
    this.isConnecting = true;

    this.callbacks.onStatusChange?.({
      type: 'requesting_permission',
      message: 'Requesting microphone access...',
    });

    try {
      this.localStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
    } catch (err: unknown) {
      this.isConnecting = false;
      const msg = err instanceof Error ? err.message : 'Microphone permission blocked. Needs HTTPS or localhost.';
      this.callbacks.onStatusChange?.({
        type: 'error',
        message: 'Microphone blocked — needs HTTPS and microphone permission',
      });
      this.callbacks.onError?.(msg);
      throw new Error(msg);
    }

    this.callbacks.onStatusChange?.({
      type: 'connecting',
      message: 'Connecting to signalling room...',
    });

    this.pc = new RTCPeerConnection({
      iceServers: [
        { urls: 'stun:stun.l.google.com:19302' },
        { urls: 'stun:stun1.l.google.com:19302' },
        { urls: 'stun:stun2.l.google.com:19302' },
        { urls: 'stun:stun.cloudflare.com:3478' },
      ],
    });

    this.localStream.getTracks().forEach((track) => {
      if (this.pc && this.localStream) {
        this.pc.addTrack(track, this.localStream);
      }
    });

    this.pc.oniceconnectionstatechange = () => {
      if (!this.pc) return;
      const iceState = this.pc.iceConnectionState;

      if (iceState === 'failed') {
        this.callbacks.onStatusChange?.({
          type: 'failed',
          message: 'Peer-to-peer blocked — try using a personal hotspot instead of shared Wi-Fi',
          iceState,
        });
      } else if (iceState === 'connected' || iceState === 'completed') {
        this.callbacks.onStatusChange?.({
          type: 'live',
          message: 'Call live — peer connected',
          iceState,
        });
      } else if (iceState === 'disconnected') {
        this.callbacks.onStatusChange?.({
          type: 'connecting',
          message: 'Connection interrupted, reconnecting...',
          iceState,
        });
      } else {
        this.callbacks.onStatusChange?.({
          type: 'connecting',
          message: `ICE state: ${iceState}`,
          iceState,
        });
      }
    };

    this.pc.onicecandidate = (event) => {
      if (event.candidate && this.sigWs && this.sigWs.readyState === WebSocket.OPEN) {
        this.sigWs.send(JSON.stringify({ type: 'ice', candidate: event.candidate }));
      }
    };

    this.pc.ontrack = (event) => {
      const stream = event.streams[0];
      this.remoteStream = stream;
      this.callbacks.onRemoteStream?.(stream);
      this.callbacks.onStatusChange?.({
        type: 'live',
        message: 'Listening to remote party and scoring audio...',
      });
      this.startRemoteScoring(stream);
    };

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/rtc/${encodeURIComponent(cleanRoom)}`;

    this.sigWs = new WebSocket(wsUrl);

    this.sigWs.onmessage = async (event) => {
      try {
        const msg = JSON.parse(event.data);

        if (msg.type === 'full') {
          this.callbacks.onStatusChange?.({
            type: 'error',
            message: msg.detail || `Room "${cleanRoom}" already has two peers`,
          });
          this.hangup();
          return;
        }

        if (msg.type === 'joined' && msg.initiator) {
          await this.makeOffer();
        }

        if (msg.type === 'peer-joined') {
          this.callbacks.onStatusChange?.({
            type: 'negotiating',
            message: 'Peer joined, negotiating session...',
            peerCount: 2,
          });
        }

        if (msg.type === 'peer-left') {
          this.callbacks.onStatusChange?.({
            type: 'peer_left',
            message: 'The other party hung up',
            peerCount: 1,
          });
          this.stopRemoteScoring();
        }

        if (msg.type === 'offer') {
          if (!this.pc) return;
          await this.pc.setRemoteDescription(new RTCSessionDescription(msg.sdp));
          await this.drainPendingCandidates();
          const answer = await this.pc.createAnswer();
          answer.sdp = pinOpus(answer.sdp || '', OPUS_BPS);
          await this.pc.setLocalDescription(answer);
          if (this.sigWs && this.sigWs.readyState === WebSocket.OPEN) {
            this.sigWs.send(JSON.stringify({ type: 'answer', sdp: this.pc.localDescription }));
          }
        }

        if (msg.type === 'answer') {
          if (!this.pc) return;
          await this.pc.setRemoteDescription(new RTCSessionDescription(msg.sdp));
          await this.drainPendingCandidates();
        }

        if (msg.type === 'ice') {
          if (!this.pc || !msg.candidate) return;
          if (!this.pc.remoteDescription) {
            this.pendingCandidates.push(msg.candidate);
          } else {
            try {
              await this.pc.addIceCandidate(new RTCIceCandidate(msg.candidate));
            } catch {
              // Ignore duplicate/unmatched candidates
            }
          }
        }
      } catch (err) {
        console.error('Signalling parse error:', err);
      }
    };

    this.sigWs.onerror = () => {
      this.callbacks.onStatusChange?.({
        type: 'error',
        message: 'Signalling failed — check backend server connection',
      });
      this.callbacks.onError?.('Signalling WebSocket connection failed');
    };

    this.sigWs.onclose = () => {
      if (this.isConnecting) {
        this.callbacks.onStatusChange?.({
          type: 'ended',
          message: 'Signalling connection closed',
        });
      }
    };
  }

  private async drainPendingCandidates(): Promise<void> {
    if (!this.pc || !this.pc.remoteDescription) return;
    while (this.pendingCandidates.length > 0) {
      const cand = this.pendingCandidates.shift();
      if (cand) {
        try {
          await this.pc.addIceCandidate(new RTCIceCandidate(cand));
        } catch {
          // ignore candidate error
        }
      }
    }
  }

  private async makeOffer(): Promise<void> {
    if (!this.pc) return;
    try {
      const offer = await this.pc.createOffer();
      offer.sdp = pinOpus(offer.sdp || '', OPUS_BPS);
      await this.pc.setLocalDescription(offer);
      if (this.sigWs && this.sigWs.readyState === WebSocket.OPEN) {
        this.sigWs.send(JSON.stringify({ type: 'offer', sdp: this.pc.localDescription }));
      }
    } catch (err) {
      console.error('Failed to create offer:', err);
    }
  }

  private startRemoteScoring(stream: MediaStream): void {
    this.stopRemoteScoring();

    this.startTime = performance.now();
    const AudioContextClass = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.scoreAudioCtx = new AudioContextClass();
    const sampleRate = this.scoreAudioCtx.sampleRate;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/stream`;

    this.scoreWs = new WebSocket(wsUrl);
    this.scoreWs.binaryType = 'arraybuffer';

    this.scoreWs.onopen = () => {
      if (!this.scoreWs || !this.scoreAudioCtx || this.scoreWs.readyState !== WebSocket.OPEN) return;

      this.scoreWs.send(JSON.stringify({ type: 'config', sample_rate: sampleRate }));

      const src = this.scoreAudioCtx.createMediaStreamSource(stream);
      this.scoreProcessor = this.scoreAudioCtx.createScriptProcessor(4096, 1, 1);

      this.scoreProcessor.onaudioprocess = (ev) => {
        if (this.scoreWs && this.scoreWs.readyState === WebSocket.OPEN) {
          const channelData = ev.inputBuffer.getChannelData(0);
          const float32 = new Float32Array(channelData);
          this.scoreWs.send(float32.buffer);
        }
      };

      src.connect(this.scoreProcessor);
      const mute = this.scoreAudioCtx.createGain();
      mute.gain.value = 0;
      this.scoreProcessor.connect(mute);
      mute.connect(this.scoreAudioCtx.destination);
    };

    this.scoreWs.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.status === 'chunk') {
          this.callbacks.onChunk?.(data as ChunkResult);
        } else if (data.status === 'model_not_trained') {
          this.callbacks.onStatusChange?.({
            type: 'error',
            message: 'Model not trained or checkpoint missing on server',
          });
        }
      } catch (err) {
        console.error('Failed to parse scoring chunk:', err);
      }
    };

    this.timer = window.setInterval(() => {
      const elapsed = (performance.now() - this.startTime) / 1000;
      this.callbacks.onDurationTick?.(Math.floor(elapsed));
    }, 500);
  }

  private stopRemoteScoring(): void {
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }

    if (this.scoreProcessor) {
      this.scoreProcessor.disconnect();
      this.scoreProcessor = null;
    }

    if (this.scoreWs && this.scoreWs.readyState === WebSocket.OPEN) {
      try {
        this.scoreWs.send(JSON.stringify({ type: 'end' }));
      } catch {
        // ignore
      }
      this.scoreWs.close();
    }
    this.scoreWs = null;

    if (this.scoreAudioCtx) {
      this.scoreAudioCtx.close().catch(() => {});
      this.scoreAudioCtx = null;
    }
  }

  public hangup(): void {
    this.isConnecting = false;
    this.pendingCandidates = [];
    this.stopRemoteScoring();

    if (this.pc) {
      this.pc.close();
      this.pc = null;
    }

    if (this.sigWs) {
      this.sigWs.close();
      this.sigWs = null;
    }

    if (this.localStream) {
      this.localStream.getTracks().forEach((track) => track.stop());
      this.localStream = null;
    }

    this.remoteStream = null;

    this.callbacks.onStatusChange?.({
      type: 'idle',
      message: 'Call ended — disconnected',
      peerCount: 0,
    });
  }
}
