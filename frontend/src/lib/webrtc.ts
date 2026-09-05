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

export interface LineQuality {
  bitrateKbps: number;
  /** False once the link is too starved for the acoustic score to mean anything. */
  reliable: boolean;
}

export interface WebRTCClientCallbacks {
  onStatusChange?: (status: CallStatus) => void;
  onRemoteStream?: (stream: MediaStream) => void;
  onChunk?: (chunk: ChunkResult) => void;
  onDurationTick?: (durationSeconds: number) => void;
  onLineQuality?: (quality: LineQuality) => void;
  onError?: (err: Error | string) => void;
}

/**
 * Received-bitrate floor, in kbps, below which the acoustic score is not reportable.
 *
 * Opus below roughly 20 kbps runs in SILK, which codes speech parametrically - it fits a
 * vocal-tract model rather than the waveform. The output therefore carries the same family
 * of artifact that synthesis leaves behind, and the detector cannot tell the two apart
 * because in a real sense they are the same thing. Measured on a genuine human clip:
 * 0.653 uncompressed, 0.652 through Opus at 24 kbps, 0.966 at 12 kbps.
 *
 * 24 is the last rate measured clean, so the floor sits just under it. Above this the
 * score is scored; below it the honest output is "cannot tell", not a number.
 */
const MIN_RELIABLE_KBPS = 20;

const OPUS_BPS = 48000;

/**
 * Pins Opus parameters on offer/answer SDP to ensure 48kHz wideband and usedtx=0.
 * Starved lines collapse real voice detection margin; pinning ensures high-fidelity input.
 */
export function pinOpus(sdp: string, bps: number = OPUS_BPS): string {
  // `cbr=1` and the capture-rate hints matter as much as the bitrate itself.
  //
  // maxaveragebitrate is a CEILING. Under congestion WebRTC's bandwidth estimator walks
  // the encoder down anyway, and below roughly 20 kbps Opus hands the signal to SILK -
  // a parametric speech codec that models the vocal tract. That is a vocoder in all but
  // name, so a genuine caller on a starved line arrives carrying exactly the class of
  // artifact this detector was trained to call synthetic. Measured on In-the-Wild clip
  // 82, a real human: 0.653 uncompressed, 0.652 at Opus 24 kbps, and 0.966 at 12 kbps -
  // over the 0.90 floor, so the system accuses a real person because their wifi dipped.
  //
  // cbr=1 stops the encoder trading bitrate for congestion headroom, and the capture and
  // playback rate hints keep it in fullband mode rather than letting it drop to
  // narrowband. Neither is a guarantee - a sufficiently bad link still degrades, which is
  // what the receive-side bitrate guard in startRemoteScoring is for - but together they
  // remove the common case.
  const ours = [
    'maxaveragebitrate',
    'stereo',
    'useinbandfec',
    'usedtx',
    'cbr',
    'maxplaybackrate',
    'sprop-maxcapturerate',
  ];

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
          kept.push(`maxaveragebitrate=${bps}`, 'stereo=0', 'useinbandfec=1', 'usedtx=0', 'cbr=1', 'maxplaybackrate=48000', 'sprop-maxcapturerate=48000');
          return `a=fmtp:${pt} ${kept.join(';')}`;
        }
      );
    } else if (result.includes(`a=rtpmap:${pt}`)) {
      const rtpmapRegex = new RegExp(`(a=rtpmap:${pt} opus/48000/2[^\\r\\n]*)`, 'i');
      result = result.replace(
        rtpmapRegex,
        `$1\r\na=fmtp:${pt} maxaveragebitrate=${bps};stereo=0;useinbandfec=1;usedtx=0;cbr=1;maxplaybackrate=48000;sprop-maxcapturerate=48000`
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
      kept.push(`maxaveragebitrate=${bps}`, 'stereo=0', 'useinbandfec=1', 'usedtx=0', 'cbr=1', 'maxplaybackrate=48000', 'sprop-maxcapturerate=48000');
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
  private statsTimer: number | null = null;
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

  /**
   * Watch what the link actually delivers, not what the SDP asked for.
   *
   * pinOpus states a ceiling and a cbr preference; neither binds a congested network.
   * getStats reports the bytes that genuinely arrived, which is the only number that says
   * whether the audio the model just scored was in the distribution it was trained on.
   */
  private startLineQualityMonitor(): void {
    this.stopLineQualityMonitor();
    let lastBytes = 0;
    let lastAt = performance.now();

    this.statsTimer = window.setInterval(async () => {
      if (!this.pc) return;
      try {
        const stats = await this.pc.getStats();
        stats.forEach((report) => {
          if (report.type !== 'inbound-rtp' || report.kind !== 'audio') return;
          const bytes = report.bytesReceived ?? 0;
          const now = performance.now();
          const seconds = (now - lastAt) / 1000;
          if (lastBytes > 0 && seconds > 0) {
            const kbps = ((bytes - lastBytes) * 8) / seconds / 1000;
            this.callbacks.onLineQuality?.({
              bitrateKbps: Math.round(kbps),
              reliable: kbps >= MIN_RELIABLE_KBPS,
            });
          }
          lastBytes = bytes;
          lastAt = now;
        });
      } catch {
        // A failed stats poll is not worth interrupting a live call over.
      }
    }, 2000);
  }

  private stopLineQualityMonitor(): void {
    if (this.statsTimer !== null) {
      window.clearInterval(this.statsTimer);
      this.statsTimer = null;
    }
  }

  private startRemoteScoring(stream: MediaStream): void {
    this.stopRemoteScoring();
    this.startLineQualityMonitor();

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
    this.stopLineQualityMonitor();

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
