import { ChunkResult, SemanticResponse } from '../types/sonara';

export type CallStatusType =
  | 'idle'
  | 'requesting_permission'
  | 'connecting'
  | 'waiting'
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
  /** Fired when the end-of-call Whisper ASR + India scam analysis completes. */
  onSemantic?: (result: SemanticResponse) => void;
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

/**
 * How long a negotiation may sit unconnected before it is restarted rather than waited on.
 *
 * A candidate pair that has not completed in this long is not slow, it is wrong - the
 * usual cause is a candidate that went missing while a socket was still opening, and no
 * amount of further waiting produces one. Restarting ICE regathers from scratch, which
 * costs a second; waiting costs the rest of the call.
 */
const ICE_RESTART_AFTER_MS = 8000;

/** When to stop calling it "connecting" and say plainly that it is not going to connect. */
const CONNECT_GIVE_UP_MS = 20000;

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
  private restartTimer: number | null = null;
  private giveUpTimer: number | null = null;
  private startTime: number = 0;
  private callbacks: WebRTCClientCallbacks = {};
  private activeRoom: string = '';
  private isConnecting: boolean = false;
  private pendingCandidates: RTCIceCandidateInit[] = [];
  /** Signalling produced before the socket finished opening, replayed in order once it has. */
  private outbox: string[] = [];
  /** Resolves when the microphone tracks are on the peer connection. Only media waits on it. */
  private micReady: Promise<void> | null = null;
  private isInitiator: boolean = false;
  private hasRestarted: boolean = false;
  private periodicRecorder: MediaRecorder | null = null;
  private periodicChunks: BlobPart[] = [];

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

  /**
   * Capture the last N seconds of remote caller audio as a Blob for periodic semantic scoring (Option B).
   * Restarts collection so the next call captures the subsequent slice.
   */
  public capturePeriodicBlob(): Promise<Blob | null> {
    return new Promise((resolve) => {
      if (!this.periodicRecorder || this.periodicRecorder.state === 'inactive') {
        resolve(null);
        return;
      }
      const chunks = this.periodicChunks.splice(0);
      if (chunks.length === 0) {
        resolve(null);
        return;
      }
      resolve(new Blob(chunks, { type: this.periodicRecorder.mimeType || 'audio/webm' }));
    });
  }

  public async join(room: string): Promise<void> {
    // A retry must not leave the previous attempt's socket sitting in the room. The
    // server counts it, and two of those make the room permanently full.
    this.teardown();

    const cleanRoom = (room || 'sonara').trim();
    this.activeRoom = cleanRoom;
    this.pc = this.createPeerConnection();

    // Initialize AudioContext inside user gesture so the browser doesn't keep it suspended
    const AudioContextClass = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    try {
      if (!this.scoreAudioCtx || this.scoreAudioCtx.state === 'closed') {
        try {
          this.scoreAudioCtx = new AudioContextClass({ sampleRate: 16000 });
        } catch {
          this.scoreAudioCtx = new AudioContextClass();
        }
      }
      if (this.scoreAudioCtx.state === 'suspended') {
        void this.scoreAudioCtx.resume();
      }
    } catch {
      // best-effort
    }

    // The room and the microphone are opened together, deliberately.
    //
    // Serialising them puts the entire permission dialog on the critical path: until
    // somebody reads a browser prompt and clicks Allow, this peer is not in the room at
    // all, so the second device connects to an empty room and both screens sit on
    // "connecting". Signalling needs no microphone - only the offer and the answer do,
    // and those await `micReady` below. So the room is hosted in milliseconds and the
    // microphone catches up on its own time.
    this.micReady = this.openMicrophone();
    this.openSignalling(cleanRoom);

    this.callbacks.onStatusChange?.({
      type: 'requesting_permission',
      message: 'Opening room and requesting microphone...',
    });

    await this.micReady;
  }

  private async openMicrophone(): Promise<void> {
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
      this.teardown();
      throw new Error(msg);
    }

    this.attachLocalTracks();
  }

  private attachLocalTracks(): void {
    if (!this.pc || !this.localStream) return;
    const attached = new Set(this.pc.getSenders().map((s) => s.track));
    for (const track of this.localStream.getTracks()) {
      if (!attached.has(track)) {
        this.pc.addTrack(track, this.localStream);
      }
    }
  }

  private createPeerConnection(): RTCPeerConnection {
    const pc = new RTCPeerConnection({
      // Two reachable STUN servers resolve a NAT mapping exactly as well as five do. A
      // list of five is five transactions that must all be answered or time out before
      // gathering completes, and on a network that silently drops STUN - university
      // wifi, most corporate networks - that timeout is the connect delay.
      iceServers: [
        { urls: 'stun:stun.l.google.com:19302' },
        { urls: 'stun:stun.cloudflare.com:3478' },
      ],
      // Start gathering when the connection is built rather than at setLocalDescription,
      // so the reflexive addresses are usually already in hand by the time there is an
      // offer to put them in.
      iceCandidatePoolSize: 2,
      // One transport for everything: fewer candidates to gather, fewer pairs to check.
      bundlePolicy: 'max-bundle',
      rtcpMuxPolicy: 'require',
    });

    pc.oniceconnectionstatechange = () => {
      if (!this.pc || this.pc !== pc) return;
      const iceState = pc.iceConnectionState;

      if (iceState === 'failed') {
        this.attemptIceRestart('link failed');
      } else if (iceState === 'connected' || iceState === 'completed') {
        this.clearConnectTimers();
        this.hasRestarted = false;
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
          message: `Negotiating media path (${iceState})...`,
          iceState,
        });
      }
    };

    pc.onicecandidate = (event) => {
      if (event.candidate) {
        this.sendSignal({ type: 'ice', candidate: event.candidate });
      }
    };

    pc.ontrack = (event) => {
      const stream = (event.streams && event.streams[0]) ? event.streams[0] : new MediaStream([event.track]);
      this.remoteStream = stream;
      this.callbacks.onRemoteStream?.(stream);
      this.callbacks.onStatusChange?.({
        type: 'live',
        message: 'Listening to remote party and scoring audio...',
      });
      this.startRemoteScoring(stream);
    };

    return pc;
  }

  /**
   * Send signalling, or hold it until there is a socket to send it on.
   *
   * Dropping an ICE candidate because the socket opened a few milliseconds later strands
   * the connection on whichever pairs did get across. That usually still works on a LAN
   * and fails everywhere else, which is the worst possible way for a bug to behave.
   */
  private sendSignal(payload: unknown): void {
    const text = JSON.stringify(payload);
    if (this.sigWs && this.sigWs.readyState === WebSocket.OPEN) {
      this.sigWs.send(text);
      return;
    }
    if (this.sigWs && this.sigWs.readyState === WebSocket.CONNECTING) {
      this.outbox.push(text);
    }
  }

  private openSignalling(room: string): void {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/rtc/${encodeURIComponent(room)}`;
    const ws = new WebSocket(wsUrl);
    this.sigWs = ws;

    ws.onopen = () => {
      const queued = this.outbox;
      this.outbox = [];
      for (const text of queued) {
        ws.send(text);
      }
    };

    ws.onmessage = (event) => {
      void this.handleSignal(event.data, room);
    };

    ws.onerror = () => {
      if (!this.isConnecting) return;
      this.callbacks.onStatusChange?.({
        type: 'error',
        message: 'Signalling failed — the Sonara server is not reachable from this page',
      });
      this.callbacks.onError?.('Signalling WebSocket connection failed');
    };

    ws.onclose = () => {
      if (!this.isConnecting) return;
      this.callbacks.onStatusChange?.(
        this.isLive
          ? { type: 'ended', message: 'Signalling connection closed' }
          : { type: 'error', message: 'Signalling closed before the call connected — check the server' }
      );
    };
  }

  private async handleSignal(raw: string, room: string): Promise<void> {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(raw);
    } catch (err) {
      console.error('Signalling parse error:', err);
      return;
    }

    switch (msg.type) {
      case 'full':
      case 'error': {
        // Reported, then torn down quietly. Calling the public hangup here would
        // immediately overwrite this message with "call ended", which is how the room
        // being full used to look identical to hanging up.
        this.callbacks.onStatusChange?.({
          type: 'error',
          message: (msg.detail as string) || `Room "${room}" is not available`,
        });
        this.teardown();
        return;
      }

      case 'joined': {
        if (msg.initiator) {
          this.isInitiator = true;
          await this.makeOffer();
        } else {
          // The room exists and this peer is in it. Saying so is the difference between
          // a host who knows to share the link and a host who thinks it is still loading.
          this.callbacks.onStatusChange?.({
            type: 'waiting',
            message: `Room "${room}" is live — waiting for the other device to join`,
            peerCount: 1,
          });
        }
        return;
      }

      case 'peer-joined': {
        this.callbacks.onStatusChange?.({
          type: 'negotiating',
          message: 'Peer joined, negotiating session...',
          peerCount: 2,
        });
        this.armConnectTimers();
        return;
      }

      case 'peer-left': {
        this.callbacks.onStatusChange?.({
          type: 'peer_left',
          message: `The other party hung up — room "${room}" is open again`,
          peerCount: 1,
        });
        // A used peer connection cannot cleanly take a fresh offer from a different
        // device, so the next caller gets a new one. The room and the microphone stay.
        this.resetPeerConnection();
        return;
      }

      case 'restart': {
        // The answering side cannot regather on its own; it asks the offerer to.
        if (this.isInitiator) {
          this.hasRestarted = false;
          this.attemptIceRestart('peer asked to retry');
        }
        return;
      }

      case 'offer': {
        if (!this.pc) return;
        await this.micReady?.catch(() => undefined);
        if (!this.pc) return;
        await this.pc.setRemoteDescription(new RTCSessionDescription(msg.sdp as RTCSessionDescriptionInit));
        await this.drainPendingCandidates();
        const answer = await this.pc.createAnswer();
        answer.sdp = pinOpus(answer.sdp || '', OPUS_BPS);
        await this.pc.setLocalDescription(answer);
        this.sendSignal({ type: 'answer', sdp: this.pc.localDescription });
        this.armConnectTimers();
        return;
      }

      case 'answer': {
        if (!this.pc) return;
        await this.pc.setRemoteDescription(new RTCSessionDescription(msg.sdp as RTCSessionDescriptionInit));
        await this.drainPendingCandidates();
        return;
      }

      case 'ice': {
        if (!this.pc || !msg.candidate) return;
        const candidate = msg.candidate as RTCIceCandidateInit;
        if (!this.pc.remoteDescription) {
          this.pendingCandidates.push(candidate);
        } else {
          try {
            await this.pc.addIceCandidate(new RTCIceCandidate(candidate));
          } catch {
            // Ignore duplicate/unmatched candidates
          }
        }
        return;
      }
    }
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

  private async makeOffer(options: RTCOfferOptions = {}): Promise<void> {
    if (!this.pc) return;
    try {
      // The offer must carry the microphone track, so this is where the permission
      // dialog is finally waited on - after the room was already joined, not before.
      await this.micReady?.catch(() => undefined);
      if (!this.pc || !this.localStream) return;

      const offer = await this.pc.createOffer(options);
      offer.sdp = pinOpus(offer.sdp || '', OPUS_BPS);
      await this.pc.setLocalDescription(offer);
      this.sendSignal({ type: 'offer', sdp: this.pc.localDescription });
      this.armConnectTimers();
    } catch (err) {
      console.error('Failed to create offer:', err);
    }
  }

  /**
   * A stalled negotiation is regathered once, then called what it is.
   *
   * Silence is the failure mode worth designing against here: without this the page says
   * "connecting" for as long as anyone is willing to look at it, whether the answer
   * arrives in two seconds or never.
   */
  private armConnectTimers(): void {
    this.clearConnectTimers();
    this.restartTimer = window.setTimeout(() => {
      this.attemptIceRestart('negotiation stalled');
    }, ICE_RESTART_AFTER_MS);
    this.giveUpTimer = window.setTimeout(() => {
      if (this.isLive || !this.isConnecting) return;
      this.callbacks.onStatusChange?.({
        type: 'failed',
        message: 'Could not connect — put both devices on the same Wi-Fi, or share a personal hotspot',
        iceState: this.pc?.iceConnectionState,
      });
    }, CONNECT_GIVE_UP_MS);
  }

  private clearConnectTimers(): void {
    if (this.restartTimer !== null) {
      window.clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
    if (this.giveUpTimer !== null) {
      window.clearTimeout(this.giveUpTimer);
      this.giveUpTimer = null;
    }
  }

  private attemptIceRestart(reason: string): void {
    if (!this.pc || this.isLive || this.hasRestarted || !this.isConnecting) return;

    // Only a settled connection can be restarted. Mid-negotiation - an offer sent and no
    // answer back yet - a restart offer is built against transceivers the other side has
    // not agreed to, and Chromium rejects it outright: "the order of m-lines in
    // subsequent offer doesn't match". That leaves the call with a failed restart on top
    // of a negotiation that was merely slow, which is strictly worse than waiting. So
    // when it is not stable, give it the same window again instead.
    if (this.pc.signalingState !== 'stable' || !this.pc.remoteDescription) {
      this.restartTimer = window.setTimeout(() => {
        this.attemptIceRestart(reason);
      }, ICE_RESTART_AFTER_MS);
      return;
    }

    this.hasRestarted = true;

    this.callbacks.onStatusChange?.({
      type: 'connecting',
      message: `Retrying connection (${reason})...`,
      iceState: this.pc.iceConnectionState,
    });

    if (this.isInitiator) {
      this.pc.restartIce?.();
      void this.makeOffer({ iceRestart: true });
    } else {
      this.sendSignal({ type: 'restart' });
    }
  }

  private resetPeerConnection(): void {
    this.stopRemoteScoring();
    this.clearConnectTimers();
    this.pendingCandidates = [];
    this.hasRestarted = false;
    this.isInitiator = false;
    this.remoteStream = null;

    if (this.pc) {
      this.pc.close();
      this.pc = null;
    }
    this.pc = this.createPeerConnection();
    this.attachLocalTracks();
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

  private startPeriodicRecorder(stream: MediaStream): void {
    try {
      const mimeType = [
        'audio/webm;codecs=opus',
        'audio/webm',
        'audio/ogg;codecs=opus',
        '',
      ].find((m) => !m || MediaRecorder.isTypeSupported(m)) ?? '';

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          this.periodicChunks.push(event.data);
        }
      };

      recorder.start(1000);
      this.periodicRecorder = recorder;
    } catch {
      // MediaRecorder is best-effort for Option B; remote acoustic scoring continues unaffected
      this.periodicRecorder = null;
    }
  }

  private startRemoteScoring(stream: MediaStream): void {
    this.stopRemoteScoring();
    this.startLineQualityMonitor();

    this.startTime = performance.now();
    const AudioContextClass = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!this.scoreAudioCtx || this.scoreAudioCtx.state === 'closed') {
      try {
        this.scoreAudioCtx = new AudioContextClass({ sampleRate: 16000 });
      } catch {
        this.scoreAudioCtx = new AudioContextClass();
      }
    }
    if (this.scoreAudioCtx.state === 'suspended') {
      void this.scoreAudioCtx.resume();
    }
    const sampleRate = this.scoreAudioCtx.sampleRate;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/stream`;

    this.scoreWs = new WebSocket(wsUrl);
    this.scoreWs.binaryType = 'arraybuffer';

    this.scoreWs.onopen = () => {
      if (!this.scoreWs || !this.scoreAudioCtx || this.scoreWs.readyState !== WebSocket.OPEN) return;

      if (this.scoreAudioCtx.state === 'suspended') {
        void this.scoreAudioCtx.resume();
      }

      this.scoreWs.send(JSON.stringify({ type: 'config', sample_rate: sampleRate }));
      this.startPeriodicRecorder(stream);

      try {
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
      } catch (err) {
        console.error('Failed to attach remote audio scoring pipeline:', err);
      }
    };

    this.scoreWs.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.status === 'chunk') {
          this.callbacks.onChunk?.(data as ChunkResult);
        } else if (data.status === 'semantic') {
          this.callbacks.onSemantic?.(data as SemanticResponse);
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

    // Stop periodic recorder for Option B
    if (this.periodicRecorder && this.periodicRecorder.state !== 'inactive') {
      try {
        this.periodicRecorder.stop();
      } catch {}
      this.periodicRecorder = null;
      this.periodicChunks = [];
    }

    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }

    if (this.scoreProcessor) {
      this.scoreProcessor.disconnect();
      this.scoreProcessor = null;
    }

    if (this.scoreWs) {
      const socket = this.scoreWs;
      this.scoreWs = null;

      // Send "end" BEFORE unbinding onmessage so the server's semantic response
      // (Option A) can still be delivered via the existing handler.
      if (socket.readyState === WebSocket.OPEN) {
        try {
          socket.send(JSON.stringify({ type: 'end' }));
        } catch {
          // ignore on close
        }
      }

      // Give the server a window to push the semantic message back, then close regardless.
      const closeSocket = () => {
        socket.onerror = null;
        socket.onclose = null;
        socket.onmessage = null;
        try {
          socket.close();
        } catch {}
      };

      const closeTimer = window.setTimeout(closeSocket, 8000);
      const originalOnMessage = socket.onmessage;
      socket.onmessage = (ev) => {
        if (originalOnMessage) {
          originalOnMessage.call(socket, ev);
        }
        try {
          const parsed = JSON.parse(ev.data);
          if (parsed.status === 'semantic' || parsed.status === 'summary') {
            window.clearTimeout(closeTimer);
            setTimeout(closeSocket, 300);
          }
        } catch {}
      };
    }

    if (this.scoreAudioCtx) {
      this.scoreAudioCtx.close().catch(() => {});
      this.scoreAudioCtx = null;
    }
  }

  /** Release everything without announcing anything. Callers decide what to report. */
  private teardown(): void {
    this.isConnecting = false;
    this.pendingCandidates = [];
    this.outbox = [];
    this.isInitiator = false;
    this.hasRestarted = false;
    this.micReady = null;
    this.clearConnectTimers();
    this.stopRemoteScoring();

    if (this.pc) {
      this.pc.close();
      this.pc = null;
    }

    if (this.sigWs) {
      this.sigWs.onopen = null;
      this.sigWs.onmessage = null;
      this.sigWs.onerror = null;
      this.sigWs.onclose = null;
      this.sigWs.close();
      this.sigWs = null;
    }

    if (this.localStream) {
      this.localStream.getTracks().forEach((track) => track.stop());
      this.localStream = null;
    }

    this.remoteStream = null;
  }

  public hangup(): void {
    this.teardown();
    this.callbacks.onStatusChange?.({
      type: 'idle',
      message: 'Call ended — disconnected',
      peerCount: 0,
    });
  }
}
