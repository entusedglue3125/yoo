/**
 * Bidirectional PCM audio pipeline for Gemini Live:
 * - Captures microphone via AudioWorkletNode (inline Blob URL, safe for Vite dev & file://)
 *   with phase-accumulating anti-aliased resampling to 16kHz 16-bit mono PCM.
 * - Falls back to ScriptProcessorNode only if AudioWorklet fails to initialize.
 * - Plays back 24kHz 16-bit mono PCM with odd-byte guards and immediate flushPlayback() on barge-in.
 */

export const INPUT_SAMPLE_RATE = 16000;
export const OUTPUT_SAMPLE_RATE = 24000;

let sharedChimeCtx: AudioContext | null = null;

/** Play a subtle two-note chime when the local 'Yoo' wake word triggers. */
export function playWakeChime(): void {
  try {
    if (!sharedChimeCtx || sharedChimeCtx.state === "closed") {
      sharedChimeCtx = new AudioContext();
    }
    const ctx = sharedChimeCtx;
    if (ctx.state === "suspended") {
      void ctx.resume();
    }
    const now = ctx.currentTime;
    const notes = [587.33, 880.0]; // D5 -> A5
    notes.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + i * 0.075);
      gain.gain.setValueAtTime(0.0001, now + i * 0.075);
      gain.gain.exponentialRampToValueAtTime(0.06, now + i * 0.075 + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + i * 0.075 + 0.16);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + i * 0.075);
      osc.stop(now + i * 0.075 + 0.18);
    });
  } catch {
    // Ignore audio context restriction errors
  }
}

const WORKLET_PROCESSOR_SOURCE = `
class YooPcmResamplerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = ${INPUT_SAMPLE_RATE};
    this.phase = 0;
    this.acc = 0;
    this.accCount = 0;
    this.outChunk = new Int16Array(512);
    this.outIdx = 0;
    this.rmsSum = 0;
    this.rmsCount = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const ch = input[0];
    const ratio = sampleRate / this.targetRate;

    for (let i = 0; i < ch.length; i++) {
      const s = ch[i];
      this.rmsSum += s * s;
      this.rmsCount += 1;

      if (ratio > 1) {
        // Phase-accumulating boxcar anti-aliased downsample
        this.acc += s;
        this.accCount += 1;
        this.phase += 1;
        if (this.phase >= ratio) {
          this.phase -= ratio;
          const avg = Math.max(-1, Math.min(1, this.acc / this.accCount));
          this.outChunk[this.outIdx++] = avg < 0 ? avg * 0x8000 : avg * 0x7fff;
          this.acc = 0;
          this.accCount = 0;
          if (this.outIdx >= this.outChunk.length) {
            this.flush();
          }
        }
      } else {
        const clamped = Math.max(-1, Math.min(1, s));
        this.outChunk[this.outIdx++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
        if (this.outIdx >= this.outChunk.length) {
          this.flush();
        }
      }
    }
    return true;
  }

  flush() {
    const copy = this.outChunk.slice(0, this.outIdx);
    const rms = this.rmsCount > 0 ? Math.min(1, Math.sqrt(this.rmsSum / this.rmsCount) * 4.5) : 0;
    this.port.postMessage({ pcm: copy.buffer, rms }, [copy.buffer]);
    this.outIdx = 0;
    this.rmsSum = 0;
    this.rmsCount = 0;
  }
}
registerProcessor("yoo-pcm-resampler", YooPcmResamplerProcessor);
`;

class FallbackResampler {
  private phase = 0;
  private acc = 0;
  private accCount = 0;

  process(input: Float32Array, sourceRate: number): Int16Array {
    const ratio = sourceRate / INPUT_SAMPLE_RATE;
    if (ratio <= 1) {
      const out = new Int16Array(input.length);
      for (let i = 0; i < input.length; i++) {
        const s = Math.max(-1, Math.min(1, input[i]));
        out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      return out;
    }

    const estLen = Math.ceil((input.length + this.phase) / ratio) + 1;
    const tmp = new Int16Array(estLen);
    let outIdx = 0;
    for (let i = 0; i < input.length; i++) {
      this.acc += input[i];
      this.accCount += 1;
      this.phase += 1;
      if (this.phase >= ratio) {
        this.phase -= ratio;
        const avg = Math.max(-1, Math.min(1, this.acc / this.accCount));
        tmp[outIdx++] = avg < 0 ? avg * 0x8000 : avg * 0x7fff;
        this.acc = 0;
        this.accCount = 0;
      }
    }
    return tmp.slice(0, outIdx);
  }
}

const MONITOR_NAME_RE = /\b(monitor of|monitor|loopback|stereo mix|desktop audio|what u hear)\b/i;
const PREFERRED_AEC_RE = /\b(yoo_aec_source|yoo microphone|echo[- ]?cancel)\b/i;
const PIPEWIRE_AEC_RE = /\b(yoo_aec_source|yoo microphone)\b/i;

export class AudioEngine {
  private captureCtx: AudioContext | null = null;
  private playbackCtx: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private silentGain: GainNode | null = null;
  private fallbackProcessor: ScriptProcessorNode | null = null;
  private captureGen = 0;
  private nextPlayTime = 0;
  private activeSources: Set<AudioBufferSourceNode> = new Set();
  public activeInputLabel = "default";

  async startCapture(
    onPcmChunk: (pcm16k: ArrayBuffer) => void,
    onLevel?: (rms: number) => void,
  ): Promise<void> {
    if (this.captureCtx) return;
    const gen = ++this.captureGen;

    const baseAudioConstraints: MediaTrackConstraints = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    };

    let stream = await navigator.mediaDevices.getUserMedia({ audio: baseAudioConstraints });
    if (gen !== this.captureGen) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }

    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      if (gen !== this.captureGen) {
        for (const track of stream.getTracks()) track.stop();
        return;
      }
      const inputs = devices.filter((d) => d.kind === "audioinput" && d.deviceId);
      const preferred =
        inputs.find((d) => PREFERRED_AEC_RE.test(d.label)) ||
        inputs.find((d) => d.label && !MONITOR_NAME_RE.test(d.label));

      const currentTrack = stream.getAudioTracks()[0];
      const currentDeviceId = currentTrack?.getSettings?.().deviceId;
      const currentLabel = currentTrack?.label || preferred?.label || "";
      const currentIsMonitor = currentLabel ? MONITOR_NAME_RE.test(currentLabel) : false;
      const targetIsPipewireAec = preferred ? PIPEWIRE_AEC_RE.test(preferred.label) : PIPEWIRE_AEC_RE.test(currentLabel);

      // Disable browser AEC/NS/AGC when PipeWire WebRTC AEC source is selected to prevent double-processing.
      const desiredConstraints: MediaTrackConstraints = targetIsPipewireAec
        ? {
            channelCount: 1,
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
          }
        : baseAudioConstraints;

      const needsReopen =
        (preferred && (preferred.deviceId !== currentDeviceId || currentIsMonitor)) ||
        (targetIsPipewireAec && currentTrack?.getSettings?.().echoCancellation !== false);

      if (needsReopen) {
        for (const track of stream.getTracks()) track.stop();
        stream = await navigator.mediaDevices.getUserMedia({
          audio: preferred
            ? {
                ...desiredConstraints,
                deviceId: { exact: preferred.deviceId },
              }
            : desiredConstraints,
        });
        if (gen !== this.captureGen) {
          for (const track of stream.getTracks()) track.stop();
          return;
        }
      }
      this.activeInputLabel = stream.getAudioTracks()[0]?.label || preferred?.label || "microphone";
    } catch {
      this.activeInputLabel = stream.getAudioTracks()[0]?.label || "microphone";
    }

    if (gen !== this.captureGen) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }

    const ctx = new AudioContext();
    if (ctx.state === "suspended") {
      try {
        await ctx.resume();
      } catch {
        // Ignore resume failure
      }
    }
    if (gen !== this.captureGen) {
      for (const track of stream.getTracks()) track.stop();
      void ctx.close();
      return;
    }

    this.mediaStream = stream;
    this.captureCtx = ctx;
    const source = ctx.createMediaStreamSource(stream);
    this.sourceNode = source;

    // Zero-gain sink keeps graph pulling without echoing mic to speakers
    const sink = ctx.createGain();
    sink.gain.value = 0;
    this.silentGain = sink;

    let workletReady = false;
    if (typeof AudioWorkletNode !== "undefined" && ctx.audioWorklet) {
      let blobUrl: string | null = null;
      try {
        const blob = new Blob([WORKLET_PROCESSOR_SOURCE], { type: "application/javascript" });
        blobUrl = URL.createObjectURL(blob);
        await ctx.audioWorklet.addModule(blobUrl);
        if (gen !== this.captureGen) {
          return;
        }
        const node = new AudioWorkletNode(ctx, "yoo-pcm-resampler");
        node.port.onmessage = (event) => {
          const data = event.data as { pcm?: ArrayBuffer; rms?: number };
          if (onLevel && typeof data.rms === "number") {
            onLevel(data.rms);
          }
          if (data.pcm && data.pcm.byteLength >= 2) {
            onPcmChunk(data.pcm);
          }
        };
        source.connect(node);
        node.connect(sink);
        sink.connect(ctx.destination);
        this.workletNode = node;
        workletReady = true;
      } catch {
        workletReady = false;
      } finally {
        if (blobUrl) URL.revokeObjectURL(blobUrl);
      }
    }

    if (!workletReady && gen === this.captureGen) {
      const resampler = new FallbackResampler();
      const processor = ctx.createScriptProcessor(2048, 1, 1);
      processor.onaudioprocess = (event) => {
        const channelData = event.inputBuffer.getChannelData(0);
        if (onLevel) {
          let sum = 0;
          for (let i = 0; i < channelData.length; i++) {
            sum += channelData[i] * channelData[i];
          }
          onLevel(Math.min(1, Math.sqrt(sum / channelData.length) * 4.5));
        }
        const pcm = resampler.process(channelData, ctx.sampleRate);
        if (pcm.length > 0) {
          onPcmChunk(pcm.buffer as ArrayBuffer);
        }
      };
      source.connect(processor);
      processor.connect(sink);
      sink.connect(ctx.destination);
      this.fallbackProcessor = processor;
    }
  }

  stopCapture(): void {
    this.captureGen += 1;
    if (this.workletNode) {
      try {
        this.workletNode.port.onmessage = null;
        this.workletNode.disconnect();
      } catch {
        // Ignore
      }
      this.workletNode = null;
    }
    if (this.fallbackProcessor) {
      try {
        this.fallbackProcessor.disconnect();
        this.fallbackProcessor.onaudioprocess = null;
      } catch {
        // Ignore
      }
      this.fallbackProcessor = null;
    }
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore
      }
      this.sourceNode = null;
    }
    if (this.silentGain) {
      try {
        this.silentGain.disconnect();
      } catch {
        // Ignore
      }
      this.silentGain = null;
    }
    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        track.stop();
      }
      this.mediaStream = null;
    }
    if (this.captureCtx) {
      void this.captureCtx.close();
      this.captureCtx = null;
    }
  }

  enqueuePcm24k(buffer: ArrayBuffer): void {
    const evenLength = buffer.byteLength - (buffer.byteLength % 2);
    if (evenLength < 2) return;

    if (!this.playbackCtx || this.playbackCtx.state === "closed") {
      this.playbackCtx = new AudioContext({ sampleRate: OUTPUT_SAMPLE_RATE });
    }
    if (this.playbackCtx.state === "suspended") {
      void this.playbackCtx.resume();
    }

    const int16 = new Int16Array(buffer, 0, evenLength / 2);
    if (int16.length === 0) return;

    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) {
      float32[i] = int16[i] / 0x8000;
    }

    const audioBuffer = this.playbackCtx.createBuffer(1, float32.length, OUTPUT_SAMPLE_RATE);
    audioBuffer.copyToChannel(float32, 0);

    const src = this.playbackCtx.createBufferSource();
    src.buffer = audioBuffer;
    src.connect(this.playbackCtx.destination);

    const now = this.playbackCtx.currentTime;
    const startAt = Math.max(now + 0.015, this.nextPlayTime);
    this.nextPlayTime = startAt + audioBuffer.duration;

    this.activeSources.add(src);
    src.onended = () => {
      this.activeSources.delete(src);
    };
    src.start(startAt);
  }

  flushPlayback(): void {
    for (const src of this.activeSources) {
      try {
        src.stop();
      } catch {
        // Already stopped
      }
    }
    this.activeSources.clear();
    this.nextPlayTime = this.playbackCtx ? this.playbackCtx.currentTime : 0;
  }

  dispose(): void {
    this.stopCapture();
    this.flushPlayback();
    if (this.playbackCtx) {
      void this.playbackCtx.close();
      this.playbackCtx = null;
    }
  }
}
