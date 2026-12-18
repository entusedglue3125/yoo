/**
 * Bidirectional PCM audio pipeline for Gemini Live:
 * - Captures microphone and downsamples to 16kHz 16-bit mono PCM.
 * - Plays back 24kHz 16-bit mono PCM with immediate flushPlayback() on barge-in.
 */

export const INPUT_SAMPLE_RATE = 16000;
export const OUTPUT_SAMPLE_RATE = 24000;

/** Play a subtle two-note chime when the local 'Yoo' wake word triggers. */
export function playWakeChime(): void {
  try {
    const ctx = new AudioContext();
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
    window.setTimeout(() => void ctx.close(), 450);
  } catch {
    // Ignore audio context restriction errors
  }
}

function downsampleTo16k(input: Float32Array, sourceRate: number): Int16Array {
  if (sourceRate === INPUT_SAMPLE_RATE) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i++) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }

  const ratio = sourceRate / INPUT_SAMPLE_RATE;
  const outputLength = Math.floor(input.length / ratio);
  const out = new Int16Array(outputLength);
  for (let i = 0; i < outputLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = input[idx] ?? 0;
    const s1 = input[Math.min(idx + 1, input.length - 1)] ?? s0;
    const sample = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
    out[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }
  return out;
}

const MONITOR_NAME_RE = /\b(monitor of|monitor|loopback|stereo mix|desktop audio|what u hear)\b/i;
const PREFERRED_AEC_RE = /\b(yoo microphone|echo[- ]?cancel)\b/i;

export class AudioEngine {
  private captureCtx: AudioContext | null = null;
  private playbackCtx: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private processor: ScriptProcessorNode | null = null;
  private nextPlayTime = 0;
  private activeSources: Set<AudioBufferSourceNode> = new Set();
  public activeInputLabel = "default";

  async startCapture(
    onPcmChunk: (pcm16k: ArrayBuffer) => void,
    onLevel?: (rms: number) => void,
  ): Promise<void> {
    if (this.captureCtx) return;

    const baseAudioConstraints: MediaTrackConstraints = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    };

    let stream = await navigator.mediaDevices.getUserMedia({ audio: baseAudioConstraints });
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices.filter((d) => d.kind === "audioinput" && d.deviceId);
      const preferred =
        inputs.find((d) => PREFERRED_AEC_RE.test(d.label)) ||
        inputs.find((d) => d.label && !MONITOR_NAME_RE.test(d.label));

      const currentTrack = stream.getAudioTracks()[0];
      const currentDeviceId = currentTrack?.getSettings?.().deviceId;
      const currentIsMonitor = currentTrack?.label ? MONITOR_NAME_RE.test(currentTrack.label) : false;

      if (preferred && (preferred.deviceId !== currentDeviceId || currentIsMonitor)) {
        for (const track of stream.getTracks()) track.stop();
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            ...baseAudioConstraints,
            deviceId: { exact: preferred.deviceId },
          },
        });
      }
      this.activeInputLabel = stream.getAudioTracks()[0]?.label || preferred?.label || "microphone";
    } catch {
      this.activeInputLabel = stream.getAudioTracks()[0]?.label || "microphone";
    }

    this.mediaStream = stream;

    this.captureCtx = new AudioContext();
    const source = this.captureCtx.createMediaStreamSource(this.mediaStream);
    this.processor = this.captureCtx.createScriptProcessor(2048, 1, 1);

    this.processor.onaudioprocess = (event) => {
      const channelData = event.inputBuffer.getChannelData(0);
      if (onLevel) {
        let sum = 0;
        for (let i = 0; i < channelData.length; i++) {
          sum += channelData[i] * channelData[i];
        }
        onLevel(Math.min(1, Math.sqrt(sum / channelData.length) * 4.5));
      }
      const pcm = downsampleTo16k(channelData, this.captureCtx!.sampleRate);
      onPcmChunk(pcm.buffer as ArrayBuffer);
    };

    source.connect(this.processor);
    this.processor.connect(this.captureCtx.destination);
  }

  stopCapture(): void {
    if (this.processor) {
      this.processor.disconnect();
      this.processor.onaudioprocess = null;
      this.processor = null;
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
    if (!this.playbackCtx) {
      this.playbackCtx = new AudioContext({ sampleRate: OUTPUT_SAMPLE_RATE });
    }
    if (this.playbackCtx.state === "suspended") {
      void this.playbackCtx.resume();
    }

    const int16 = new Int16Array(buffer);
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
