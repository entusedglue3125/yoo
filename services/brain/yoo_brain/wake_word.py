"""Two-stage 100% local wake-word listener: Silero VAD -> Custom ONNX or faster-whisper."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from yoo_brain.config import config_manager
from yoo_brain.engine import event_hub

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 512
RING_SECONDS = 1.5
RING_SAMPLES = int(SAMPLE_RATE * RING_SECONDS)

_HEY_YOO_RE = re.compile(r"\b(?:hey|hi|ok(?:ay)?)[\s,]+(yoo+|yo)\b[,\s:!-]*(.*)$", re.IGNORECASE)
_YOO_RE = re.compile(r"\b(yoo+|yo)\b[,\s:!-]*(.*)$", re.IGNORECASE)
_PHONETIC_YOO_RE = re.compile(
    r"^\s*(?:(?:hey|hi|ok(?:ay)?)[\s,]+)?(?:you|yu|yahoo)\b[,\s:!?.-]*(.*)$",
    re.IGNORECASE,
)


def detect_wake_word_in_transcript(text: str, sensitivity: float = 0.55) -> tuple[bool, float, str]:
    """Match 'Yoo'/'Yo' (and close phonetic Whisper hits) and return (matched, confidence, trailing_text)."""
    cleaned = text.strip()
    if not cleaned:
        return False, 0.0, ""

    m = _HEY_YOO_RE.search(cleaned)
    if m:
        conf = 0.95
        trailing = (m.group(2) or "").strip()
        return conf >= sensitivity, conf, trailing

    m = _YOO_RE.search(cleaned)
    if m:
        conf = 0.92
        trailing = (m.group(2) or "").strip()
        return conf >= sensitivity, conf, trailing

    # Whisper tiny.en frequently hears leading "Yoo" as "You" / "Hey you" / "Yu"
    m = _PHONETIC_YOO_RE.match(cleaned)
    if m:
        trailing = (m.group(1) or "").strip()
        is_hey = bool(re.match(r"^\s*(?:hey|hi|ok)\b", cleaned, re.IGNORECASE))
        conf = 0.72 if (is_hey or not trailing) else 0.65
        return conf >= sensitivity, conf, trailing

    return False, 0.0, ""


class SileroVadStage:
    """Stage 1 local Voice Activity Detection using faster-whisper's bundled Silero VAD ONNX."""

    def __init__(self) -> None:
        self._model: Any = None
        self._load_failed = False
        self.backend_name = "silero-vad"

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._load_failed:
            return
        try:
            from faster_whisper import vad

            self._model = vad.get_vad_model()
            self.backend_name = "silero-vad"
        except Exception:
            self._load_failed = True
            self.backend_name = "rms-fallback"

    def speech_prob(self, chunk: np.ndarray) -> float:
        """Return speech probability (0..1) for a 1D float32 16kHz chunk."""
        self._ensure_loaded()
        if self._model is not None:
            try:
                probs = self._model(chunk.astype(np.float32, copy=False), num_samples=BLOCK_SAMPLES)
                return float(np.max(probs))
            except Exception:
                pass
        rms = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
        return min(1.0, rms * 18.0)


class WakeWordService:
    """Always-listening local wake-word engine with auto-pause during Gemini Live sessions."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream: Any = None
        self._worker_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._wake_signal = threading.Event()

        self._vad = SileroVadStage()
        self._whisper_model: Any = None
        self._whisper_model_name: str = ""
        self._onnx_session: Any = None
        self._onnx_path_loaded: str = ""

        self._ring: deque[np.ndarray] = deque(maxlen=int(RING_SAMPLES / BLOCK_SAMPLES) + 2)
        self._audio_lock = threading.Lock()
        self._speech_frames = 0
        self._silence_frames = 0
        self._last_trigger_ts = 0.0

        self._paused = False
        self._mic_available = True
        self._last_error: str | None = None
        self._pw_proc: subprocess.Popen[bytes] | None = None
        self._pw_thread: threading.Thread | None = None
        self._input_source: str = "uninitialized"

    def _load_onnx_if_present(self) -> bool:
        onnx_path = config_manager.settings.wake_word_onnx_path.strip()
        if not onnx_path or not Path(onnx_path).is_file():
            self._onnx_session = None
            self._onnx_path_loaded = ""
            return False
        if self._onnx_session is not None and self._onnx_path_loaded == onnx_path:
            return True
        try:
            import onnxruntime as ort

            self._onnx_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self._onnx_path_loaded = onnx_path
            self._last_error = None
            return True
        except Exception as exc:
            self._onnx_session = None
            self._onnx_path_loaded = ""
            self._last_error = f"ONNX load error: {exc}"
            return False

    def _ensure_whisper(self) -> Any | None:
        desired = config_manager.settings.wake_word_whisper_model or "tiny.en"
        if self._whisper_model is not None and self._whisper_model_name == desired:
            return self._whisper_model
        try:
            from faster_whisper import WhisperModel

            self._whisper_model = WhisperModel(desired, device="cpu", compute_type="int8")
            self._whisper_model_name = desired
            self._last_error = None
            return self._whisper_model
        except Exception as exc:
            self._last_error = f"faster-whisper load error: {exc}"
            return None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._stop_event.clear()
        self._load_onnx_if_present()

        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(target=self._spotter_loop, name="yoo-wake-spotter", daemon=True)
            self._worker_thread.start()

        self._sync_stream_state()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_signal.set()
        self._close_stream()

    def pause(self) -> None:
        self._paused = True
        self._reset_audio_state()

    def resume(self) -> None:
        self._paused = False
        self._last_trigger_ts = time.monotonic()
        self._reset_audio_state()
        self._sync_stream_state()

    def reload_config(self) -> None:
        self._load_onnx_if_present()
        self._sync_stream_state()

    def _reset_audio_state(self) -> None:
        with self._audio_lock:
            self._ring.clear()
            self._speech_frames = 0
            self._silence_frames = 0

    def _process_chunk(self, chunk: np.ndarray) -> None:
        if self._paused or not config_manager.settings.wake_word_enabled:
            return
        prob = self._vad.speech_prob(chunk)
        rms = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
        with self._audio_lock:
            self._ring.append(chunk)
            if prob >= 0.34 or rms >= 0.012:
                self._speech_frames += 1
                self._silence_frames = 0
                if self._speech_frames >= 22:
                    self._wake_signal.set()
            else:
                if self._speech_frames > 0:
                    self._silence_frames += 1
                    # ~192ms short utterance ("Yoo") + ~192ms trailing pause
                    if self._speech_frames >= 6 and self._silence_frames >= 6:
                        self._wake_signal.set()
                    elif self._silence_frames >= 22:
                        self._speech_frames = 0
                        self._silence_frames = 0

    _pw_aec_cache: tuple[float, bool] | None = None
    _pw_aec_cache_ttl_seconds: float = 30.0

    @classmethod
    def _has_pipewire_aec_source(cls) -> bool:
        now = time.monotonic()
        if cls._pw_aec_cache is not None and (now - cls._pw_aec_cache[0]) < cls._pw_aec_cache_ttl_seconds:
            return cls._pw_aec_cache[1]
        if not shutil.which("pw-record") or not shutil.which("pw-cli"):
            cls._pw_aec_cache = (now, False)
            return False
        try:
            res = subprocess.run(["pw-cli", "ls", "Node"], text=True, capture_output=True, timeout=1.5)
            found = res.returncode == 0 and 'node.name = "yoo_aec_source"' in res.stdout
            cls._pw_aec_cache = (now, found)
            return found
        except Exception:
            cls._pw_aec_cache = (now, False)
            return False

    @staticmethod
    def _select_non_monitor_sd_device(sd: Any) -> int | None:
        try:
            devices = sd.query_devices()
        except Exception:
            return None
        for idx, dev in enumerate(devices):
            name = str(dev.get("name", "")).lower()
            if dev.get("max_input_channels", 0) <= 0:
                continue
            if "echo-cancel" in name or "yoo microphone" in name:
                return idx
        for idx, dev in enumerate(devices):
            name = str(dev.get("name", "")).lower()
            if dev.get("max_input_channels", 0) <= 0:
                continue
            if not any(bad in name for bad in ("monitor", "loopback", "stereo mix", "what u hear")):
                return idx
        return None

    def _open_stream(self) -> None:
        if self._stream is not None or (self._pw_proc is not None and self._pw_proc.poll() is None):
            return

        # Prefer PipeWire WebRTC echo-cancelled hardware mic source (`yoo_aec_source`)
        if self._has_pipewire_aec_source():
            try:
                proc = subprocess.Popen(
                    [
                        "pw-record",
                        "--target",
                        "yoo_aec_source",
                        "--rate",
                        str(SAMPLE_RATE),
                        "--channels",
                        "1",
                        "--format",
                        "f32",
                        "-",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                self._pw_proc = proc
                self._input_source = "pipewire:yoo_aec_source"
                self._mic_available = True
                self._last_error = None

                def _pw_reader() -> None:
                    chunk_bytes = BLOCK_SAMPLES * 4
                    assert proc.stdout is not None
                    raw_buf = bytearray()
                    while not self._stop_event.is_set() and proc.poll() is None:
                        data = proc.stdout.read(chunk_bytes - len(raw_buf))
                        if not data:
                            if proc.poll() is not None:
                                break
                            continue
                        raw_buf.extend(data)
                        while len(raw_buf) >= chunk_bytes:
                            frame = bytes(raw_buf[:chunk_bytes])
                            del raw_buf[:chunk_bytes]
                            chunk = np.frombuffer(frame, dtype=np.float32).copy()
                            self._process_chunk(chunk)

                self._pw_thread = threading.Thread(target=_pw_reader, name="yoo-pw-aec-mic", daemon=True)
                self._pw_thread.start()
                logging.getLogger("yoo_brain.wake").info("Wake-word listening on %s", self._input_source)
                return
            except Exception as exc:
                self._pw_proc = None
                self._last_error = f"pw-record failed: {exc}"

        try:
            import sounddevice as sd

            def _audio_cb(indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
                chunk = np.copy(indata[:, 0])
                self._process_chunk(chunk)

            dev_idx = self._select_non_monitor_sd_device(sd)
            self._stream = sd.InputStream(
                device=dev_idx,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=BLOCK_SAMPLES,
                callback=_audio_cb,
            )
            self._stream.start()
            dev_name = sd.query_devices(dev_idx)["name"] if dev_idx is not None else "default"
            self._input_source = f"sounddevice:{dev_name}"
            self._mic_available = True
            self._last_error = None
        except Exception as exc:
            self._mic_available = False
            self._stream = None
            self._last_error = str(exc)

    def _close_stream(self) -> None:
        if self._pw_proc is not None:
            try:
                self._pw_proc.terminate()
                self._pw_proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._pw_proc.kill()
                except Exception:
                    pass
            self._pw_proc = None
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _sync_stream_state(self) -> None:
        if config_manager.settings.wake_word_enabled and not self._stop_event.is_set():
            self._open_stream()
        else:
            self._close_stream()

    def _spotter_loop(self) -> None:
        while not self._stop_event.is_set():
            triggered = self._wake_signal.wait(timeout=0.5)
            if self._stop_event.is_set():
                break
            if not triggered:
                continue
            self._wake_signal.clear()

            if self._paused or not config_manager.settings.wake_word_enabled:
                continue

            now = time.monotonic()
            if now - self._last_trigger_ts < 2.5:
                continue

            with self._audio_lock:
                if not self._ring:
                    continue
                audio = np.concatenate(list(self._ring))
                self._speech_frames = 0
                self._silence_frames = 0

            if len(audio) < int(SAMPLE_RATE * 0.25):
                continue
            if len(audio) > RING_SAMPLES:
                audio = audio[-RING_SAMPLES:]

            matched, conf, trailing, backend = self._evaluate_audio_window(audio)
            if matched:
                self._last_trigger_ts = time.monotonic()
                self.pause()
                self._emit_wake_event(trailing, conf, backend)

    def _evaluate_audio_window(self, audio_16k: np.ndarray) -> tuple[bool, float, str, str]:
        sensitivity = config_manager.settings.wake_word_sensitivity

        # Stage 2A: Custom ONNX model if present
        if self._load_onnx_if_present() and self._onnx_session is not None:
            try:
                inp = self._onnx_session.get_inputs()[0]
                target_len = RING_SAMPLES
                if len(inp.shape) >= 2 and isinstance(inp.shape[-1], int) and inp.shape[-1] > 0:
                    target_len = inp.shape[-1]
                buf = audio_16k[-target_len:]
                if len(buf) < target_len:
                    buf = np.pad(buf, (target_len - len(buf), 0))
                tensor = buf.reshape(1, -1).astype(np.float32) if len(inp.shape) == 2 else buf.reshape(1, 1, -1).astype(np.float32)
                out = self._onnx_session.run(None, {inp.name: tensor})
                score = float(np.max(out[0]))
                return score >= sensitivity, round(score, 3), "", "onnx"
            except Exception as exc:
                self._last_error = f"ONNX inference error: {exc}"

        # Stage 2B: Default local faster-whisper rolling spotter
        model = self._ensure_whisper()
        if model is None:
            return False, 0.0, "", "unavailable"

        try:
            # Boost quiet WebRTC AEC / laptop microphone input cleanly before Whisper decoding
            audio_in = audio_16k.astype(np.float32, copy=False)
            peak = float(np.max(np.abs(audio_in))) if len(audio_in) else 0.0
            if 0.004 < peak < 0.35:
                gain = min(6.0, 0.6 / peak)
                audio_in = np.clip(audio_in * gain, -1.0, 1.0)

            segments, _ = model.transcribe(
                audio_in,
                language="en",
                beam_size=1,
                initial_prompt="Yoo, Hey Yoo, Yo",
                vad_filter=False,
                without_timestamps=True,
            )
            text = " ".join(seg.text for seg in segments).strip()
            matched, conf, trailing = detect_wake_word_in_transcript(text, sensitivity=sensitivity)
            return matched, conf, trailing, f"faster-whisper:{self._whisper_model_name}"
        except Exception as exc:
            self._last_error = f"Whisper spotter error: {exc}"
            return False, 0.0, "", "error"

    def _emit_wake_event(self, trailing_text: str, confidence: float, backend: str) -> None:
        if not self._loop or not self._loop.is_running():
            return
        payload = {
            "type": "wake_word_detected",
            "wake_word": "Yoo",
            "trailing_text": trailing_text,
            "confidence": confidence,
            "backend": backend,
            "timestamp_ms": int(time.time() * 1000),
        }
        self._loop.call_soon_threadsafe(lambda: asyncio.create_task(event_hub.emit(payload)))

    async def trigger_manual(self, trailing_text: str = "") -> dict[str, Any]:
        """Manually fire a wake-word activation event (for testing and automation)."""
        payload = {
            "type": "wake_word_detected",
            "wake_word": "Yoo",
            "trailing_text": trailing_text.strip(),
            "confidence": 1.0,
            "backend": "manual",
            "timestamp_ms": int(time.time() * 1000),
        }
        await event_hub.emit(payload)
        return {"ok": True, **payload}

    def status(self) -> dict[str, Any]:
        s = config_manager.settings
        onnx_exists = bool(s.wake_word_onnx_path.strip() and Path(s.wake_word_onnx_path).is_file())
        backend = "custom-onnx" if onnx_exists else f"silero-vad + faster-whisper ({s.wake_word_whisper_model})"
        return {
            "enabled": s.wake_word_enabled,
            "active": bool(s.wake_word_enabled and not self._paused and self._mic_available),
            "paused": self._paused,
            "mic_available": self._mic_available,
            "vad_backend": self._vad.backend_name,
            "backend": backend,
            "onnx_loaded": self._onnx_session is not None,
            "onnx_path": s.wake_word_onnx_path,
            "sensitivity": s.wake_word_sensitivity,
            "auto_sleep_seconds": s.auto_sleep_seconds,
            "input_source": self._input_source,
            "last_error": self._last_error,
        }


wake_word_service = WakeWordService()
