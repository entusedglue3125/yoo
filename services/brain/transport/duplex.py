"""Full-duplex WebRTC transport for gemini-live-duplex-1 via client.aio.interactions.create."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from google.genai import types

logger = logging.getLogger("yoo_brain.transport.duplex")

DEFAULT_DUPLEX_MODEL = "gemini-live-duplex-1"
DEFAULT_API_VERSION = "v1beta"
DEFAULT_IDLE_TIMEOUT_SECONDS = 15
MIN_IDLE_TIMEOUT_SECONDS = 5
MAX_IDLE_TIMEOUT_SECONDS = 60
SESSION_IDLE_TIMEOUT_SECONDS = 60
DEFAULT_MAX_FRAME_FPS = 1.0
MAX_DATACHANNEL_FRAME_BYTES = 49_152  # 48 KiB DataChannel frame budget
SILENCE_SAMPLE_RATE_HZ = 16_000
SILENCE_FRAME_DURATION_MS = 100
SILENCE_ZERO_PCM_BYTES = bytes(SILENCE_SAMPLE_RATE_HZ * 2 * SILENCE_FRAME_DURATION_MS // 1000)

VALID_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high", "xhigh"})


def compress_frame_under_budget(
    jpeg_bytes: bytes,
    max_bytes: int = MAX_DATACHANNEL_FRAME_BYTES,
) -> bytes:
    """Adaptively re-encode/downscale a JPEG frame so it fits under ``max_bytes`` (default 48 KiB)."""
    if not jpeg_bytes or len(jpeg_bytes) <= max_bytes:
        return jpeg_bytes
    try:
        from PIL import Image
    except Exception:
        return jpeg_bytes

    try:
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            for scale in (1.0, 0.85, 0.72, 0.6, 0.5):
                nw = max(320, int(w * scale))
                nh = max(180, int(h * scale))
                work = rgb if scale == 1.0 else rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                for quality in (70, 55, 42, 32, 24):
                    buf = io.BytesIO()
                    work.save(buf, format="JPEG", quality=quality, optimize=True)
                    candidate = buf.getvalue()
                    if len(candidate) <= max_bytes:
                        return candidate
            # Last resort: smallest scale & lowest quality
            return candidate
    except Exception:
        return jpeg_bytes


def build_duplex_generation_config(
    *,
    thinking_level: str = "low",
    idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT_SECONDS,
    voice_name: str | None = None,
) -> dict[str, Any]:
    """Build SDK-accurate generation_config payload for gemini-live-duplex-1 (google-genai >= 3.11.0).

    Per ``google.genai._gaos.types.interactions`` schemas:
    - ``standby_config.idle_timeout_seconds`` MUST be within ``[5, 60]`` (otherwise ``INVALID_ARGUMENT``).
    - ``audio_config`` does NOT accept ``voice_name``; voice belongs in ``speech_config``.
    - ``thinking_level`` MUST be one of ``minimal|low|medium|high|xhigh``.
    """
    level = thinking_level if thinking_level in VALID_THINKING_LEVELS else "low"
    clamped_timeout = max(MIN_IDLE_TIMEOUT_SECONDS, min(MAX_IDLE_TIMEOUT_SECONDS, int(idle_timeout_seconds)))
    cfg: dict[str, Any] = {
        "thinking_level": level,
        "audio_config": {
            "standby_config": {
                "idle_timeout_seconds": clamped_timeout,
            }
        },
    }
    if voice_name:
        cfg["speech_config"] = [{"voice": voice_name}]
    return cfg


def _schema_to_json_schema(schema: Any) -> dict[str, Any]:
    """Recursively convert a google.genai.types.Schema to lowercase JSON Schema dict."""
    if schema is None:
        return {"type": "object", "properties": {}}
    if isinstance(schema, dict):
        out = dict(schema)
        if "type" in out and isinstance(out["type"], str):
            out["type"] = out["type"].lower()
        return out
    t_raw = getattr(schema, "type", None)
    t_str = getattr(t_raw, "value", t_raw)
    out: dict[str, Any] = {}
    if isinstance(t_str, str) and t_str:
        out["type"] = t_str.lower()
    desc = getattr(schema, "description", None)
    if desc:
        out["description"] = desc
    enum_vals = getattr(schema, "enum", None)
    if enum_vals:
        out["enum"] = list(enum_vals)
    props = getattr(schema, "properties", None)
    if props:
        out["properties"] = {k: _schema_to_json_schema(v) for k, v in props.items()}
    req = getattr(schema, "required", None)
    if req:
        out["required"] = list(req)
    items = getattr(schema, "items", None)
    if items is not None:
        out["items"] = _schema_to_json_schema(items)
    return out


def normalize_interaction_tools(tools: list[Any] | None) -> list[dict[str, Any]]:
    """Convert google.genai.types.Tool / FunctionDeclaration objects into interactions FunctionParam dicts."""
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, dict):
            out.append(tool)
            continue
        decls = getattr(tool, "function_declarations", None)
        if decls:
            candidates = list(decls)
        elif getattr(tool, "name", None):
            candidates = [tool]
        else:
            continue
        for fd in candidates:
            name = getattr(fd, "name", None)
            if not name:
                continue
            fn: dict[str, Any] = {
                "type": "function",
                "name": name,
            }
            desc = getattr(fd, "description", None)
            if desc:
                fn["description"] = desc
            params = getattr(fd, "parameters", None)
            if params is not None:
                fn["parameters"] = _schema_to_json_schema(params)
            else:
                params_json = getattr(fd, "parameters_json_schema", None)
                if params_json is not None:
                    fn["parameters"] = params_json
            out.append(fn)
    return out


def _annotate_non_blocking_tool(tool: Any) -> Any:
    """Best-effort annotation of FunctionDeclaration.behavior='NON_BLOCKING'."""
    if not hasattr(types, "Behavior"):
        return tool
    decls = getattr(tool, "function_declarations", None)
    if not decls:
        return tool
    updated: list[Any] = []
    for fd in decls:
        try:
            updated.append(fd.model_copy(update={"behavior": types.Behavior.NON_BLOCKING}))
        except Exception:
            updated.append(fd)
    try:
        return tool.model_copy(update={"function_declarations": updated})
    except Exception:
        return tool


def _is_standby_idle_event(event: Any) -> bool:
    """Return True if an interaction stream event signals media.standby idle_timeout."""
    event_type = getattr(event, "event_type", None)
    if event_type is None and isinstance(event, dict):
        event_type = event.get("event_type")
    return event_type == "media.standby"


class DuplexLiveSession:
    """Full-duplex Live session using WebRTC Opus audio + diff-gated 1 FPS frames + DataChannel tools.

    Connects via ``client.aio.interactions.create(..., store=False)`` and calls
    ``session.complete()`` immediately on task completion, idle timeout, or
    double-Esc so idle billing seconds are never burned.
    """

    transport_mode = "duplex"

    def __init__(
        self,
        *,
        client: Any = None,
        client_factory: Callable[[], Any] | None = None,
        model: str = DEFAULT_DUPLEX_MODEL,
        system_instruction: str = "",
        tools: list[Any] | None = None,
        voice_name: str = "Aoede",
        idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT_SECONDS,
        max_frame_fps: float = DEFAULT_MAX_FRAME_FPS,
        max_frame_bytes: int = MAX_DATACHANNEL_FRAME_BYTES,
        thinking_level: str = "low",
        api_version: str = DEFAULT_API_VERSION,
        aec_warning_enabled: bool = True,
        enable_mic_ducking: bool = False,
        mic_duck_hangover_seconds: float = 0.25,
        on_wake_pause: Callable[[], Any] | None = None,
        on_wake_resume: Callable[[], Any] | None = None,
    ) -> None:
        self._client = client
        self._client_factory = client_factory
        self.model = model
        self.api_version = api_version
        self.system_instruction = system_instruction
        self.tools = [_annotate_non_blocking_tool(t) for t in (tools or [])]
        self.voice_name = voice_name
        self.idle_timeout_seconds = max(
            MIN_IDLE_TIMEOUT_SECONDS,
            min(MAX_IDLE_TIMEOUT_SECONDS, int(idle_timeout_seconds)),
        )
        self.max_frame_fps = max(0.1, min(1.0, float(max_frame_fps)))
        self.max_frame_bytes = max(4096, int(max_frame_bytes))
        raw_level = (thinking_level or "low").strip().lower()
        self.thinking_level = raw_level if raw_level in VALID_THINKING_LEVELS else "low"
        self.aec_warning_enabled = aec_warning_enabled
        self.enable_mic_ducking = bool(enable_mic_ducking)
        self.mic_duck_hangover_seconds = max(0.0, float(mic_duck_hangover_seconds))
        self._on_wake_pause = on_wake_pause
        self._on_wake_resume = on_wake_resume

        self._session: Any = None
        self._closed = False
        self._completed = False
        self._close_reason: str | None = None
        self._video_paused = False
        self._playback_active = False
        self._last_playback_end_ts = 0.0
        self._last_frame_ts = 0.0
        self._last_activity = time.monotonic()
        self._audio_chunks_sent = 0
        self._audio_chunks_ducked = 0
        self._frames_sent = 0
        self._frames_dropped_unchanged = 0
        self._frames_dropped_rate_limit = 0
        self._frames_dropped_paused = 0
        self._wake_paused = False

    @property
    def is_open(self) -> bool:
        return self._session is not None and not self._closed

    @property
    def completed(self) -> bool:
        return self._completed

    @property
    def close_reason(self) -> str | None:
        return self._close_reason

    @property
    def video_paused(self) -> bool:
        return self._video_paused

    @property
    def is_playback_active(self) -> bool:
        return self._playback_active

    @property
    def headphone_recommended(self) -> bool:
        return self.aec_warning_enabled

    def set_playback_active(self, active: bool, *, now: float | None = None) -> None:
        """Update playback state for mic-ducking to prevent speaker-to-mic false barge-ins."""
        ts = time.monotonic() if now is None else now
        if self._playback_active and not active:
            self._last_playback_end_ts = ts
        self._playback_active = bool(active)

    def should_duck_mic(self, *, now: float | None = None) -> bool:
        """Return True while assistant audio playback (or echo hangover) is active AND mic ducking is opted in."""
        if not self.enable_mic_ducking:
            return False
        if self._playback_active:
            return True
        if self._last_playback_end_ts <= 0.0 or self.mic_duck_hangover_seconds <= 0.0:
            return False
        ts = time.monotonic() if now is None else now
        return (ts - self._last_playback_end_ts) < self.mic_duck_hangover_seconds

    async def set_video_paused(self, paused: bool) -> None:
        """Pause/remove the outgoing video track so black/idle frames are never billed."""
        self._video_paused = bool(paused)
        session = self._session
        if session is None or self._closed:
            return
        if self._video_paused:
            for method in ("remove_video_track", "pause_video"):
                if hasattr(session, method):
                    with contextlib.suppress(Exception):
                        res = getattr(session, method)()
                        if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                            await res
                    break
        else:
            for method in ("restore_video_track", "resume_video"):
                if hasattr(session, method):
                    with contextlib.suppress(Exception):
                        res = getattr(session, method)()
                        if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                            await res
                    break

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "transport_mode": self.transport_mode,
            "model": self.model,
            "completed": self._completed,
            "close_reason": self._close_reason,
            "video_paused": self._video_paused,
            "playback_active": self._playback_active,
            "aec_warning_enabled": self.aec_warning_enabled,
            "audio_chunks_sent": self._audio_chunks_sent,
            "audio_chunks_ducked": self._audio_chunks_ducked,
            "frames_sent": self._frames_sent,
            "frames_dropped_unchanged": self._frames_dropped_unchanged,
            "frames_dropped_rate_limit": self._frames_dropped_rate_limit,
            "frames_dropped_paused": self._frames_dropped_paused,
            "wake_paused": self._wake_paused,
        }

    def _resolve_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = self._client_factory()
            return self._client
        raise RuntimeError("DuplexLiveSession requires a client or client_factory.")

    def build_request_kwargs(self) -> dict[str, Any]:
        """Return SDK-accurate kwargs passed to client.aio.interactions.create(...)."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "api_version": self.api_version,
            "store": False,
            "generation_config": build_duplex_generation_config(
                thinking_level=self.thinking_level,
                idle_timeout_seconds=self.idle_timeout_seconds,
                voice_name=self.voice_name,
            ),
        }
        if self.system_instruction:
            kwargs["system_instruction"] = self.system_instruction
        if self.tools:
            converted = normalize_interaction_tools(self.tools)
            if converted:
                kwargs["tools"] = converted
        return kwargs

    async def connect_interaction(self, interaction_id: str, *, timeout: float = 30.0) -> Any:
        """Connect to an existing live interaction WebSocket pinned to api_version='v1beta'."""
        client = self._resolve_client()
        return client.aio.interactions.connect(
            interaction_id,
            api_version=self.api_version,
            timeout=timeout,
        )

    async def create_auth_token(self, **kwargs: Any) -> Any:
        """Create an interaction ephemeral auth token pinned to api_version='v1beta'."""
        client = self._resolve_client()
        kwargs.setdefault("api_version", self.api_version)
        res = client.aio.interactions.auth_tokens.create(**kwargs)
        if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
            return await res
        return res

    async def open(self) -> "DuplexLiveSession":
        """Open the duplex interaction session and pause local wake-word listener."""
        if self._session is not None:
            return self
        client = self._resolve_client()
        kwargs = self.build_request_kwargs()
        logger.info("Opening duplex session model=%s store=False", self.model)
        if self._on_wake_pause is not None:
            with contextlib.suppress(Exception):
                self._on_wake_pause()
                self._wake_paused = True

        result = client.aio.interactions.create(**kwargs)
        if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
            self._session = await result
        else:
            self._session = result
        self._closed = False
        self._completed = False
        self._last_activity = time.monotonic()
        return self

    async def __aenter__(self) -> "DuplexLiveSession":
        return await self.open()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.complete(reason="context_exit")

    async def send_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/opus",
        *,
        allow_when_ducked: bool = False,
    ) -> bool:
        """Send WebRTC Opus audio (or PCM fallback) over the duplex session with mic ducking."""
        if self._closed or self._session is None or not audio_bytes:
            return False
        if not allow_when_ducked and self.should_duck_mic():
            self._audio_chunks_ducked += 1
            return False
        self._last_activity = time.monotonic()
        self._audio_chunks_sent += 1
        if hasattr(self._session, "send_audio"):
            await self._session.send_audio(audio_bytes, mime_type=mime_type)
            return True
        if hasattr(self._session, "send_realtime_input"):
            await self._session.send_realtime_input(
                audio=types.Blob(data=audio_bytes, mime_type=mime_type)
            )
            return True
        if hasattr(self._session, "send"):
            await self._session.send({"type": "audio", "data": audio_bytes, "mime_type": mime_type})
            return True
        return False

    async def send_silence_frame(self, mime_type: str = "audio/pcm;rate=16000") -> bool:
        """Send a 16 kHz zero-PCM keepalive silence frame during pauses or tool execution."""
        return await self.send_audio(
            SILENCE_ZERO_PCM_BYTES,
            mime_type=mime_type,
            allow_when_ducked=True,
        )

    async def send_realtime_input(self, **kwargs: Any) -> Any:
        """Compatibility wrapper mirroring AsyncSession.send_realtime_input."""
        if self._closed or self._session is None:
            return None
        audio = kwargs.get("audio")
        video = kwargs.get("video")
        if audio is not None:
            data = getattr(audio, "data", audio)
            mime = getattr(audio, "mime_type", "audio/opus")
            if isinstance(data, (bytes, bytearray)):
                return await self.send_audio(bytes(data), mime_type=mime)
        if video is not None:
            data = getattr(video, "data", video)
            mime = getattr(video, "mime_type", "image/jpeg")
            if isinstance(data, (bytes, bytearray)):
                return await self.send_frame(bytes(data), changed=True, mime_type=mime)
        if kwargs.get("audio_stream_end") and hasattr(self._session, "send_realtime_input"):
            return await self._session.send_realtime_input(audio_stream_end=True)
        return None

    async def send_frame(
        self,
        frame_bytes: bytes,
        *,
        changed: bool = True,
        mime_type: str = "image/jpeg",
        now: float | None = None,
    ) -> bool:
        """Send a diff-gated scoped frame capped at 1 FPS and <= 48 KiB over DataChannel."""
        if self._closed or self._session is None or not frame_bytes:
            return False
        if self._video_paused:
            self._frames_dropped_paused += 1
            return False
        if not changed:
            self._frames_dropped_unchanged += 1
            return False
        ts = time.monotonic() if now is None else now
        min_interval = 1.0 / self.max_frame_fps
        if self._last_frame_ts > 0.0 and (ts - self._last_frame_ts) < min_interval:
            self._frames_dropped_rate_limit += 1
            return False
        payload = (
            compress_frame_under_budget(frame_bytes, max_bytes=self.max_frame_bytes)
            if mime_type == "image/jpeg"
            else frame_bytes
        )
        self._last_frame_ts = ts
        self._last_activity = ts
        self._frames_sent += 1
        if hasattr(self._session, "send_video"):
            await self._session.send_video(payload, mime_type=mime_type)
            return True
        if hasattr(self._session, "send_realtime_input"):
            await self._session.send_realtime_input(
                video=types.Blob(data=payload, mime_type=mime_type)
            )
            return True
        if hasattr(self._session, "send"):
            await self._session.send({"type": "video", "data": payload, "mime_type": mime_type})
            return True
        return False

    async def send_tool_response(
        self,
        function_responses: list[Any],
        *,
        scheduling: str = "SILENT",
    ) -> bool:
        """Send DataChannel tool responses with optional scheduling metadata."""
        if self._closed or self._session is None:
            return False
        self._last_activity = time.monotonic()
        sched_val: Any = scheduling
        if hasattr(types, "FunctionResponseScheduling"):
            enum_cls = types.FunctionResponseScheduling
            key = scheduling.upper()
            if hasattr(enum_cls, key):
                sched_val = getattr(enum_cls, key)
        normalized: list[Any] = []
        for fr in function_responses:
            if isinstance(fr, types.FunctionResponse) and getattr(fr, "scheduling", None) is None:
                try:
                    normalized.append(fr.model_copy(update={"scheduling": sched_val}))
                    continue
                except Exception:
                    pass
            normalized.append(fr)
        if hasattr(self._session, "send_tool_response"):
            import inspect

            fn = self._session.send_tool_response
            try:
                sig = inspect.signature(fn)
                accepts_scheduling = "scheduling" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_scheduling = False
            if accepts_scheduling:
                await fn(function_responses=normalized, scheduling=scheduling)
            else:
                await fn(function_responses=normalized)
            return True
        if hasattr(self._session, "send"):
            await self._session.send(
                {
                    "type": "tool_response",
                    "scheduling": scheduling,
                    "function_responses": normalized,
                }
            )
            return True
        return False

    async def send_client_content(self, *, turns: Any, turn_complete: bool = True) -> bool:
        """Send discrete text turn if supported by the underlying duplex channel."""
        if self._closed or self._session is None:
            return False
        self._last_activity = time.monotonic()
        if hasattr(self._session, "send_client_content"):
            await self._session.send_client_content(turns=turns, turn_complete=turn_complete)
            return True
        if hasattr(self._session, "send"):
            await self._session.send({"type": "text", "turns": turns, "turn_complete": turn_complete})
            return True
        return False

    async def receive(self) -> AsyncIterator[Any]:
        """Yield events from the underlying duplex stream; completes immediately on media.standby."""
        if self._session is None or self._closed:
            return
        source = (
            self._session.receive()
            if hasattr(self._session, "receive")
            else self._session
        )
        async for item in source:
            if self._closed:
                break
            if _is_standby_idle_event(item):
                logger.info("Received media.standby idle_timeout; completing duplex session")
                await self.complete(reason="session_idle_timeout")
                break
            yield item

    async def complete(self, reason: str = "task_complete") -> None:
        """Immediately complete and close the duplex session to stop idle billing."""
        if self._completed and self._closed:
            return
        self._completed = True
        self._closed = True
        self._close_reason = reason
        session = self._session
        self._session = None
        if session is not None:
            if hasattr(session, "complete"):
                with contextlib.suppress(Exception):
                    res = session.complete()
                    if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                        await res
            elif hasattr(session, "close"):
                with contextlib.suppress(Exception):
                    res = session.close()
                    if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                        await res
        if self._wake_paused and self._on_wake_resume is not None:
            with contextlib.suppress(Exception):
                self._on_wake_resume()
            self._wake_paused = False
        logger.info("Duplex session completed reason=%s", reason)

    async def close(self, reason: str = "closed") -> None:
        """Alias for complete() so legacy callers always terminate idle billing."""
        await self.complete(reason=reason)
