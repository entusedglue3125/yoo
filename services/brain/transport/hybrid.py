"""Hybrid Live transport for gemini-live-1 (mid-session text turns + AV + NON_BLOCKING/SILENT tools)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from google.genai import types

from transport.duplex import (
    MAX_DATACHANNEL_FRAME_BYTES,
    SILENCE_ZERO_PCM_BYTES,
    compress_frame_under_budget,
)

logger = logging.getLogger("yoo_brain.transport.hybrid")

DEFAULT_HYBRID_MODEL = "gemini-live-1"
DEFAULT_API_VERSION = "v1beta"
DEFAULT_MAX_FRAME_FPS = 1.0
_VALID_BIDI_THINKING_LEVELS = frozenset({"MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"})


def normalize_bidi_thinking_level(level: str | None) -> str:
    """Normalize thinking_level to UPPERCASE for BidiGenerateContent (client.aio.live.connect)."""
    cand = (level or "LOW").strip().upper()
    return cand if cand in _VALID_BIDI_THINKING_LEVELS else "LOW"


def mark_tools_non_blocking(tools: list[Any] | None) -> list[Any]:
    """Return a copy of tool definitions with FunctionDeclaration.behavior='NON_BLOCKING'."""
    if not tools:
        return []
    if not hasattr(types, "Behavior"):
        return list(tools)
    out: list[Any] = []
    for tool in tools:
        decls = getattr(tool, "function_declarations", None)
        if not decls:
            out.append(tool)
            continue
        updated_decls: list[Any] = []
        for fd in decls:
            try:
                updated_decls.append(fd.model_copy(update={"behavior": types.Behavior.NON_BLOCKING}))
            except Exception:
                updated_decls.append(fd)
        try:
            out.append(tool.model_copy(update={"function_declarations": updated_decls}))
        except Exception:
            out.append(tool)
    return out


def _resolve_scheduling(scheduling: str) -> Any:
    """Resolve scheduling enum value with string fallback."""
    if hasattr(types, "FunctionResponseScheduling"):
        enum_cls = types.FunctionResponseScheduling
        key = scheduling.upper()
        if hasattr(enum_cls, key):
            return getattr(enum_cls, key)
    return scheduling


class HybridLiveSession:
    """Hybrid Live session for gemini-live-1.

    Supports mid-session discrete text turns alongside live AV streaming,
    registers UI tools with ``behavior="NON_BLOCKING"``, and sends
    ``FunctionResponse(..., scheduling="SILENT")`` for routine actions.
    """

    transport_mode = "hybrid"

    def __init__(
        self,
        *,
        client: Any = None,
        client_factory: Callable[[], Any] | None = None,
        model: str = DEFAULT_HYBRID_MODEL,
        config: Any = None,
        system_instruction: str = "",
        tools: list[Any] | None = None,
        voice_name: str = "Aoede",
        thinking_level: str | None = "LOW",
        api_version: str = DEFAULT_API_VERSION,
        max_frame_fps: float = DEFAULT_MAX_FRAME_FPS,
        max_frame_bytes: int = MAX_DATACHANNEL_FRAME_BYTES,
        enable_mic_ducking: bool = False,
        mic_duck_hangover_seconds: float = 0.25,
        on_wake_pause: Callable[[], Any] | None = None,
        on_wake_resume: Callable[[], Any] | None = None,
    ) -> None:
        self._client = client
        self._client_factory = client_factory
        self.model = model
        self.api_version = api_version
        self.thinking_level = normalize_bidi_thinking_level(thinking_level) if thinking_level is not None else None
        self.system_instruction = system_instruction
        self.tools = mark_tools_non_blocking(tools)
        self.voice_name = voice_name
        self.max_frame_fps = max(0.1, min(1.0, float(max_frame_fps)))
        self.max_frame_bytes = max(4096, int(max_frame_bytes))
        self.enable_mic_ducking = bool(enable_mic_ducking)
        self.mic_duck_hangover_seconds = max(0.0, float(mic_duck_hangover_seconds))
        self._on_wake_pause = on_wake_pause
        self._on_wake_resume = on_wake_resume
        self._explicit_config = config

        self._session_cm: Any = None
        self._session: Any = None
        self._closed = False
        self._close_reason: str | None = None
        self._video_paused = False
        self._playback_active = False
        self._last_playback_end_ts = 0.0
        self._last_frame_ts = 0.0
        self._last_frame_bytes: bytes | None = None
        self._last_frame_mime: str = "image/jpeg"
        self._last_activity = time.monotonic()
        self._text_turns_sent = 0
        self._tool_responses_sent = 0
        self._wake_paused = False

    @property
    def video_paused(self) -> bool:
        return self._video_paused

    @property
    def is_playback_active(self) -> bool:
        return self._playback_active

    def set_playback_active(self, active: bool, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        if self._playback_active and not active:
            self._last_playback_end_ts = ts
        self._playback_active = bool(active)

    def should_duck_mic(self, *, now: float | None = None) -> bool:
        if not self.enable_mic_ducking:
            return False
        if self._playback_active:
            return True
        if self._last_playback_end_ts <= 0.0 or self.mic_duck_hangover_seconds <= 0.0:
            return False
        ts = time.monotonic() if now is None else now
        return (ts - self._last_playback_end_ts) < self.mic_duck_hangover_seconds

    async def set_video_paused(self, paused: bool) -> None:
        self._video_paused = bool(paused)

    @property
    def is_open(self) -> bool:
        return self._session is not None and not self._closed

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "transport_mode": self.transport_mode,
            "model": self.model,
            "close_reason": self._close_reason,
            "text_turns_sent": self._text_turns_sent,
            "tool_responses_sent": self._tool_responses_sent,
            "wake_paused": self._wake_paused,
        }

    def _resolve_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = self._client_factory()
            return self._client
        raise RuntimeError("HybridLiveSession requires a client or client_factory.")

    def _build_live_config(self) -> Any:
        if self._explicit_config is not None:
            if (
                self.thinking_level is not None
                and getattr(self._explicit_config, "thinking_config", None) is None
                and hasattr(types, "ThinkingConfig")
                and hasattr(types, "ThinkingLevel")
            ):
                enum_val = getattr(types.ThinkingLevel, self.thinking_level, types.ThinkingLevel.LOW)
                thinking_cfg = types.ThinkingConfig(thinking_level=enum_val)
                if hasattr(self._explicit_config, "model_copy"):
                    return self._explicit_config.model_copy(update={"thinking_config": thinking_cfg})
            return self._explicit_config
        cfg_kwargs: dict[str, Any] = {
            "response_modalities": [types.Modality.AUDIO],
            "speech_config": types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice_name)
                )
            ),
            "system_instruction": self.system_instruction,
            "tools": self.tools or None,
            "input_audio_transcription": types.AudioTranscriptionConfig(),
            "output_audio_transcription": types.AudioTranscriptionConfig(),
        }
        if (
            self.thinking_level is not None
            and hasattr(types, "ThinkingConfig")
            and hasattr(types, "ThinkingLevel")
        ):
            enum_val = getattr(types.ThinkingLevel, self.thinking_level, types.ThinkingLevel.LOW)
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=enum_val)
        return types.LiveConnectConfig(**cfg_kwargs)

    async def open(self) -> "HybridLiveSession":
        if self._session is not None:
            return self
        client = self._resolve_client()
        config = self._build_live_config()
        logger.info("Opening hybrid session model=%s", self.model)
        if self._on_wake_pause is not None:
            with contextlib.suppress(Exception):
                self._on_wake_pause()
                self._wake_paused = True

        cm = client.aio.live.connect(model=self.model, config=config)
        if hasattr(cm, "__aenter__"):
            self._session_cm = cm
            self._session = await cm.__aenter__()
        elif asyncio.iscoroutine(cm) or hasattr(cm, "__await__"):
            self._session = await cm
        else:
            self._session = cm
        self._closed = False
        self._last_activity = time.monotonic()
        return self

    async def __aenter__(self) -> "HybridLiveSession":
        return await self.open()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close(reason="context_exit")

    async def send_text(
        self,
        text: str,
        *,
        turn_complete: bool = True,
        image_bytes: bytes | None = None,
        mime_type: str = "image/jpeg",
        include_last_frame: bool = False,
    ) -> bool:
        """Send a discrete mid-session text turn alongside active AV streaming.

        Optionally attaches ``image_bytes`` (or the most recent frame when
        ``include_last_frame=True``) inline inside ``Content.parts`` so the model
        reliably sees the frame on the exact turn instead of racing ahead of
        ``send_realtime_input(video=...)``.
        """
        cleaned = (text or "").strip()
        if not cleaned or self._closed or self._session is None:
            return False
        self._last_activity = time.monotonic()
        self._text_turns_sent += 1
        parts: list[types.Part] = []
        img_data = image_bytes if image_bytes is not None else (self._last_frame_bytes if include_last_frame else None)
        img_mime = mime_type if image_bytes is not None else self._last_frame_mime
        if img_data:
            payload = (
                compress_frame_under_budget(img_data, max_bytes=self.max_frame_bytes)
                if img_mime == "image/jpeg"
                else img_data
            )
            parts.append(types.Part.from_bytes(data=payload, mime_type=img_mime))
        parts.append(types.Part.from_text(text=cleaned))
        turns = types.Content(role="user", parts=parts)
        await self._session.send_client_content(turns=turns, turn_complete=turn_complete)
        return True

    async def send_client_content(self, *, turns: Any, turn_complete: bool = True) -> bool:
        if self._closed or self._session is None:
            return False
        self._last_activity = time.monotonic()
        self._text_turns_sent += 1
        await self._session.send_client_content(turns=turns, turn_complete=turn_complete)
        return True

    async def send_audio(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/pcm;rate=16000",
        *,
        allow_when_ducked: bool = False,
    ) -> bool:
        if self._closed or self._session is None or not audio_bytes:
            return False
        if not allow_when_ducked and self.should_duck_mic():
            return False
        self._last_activity = time.monotonic()
        await self._session.send_realtime_input(
            audio=types.Blob(data=audio_bytes, mime_type=mime_type)
        )
        return True

    async def send_silence_frame(self, mime_type: str = "audio/pcm;rate=16000") -> bool:
        return await self.send_audio(
            SILENCE_ZERO_PCM_BYTES,
            mime_type=mime_type,
            allow_when_ducked=True,
        )

    async def send_frame(
        self,
        frame_bytes: bytes,
        *,
        changed: bool = True,
        mime_type: str = "image/jpeg",
        now: float | None = None,
    ) -> bool:
        if self._closed or self._session is None or not frame_bytes or not changed or self._video_paused:
            return False
        ts = time.monotonic() if now is None else now
        min_interval = 1.0 / self.max_frame_fps
        if self._last_frame_ts > 0.0 and (ts - self._last_frame_ts) < min_interval:
            return False
        payload = (
            compress_frame_under_budget(frame_bytes, max_bytes=self.max_frame_bytes)
            if mime_type == "image/jpeg"
            else frame_bytes
        )
        self._last_frame_ts = ts
        self._last_frame_bytes = payload
        self._last_frame_mime = mime_type
        self._last_activity = ts
        await self._session.send_realtime_input(
            video=types.Blob(data=payload, mime_type=mime_type)
        )
        return True

    async def send_realtime_input(self, **kwargs: Any) -> Any:
        if self._closed or self._session is None:
            return None
        self._last_activity = time.monotonic()
        return await self._session.send_realtime_input(**kwargs)

    async def send_tool_response(
        self,
        function_responses: list[Any],
        *,
        scheduling: str = "SILENT",
    ) -> bool:
        """Send FunctionResponse batch, defaulting routine actions to scheduling='SILENT'."""
        if self._closed or self._session is None:
            return False
        self._last_activity = time.monotonic()
        sched_val = _resolve_scheduling(scheduling)
        normalized: list[Any] = []
        for fr in function_responses:
            if isinstance(fr, types.FunctionResponse) and getattr(fr, "scheduling", None) is None:
                try:
                    normalized.append(fr.model_copy(update={"scheduling": sched_val}))
                    continue
                except Exception:
                    pass
            normalized.append(fr)
        self._tool_responses_sent += len(normalized)
        await self._session.send_tool_response(function_responses=normalized)
        return True

    def build_function_response(
        self,
        *,
        call_id: str | None,
        name: str,
        result: Any,
        scheduling: str = "SILENT",
    ) -> types.FunctionResponse:
        kwargs: dict[str, Any] = {
            "id": call_id,
            "name": name,
            "response": {"result": result},
        }
        if hasattr(types, "FunctionResponseScheduling"):
            kwargs["scheduling"] = _resolve_scheduling(scheduling)
        return types.FunctionResponse(**kwargs)

    async def receive(self) -> AsyncIterator[Any]:
        if self._session is None or self._closed:
            return
        async for item in self._session.receive():
            if self._closed:
                break
            yield item

    async def complete(self, reason: str = "task_complete") -> None:
        await self.close(reason=reason)

    async def close(self, reason: str = "closed") -> None:
        if self._closed:
            return
        self._closed = True
        self._close_reason = reason
        cm = self._session_cm
        session = self._session
        self._session_cm = None
        self._session = None
        if cm is not None:
            with contextlib.suppress(Exception):
                await cm.__aexit__(None, None, None)
        elif session is not None and hasattr(session, "close"):
            with contextlib.suppress(Exception):
                res = session.close()
                if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                    await res
        if self._wake_paused and self._on_wake_resume is not None:
            with contextlib.suppress(Exception):
                self._on_wake_resume()
            self._wake_paused = False
        logger.info("Hybrid session closed reason=%s", reason)
