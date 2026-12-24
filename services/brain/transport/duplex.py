"""Full-duplex WebRTC transport for gemini-live-duplex-1 via client.aio.interactions.create."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from google.genai import types

logger = logging.getLogger("yoo_brain.transport.duplex")

DEFAULT_DUPLEX_MODEL = "gemini-live-duplex-1"
DEFAULT_IDLE_TIMEOUT_SECONDS = 15
DEFAULT_MAX_FRAME_FPS = 1.0


def build_duplex_generation_config(
    *,
    thinking_level: str = "low",
    idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT_SECONDS,
    voice_name: str | None = None,
) -> dict[str, Any]:
    """Build generation_config payload for gemini-live-duplex-1."""
    audio_config: dict[str, Any] = {
        "standby_config": {
            "idle_timeout_seconds": max(5, int(idle_timeout_seconds)),
        }
    }
    if voice_name:
        audio_config["voice_name"] = voice_name
    return {
        "thinking_level": thinking_level,
        "audio_config": audio_config,
    }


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
        thinking_level: str = "low",
        on_wake_pause: Callable[[], Any] | None = None,
        on_wake_resume: Callable[[], Any] | None = None,
    ) -> None:
        self._client = client
        self._client_factory = client_factory
        self.model = model
        self.system_instruction = system_instruction
        self.tools = [_annotate_non_blocking_tool(t) for t in (tools or [])]
        self.voice_name = voice_name
        self.idle_timeout_seconds = max(5, int(idle_timeout_seconds))
        self.max_frame_fps = max(0.1, min(1.0, float(max_frame_fps)))
        self.thinking_level = thinking_level
        self._on_wake_pause = on_wake_pause
        self._on_wake_resume = on_wake_resume

        self._session: Any = None
        self._closed = False
        self._completed = False
        self._close_reason: str | None = None
        self._last_frame_ts = 0.0
        self._last_activity = time.monotonic()
        self._audio_chunks_sent = 0
        self._frames_sent = 0
        self._frames_dropped_unchanged = 0
        self._frames_dropped_rate_limit = 0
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
    def stats(self) -> dict[str, Any]:
        return {
            "transport_mode": self.transport_mode,
            "model": self.model,
            "completed": self._completed,
            "close_reason": self._close_reason,
            "audio_chunks_sent": self._audio_chunks_sent,
            "frames_sent": self._frames_sent,
            "frames_dropped_unchanged": self._frames_dropped_unchanged,
            "frames_dropped_rate_limit": self._frames_dropped_rate_limit,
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
        """Return kwargs passed to client.aio.interactions.create(...)."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "store": False,
            "generation_config": build_duplex_generation_config(
                thinking_level=self.thinking_level,
                idle_timeout_seconds=self.idle_timeout_seconds,
                voice_name=self.voice_name,
            ),
            "stream": True,
        }
        if self.system_instruction:
            kwargs["system_instruction"] = self.system_instruction
        if self.tools:
            kwargs["tools"] = self.tools
        return kwargs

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

    async def send_audio(self, audio_bytes: bytes, mime_type: str = "audio/opus") -> bool:
        """Send WebRTC Opus audio (or PCM fallback) over the duplex session."""
        if self._closed or self._session is None or not audio_bytes:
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
        """Send a diff-gated scoped frame capped at 1 FPS."""
        if self._closed or self._session is None or not frame_bytes:
            return False
        if not changed:
            self._frames_dropped_unchanged += 1
            return False
        ts = time.monotonic() if now is None else now
        min_interval = 1.0 / self.max_frame_fps
        if self._last_frame_ts > 0.0 and (ts - self._last_frame_ts) < min_interval:
            self._frames_dropped_rate_limit += 1
            return False
        self._last_frame_ts = ts
        self._last_activity = ts
        self._frames_sent += 1
        if hasattr(self._session, "send_video"):
            await self._session.send_video(frame_bytes, mime_type=mime_type)
            return True
        if hasattr(self._session, "send_realtime_input"):
            await self._session.send_realtime_input(
                video=types.Blob(data=frame_bytes, mime_type=mime_type)
            )
            return True
        if hasattr(self._session, "send"):
            await self._session.send({"type": "video", "data": frame_bytes, "mime_type": mime_type})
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
        if hasattr(self._session, "send_tool_response"):
            await self._session.send_tool_response(function_responses=function_responses)
            return True
        if hasattr(self._session, "send"):
            await self._session.send(
                {
                    "type": "tool_response",
                    "scheduling": scheduling,
                    "function_responses": function_responses,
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
        """Yield events from the underlying duplex stream."""
        if self._session is None or self._closed:
            return
        if hasattr(self._session, "receive"):
            async for item in self._session.receive():
                if self._closed:
                    break
                yield item
        elif hasattr(self._session, "__aiter__"):
            async for item in self._session:
                if self._closed:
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
