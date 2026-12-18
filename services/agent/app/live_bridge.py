"""Bidirectional Gemini Multimodal Live API WebSocket bridge (16kHz PCM in / 24kHz PCM out)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from google.genai import types

from app.config import config_manager
from app.safety import safety_controller
from app.tools.os_control import AGENT_TOOLS, execute_tool_call
from app.tools.screen import capture_screen

YOO_SYSTEM_PROMPT = """You are Yoo, an autonomous desktop OS assistant with a calm, warm, slightly witty, and concise conversational voice ("Sky"-style).

Core behavior:
- Speak in short, natural bursts suitable for real-time voice conversation. Avoid long lists or markdown formatting when speaking.
- When asked to perform a desktop task, give a brief spoken cue (e.g., "On it, opening that now."), execute the necessary OS tools (screen_capture, locate_and_click, mouse_action, keyboard_action, shell_command, browser_control), and verify the result.
- Follow the Observe -> Plan -> Act -> Verify loop: capture or inspect the screen when you need visual context, act, and check the outcome.
- Never run destructive commands without user confirmation. If a tool reports that confirmation is required, ask the user clearly and wait for their go-ahead.
- Respect interruptions immediately."""

_APPROVE_RE = re.compile(r"\b(yes|yeah|yep|go ahead|confirm|proceed|do it|approved?)\b", re.IGNORECASE)
_DENY_RE = re.compile(r"\b(no|nope|cancel|stop|abort|don't|deny)\b", re.IGNORECASE)


class LiveSessionBridge:
    """Bridges a frontend WebSocket client with a Gemini Live API session."""

    def __init__(self, websocket: WebSocket) -> None:
        self.ws = websocket
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._screen_share = False
        self._gemini_session: Any = None

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        async with self._send_lock:
            try:
                await self.ws.send_text(json.dumps(payload))
            except Exception:
                self._closed = True

    async def send_audio_bytes(self, pcm_24k: bytes) -> None:
        if self._closed or not pcm_24k:
            return
        async with self._send_lock:
            try:
                await self.ws.send_bytes(pcm_24k)
            except Exception:
                self._closed = True

    async def _on_kill_switch(self) -> None:
        self._closed = True
        await self.send_json({"type": "killed", "message": "Global kill switch activated."})
        if self._gemini_session is not None:
            with contextlib.suppress(Exception):
                await self._gemini_session.close()
        with contextlib.suppress(Exception):
            await self.ws.close(code=1000, reason="Kill switch activated")

    def _build_live_config(self) -> types.LiveConnectConfig:
        s = config_manager.settings
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=s.voice_name)
                )
            ),
            system_instruction=YOO_SYSTEM_PROMPT,
            tools=[AGENT_TOOLS],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )

    async def run(self) -> None:
        await self.ws.accept()
        safety_controller.reset_kill_switch()
        safety_controller.register_kill_listener(self._on_kill_switch)

        try:
            client = config_manager.get_client()
        except RuntimeError as exc:
            await self.send_json({"type": "error", "message": str(exc)})
            await self.ws.close(code=1008)
            safety_controller.unregister_kill_listener(self._on_kill_switch)
            return

        live_model = config_manager.settings.live_model
        live_config = self._build_live_config()

        try:
            async with client.aio.live.connect(model=live_model, config=live_config) as session:
                self._gemini_session = session
                await self.send_json(
                    {
                        "type": "session_ready",
                        "model": live_model,
                        "voice": config_manager.settings.voice_name,
                    }
                )
                await self.send_json({"type": "orb_state", "state": "listening"})

                tasks = [
                    asyncio.create_task(self._client_to_gemini(session), name="client_to_gemini"),
                    asyncio.create_task(self._gemini_to_client(session), name="gemini_to_client"),
                    asyncio.create_task(self._screen_stream_loop(session), name="screen_stream"),
                ]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                for task in done:
                    if not task.cancelled() and task.exception():
                        raise task.exception()
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            await self.send_json({"type": "error", "message": f"Live session error: {exc}"})
        finally:
            self._closed = True
            self._gemini_session = None
            safety_controller.unregister_kill_listener(self._on_kill_switch)
            with contextlib.suppress(Exception):
                await self.send_json({"type": "orb_state", "state": "idle"})

    async def _client_to_gemini(self, session: Any) -> None:
        while not self._closed:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                pcm_chunk: bytes = message["bytes"]
                if pcm_chunk:
                    await session.send_realtime_input(
                        audio=types.Blob(data=pcm_chunk, mime_type="audio/pcm;rate=16000")
                    )
            elif message.get("text") is not None:
                data = json.loads(message["text"])
                msg_type = data.get("type")

                if msg_type == "text":
                    text = (data.get("text") or "").strip()
                    if text:
                        await self.send_json({"type": "transcript", "role": "user", "text": text})
                        await self._maybe_resolve_voice_confirmation(text)
                        await session.send_client_content(
                            turns=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
                            turn_complete=True,
                        )
                elif msg_type == "screen_share":
                    self._screen_share = bool(data.get("enabled", False))
                    await self.send_json({"type": "screen_share_state", "enabled": self._screen_share})
                elif msg_type == "confirm":
                    action_id = data.get("action_id", "")
                    approved = bool(data.get("approved", False))
                    safety_controller.resolve_confirmation(action_id, approved)
                elif msg_type == "audio_end":
                    await session.send_realtime_input(audio_stream_end=True)

    async def _maybe_resolve_voice_confirmation(self, transcript: str) -> None:
        if _APPROVE_RE.search(transcript):
            safety_controller.resolve_latest_by_voice(True)
        elif _DENY_RE.search(transcript):
            safety_controller.resolve_latest_by_voice(False)

    async def _gemini_to_client(self, session: Any) -> None:
        async for response in session.receive():
            if self._closed or safety_controller.is_killed:
                break

            sc = response.server_content
            if sc is not None:
                if sc.interrupted:
                    await self.send_json({"type": "interrupted"})
                    await self.send_json({"type": "orb_state", "state": "listening"})

                if sc.input_transcription and sc.input_transcription.text:
                    text = sc.input_transcription.text
                    await self.send_json({"type": "transcript", "role": "user", "text": text})
                    await self._maybe_resolve_voice_confirmation(text)

                if sc.output_transcription and sc.output_transcription.text:
                    await self.send_json(
                        {"type": "transcript", "role": "assistant", "text": sc.output_transcription.text}
                    )

                if sc.model_turn and sc.model_turn.parts:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            await self.send_json({"type": "orb_state", "state": "speaking"})
                            await self.send_audio_bytes(part.inline_data.data)
                        elif part.text:
                            await self.send_json(
                                {"type": "transcript", "role": "assistant", "text": part.text}
                            )

                if sc.turn_complete:
                    await self.send_json({"type": "turn_complete"})
                    await self.send_json({"type": "orb_state", "state": "listening"})

            if response.tool_call and response.tool_call.function_calls:
                await self.send_json({"type": "orb_state", "state": "thinking"})
                fn_responses: list[types.FunctionResponse] = []

                for fc in response.tool_call.function_calls:
                    fc_name = fc.name or ""
                    fc_args = dict(fc.args or {})
                    await self.send_json(
                        {
                            "type": "tool_call",
                            "id": fc.id,
                            "name": fc_name,
                            "args": fc_args,
                        }
                    )
                    result = await execute_tool_call(fc_name, fc_args, notify_ui=self.send_json)
                    await self.send_json(
                        {
                            "type": "tool_result",
                            "id": fc.id,
                            "name": fc_name,
                            "result": result,
                        }
                    )
                    fn_responses.append(
                        types.FunctionResponse(
                            id=fc.id,
                            name=fc_name,
                            response={"result": result},
                        )
                    )

                await session.send_tool_response(function_responses=fn_responses)

    async def _screen_stream_loop(self, session: Any) -> None:
        while not self._closed:
            fps = max(0.2, min(5.0, config_manager.settings.screen_stream_fps))
            await asyncio.sleep(1.0 / fps)
            if not self._screen_share or self._closed:
                continue
            try:
                frame = await asyncio.to_thread(capture_screen, 1024, 65)
                await session.send_realtime_input(
                    video=types.Blob(data=frame.jpeg_bytes, mime_type="image/jpeg")
                )
                await self.send_json(
                    {
                        "type": "screen_preview",
                        "image_base64": frame.to_base64(),
                        "width": frame.width,
                        "height": frame.height,
                    }
                )
            except Exception:
                # Gracefully skip frame if display is unavailable
                pass
