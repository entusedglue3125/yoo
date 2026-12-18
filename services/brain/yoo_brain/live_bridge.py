"""Bidirectional Gemini Multimodal Live API WebSocket bridge (16kHz PCM in / 24kHz PCM out)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from google.genai import types

from yoo_brain.actuation import execute_gui_action, get_cursor_position
from yoo_brain.config import ConfigUpdateRequest, EXECUTION_MODES, config_manager
from yoo_brain.engine import event_hub, freefall_engine
from yoo_brain.grounding import hybrid_find, locate_and_click
from yoo_brain.perception import observe_screen
from yoo_brain.safety import safety_controller
from yoo_brain.screen import screen_stream
from yoo_brain.wake_word import wake_word_service

logger = logging.getLogger("yoo_brain.live")

YOO_LIVE_SYSTEM_PROMPT = """You are Yoo, a real-time voice-and-screen OS agent living inside a Dynamic Notch at the top of the user's screen.

Core behavior:
- Speak in brief, natural, calm conversational bursts. Never read out long lists or markdown.
- You can inspect the screen, find elements, execute desktop workflows through the active mode (Dry-Run, Background, Drive, or Guide), or switch modes.
- Before running desktop actions, give a short spoken cue ("On it.") and use the fastest direct tool:
  - Use `yoo_open_url` directly to open websites or web searches.
  - Use `yoo_shell` directly for terminal commands or launching desktop apps.
  - Use `yoo_locate_and_click` for accurate Set-of-Mark ID clicking on any visible UI button, link, or video thumbnail on the locked display/window.
  - Use `yoo_run_task` directly for multi-step UI tasks (selecting and copying sentences, drag-and-drop, scrolling to find items, pasting into another window).
  - Or call `yoo_observe_screen` (returns current `cursor: {x, y}`, `monitor`, and numbered Set-of-Mark `elements`) followed by `yoo_execute_gui_action`:
    - Always check `cursor: {x, y}` before nudging relative to the pointer.
    - For scrolling, pass `action="scroll"` with `dy` (`dy < 0` scrolls down, `dy > 0` scrolls up) and optional `x, y` inside the target pane; never use `click` to scroll.
    - For dragging or drag-selecting text, pass `action="drag"`, `x`, `y`, `end_x`, `end_y`, then `action="hotkey"`, `keys=["ctrl", "c"]` to copy.
    - Before pasting (`keys=["ctrl", "v"]`), always click the destination input field first.
- If a confirmation gate pauses an action, tell the user what needs approval and wait for their verbal confirmation ("Yes, go ahead") or Notch click.
- Respect interruptions immediately."""

_APPROVE_RE = re.compile(r"\b(yes|yeah|yep|go ahead|confirm|proceed|do it|approved?)\b", re.IGNORECASE)
_DENY_RE = re.compile(r"\b(no|nope|cancel|stop|abort|don't|deny)\b", re.IGNORECASE)
_CANCEL_TOOL_RE = re.compile(r"\b(stop|abort|cancel)\b", re.IGNORECASE)

LIVE_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="yoo_open_url",
            description="Open a website URL or Google search query directly in the user's browser.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "url": types.Schema(type=types.Type.STRING, description="URL or search query to open."),
                },
                required=["url"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_shell",
            description="Run a shell command or launch an application (subject to safety gate).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "command": types.Schema(type=types.Type.STRING, description="Shell command to execute."),
                },
                required=["command"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_run_task",
            description="Plan and execute a desktop OS task using the two-tier Freefall engine under the active execution mode.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "instruction": types.Schema(type=types.Type.STRING, description="What the user wants done on screen."),
                },
                required=["instruction"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_find",
            description="Locate a UI element on screen via Accessibility Tree + Gemini Vision grounding.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "target": types.Schema(type=types.Type.STRING, description="UI control or text to locate."),
                },
                required=["target"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_act",
            description="Execute a single atomic Freefall command line (e.g. 'click \"Submit\"', 'type \"hello\"', 'press ctrl+c').",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "command": types.Schema(type=types.Type.STRING, description="Atomic command line."),
                },
                required=["command"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_set_mode",
            description="Switch Yoo execution mode between dry_run, background, drive, and guide.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "mode": types.Schema(type=types.Type.STRING, enum=list(EXECUTION_MODES)),
                },
                required=["mode"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_screenshot",
            description="Capture a privacy-masked screenshot and update the Notch preview.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="yoo_locate_and_click",
            description="Capture the locked display/window, detect Set-of-Mark boxes via OmniParser v2, pick element_id, render reticle, and click cleanly with 0px drift.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "target": types.Schema(type=types.Type.STRING, description="Natural-language UI target or Set-of-Mark ID (e.g. 'first video', 'Search bar', '[12]')."),
                    "action": types.Schema(type=types.Type.STRING, description="click, double_click, or right_click"),
                },
                required=["target"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_observe_screen",
            description="Capture X11 display via xcap and run local OmniParser v2 Set-of-Mark detection to list numbered UI elements and (x, y) centers.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="yoo_execute_gui_action",
            description="Execute a structured X11 mouse/keyboard action via native Rust enigo (move, click, double_click, right_click, drag, scroll, type_text, hotkey).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "action": types.Schema(type=types.Type.STRING, description="move, click, double_click, right_click, drag, scroll, type_text, or hotkey"),
                    "x": types.Schema(type=types.Type.INTEGER, description="Target or start X coordinate"),
                    "y": types.Schema(type=types.Type.INTEGER, description="Target or start Y coordinate"),
                    "end_x": types.Schema(type=types.Type.INTEGER, description="Destination X coordinate for drag"),
                    "end_y": types.Schema(type=types.Type.INTEGER, description="Destination Y coordinate for drag"),
                    "dx": types.Schema(type=types.Type.INTEGER, description="Horizontal scroll ticks (+right, -left) or relative X nudge for move"),
                    "dy": types.Schema(type=types.Type.INTEGER, description="Vertical scroll ticks (-down, +up) or relative Y nudge for move"),
                    "button": types.Schema(type=types.Type.STRING, description="Mouse button: left, right, or middle"),
                    "text": types.Schema(type=types.Type.STRING, description="Text to type for type_text, or hotkey combo like 'ctrl+c' / 'return'"),
                    "keys": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Key names for hotkey (e.g. ['ctrl', 'c'], ['ctrl', 'v'], ['return'])",
                    ),
                },
                required=["action"],
            ),
        ),
    ]
)


async def _dispatch_live_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "yoo_open_url":
        url = str(args.get("url", "")).replace('"', '\\"')
        return await freefall_engine.run_single_command(f'open "{url}"')
    if name == "yoo_shell":
        cmd = str(args.get("command", "")).replace('"', '\\"')
        return await freefall_engine.run_single_command(f'shell "{cmd}"')
    if name == "yoo_run_task":
        return await freefall_engine.run_task(instruction=str(args.get("instruction", "")))
    if name == "yoo_find":
        found = await hybrid_find(str(args.get("target", "")))
        if found.found:
            await event_hub.emit(
                {
                    "type": "reticle",
                    "mode": config_manager.settings.execution_mode,
                    "x": found.x,
                    "y": found.y,
                    "bbox": found.bbox,
                    "label": found.label,
                    "duration_ms": 900,
                }
            )
        return found.to_dict()
    if name == "yoo_act":
        return await freefall_engine.run_single_command(str(args.get("command", "")))
    if name == "yoo_set_mode":
        mode = str(args.get("mode", "dry_run"))
        if mode not in EXECUTION_MODES:
            return {"ok": False, "error": f"Invalid mode: {mode}"}
        updated = config_manager.update(ConfigUpdateRequest(execution_mode=mode))  # type: ignore[arg-type]
        await event_hub.emit({"type": "mode_changed", "execution_mode": mode})
        return {"ok": True, "execution_mode": updated.execution_mode}
    if name == "yoo_screenshot":
        frame = await asyncio.to_thread(screen_stream.capture, 1024, 72, True)
        await event_hub.emit(
            {
                "type": "screen_preview",
                "image_base64": frame.to_base64(),
                "width": frame.width,
                "height": frame.height,
                "redacted_count": frame.redacted_count,
            }
        )
        return {
            "ok": True,
            "width": frame.width,
            "height": frame.height,
            "redacted_count": frame.redacted_count,
            "active_window": frame.active_window,
        }
    if name == "yoo_observe_screen":
        obs = await observe_screen(max_captions=14, save_annotated=True, use_omniparser=True)
        all_els = obs.get("elements") or []
        chosen = [
            el for el in all_els if str(el.get("label") or "") != "icon" or (el.get("center") or {}).get("y", 0) > 60
        ][:120]
        compact = [
            {"id": el.get("id"), "type": el.get("type"), "label": str(el.get("label") or "")[:64], "center": el.get("center")}
            for el in chosen
        ]
        return {
            "ok": obs.get("ok", False),
            "device": obs.get("device"),
            "detector_version": obs.get("detector_version"),
            "cursor": obs.get("cursor"),
            "monitor": obs.get("monitor"),
            "capture_rect": obs.get("capture_rect"),
            "element_count": obs.get("element_count", 0),
            "elements": compact,
            "annotated_image_base64": obs.get("annotated_image_base64"),
        }
    if name == "yoo_locate_and_click":
        return await locate_and_click(
            target_description=str(args.get("target", "")),
            action=str(args.get("action") or "click"),
        )
    if name == "yoo_execute_gui_action":
        action_lower = str(args.get("action", "")).lower()
        if action_lower == "move" and (args.get("x") is None or args.get("y") is None) and (args.get("dx") is not None or args.get("dy") is not None):
            cur = await get_cursor_position()
            if cur.get("ok"):
                args = {
                    **args,
                    "x": int(cur["x"]) + int(args.get("dx") or 0),
                    "y": int(cur["y"]) + int(args.get("dy") or 0),
                }
        if config_manager.settings.execution_mode == "dry_run":
            args = {**args, "dry_run": True}
        return await execute_gui_action(args)
    return {"ok": False, "error": f"Unknown tool: {name}"}


class LiveSessionBridge:
    """Bridges Notch UI WebSocket audio/frames with Gemini Live API."""

    def __init__(self, websocket: WebSocket) -> None:
        self.ws = websocket
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._screen_share = False
        self._gemini_session: Any = None
        self._last_activity = time.monotonic()
        self._tool_running = False
        self._tool_task: asyncio.Task[Any] | None = None
        self._tool_queue: asyncio.Queue[list[Any]] = asyncio.Queue()
        self._tool_worker_task: asyncio.Task[Any] | None = None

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
        await self.send_json({"type": "killed", "message": "Double-Esc / Kill switch activated."})
        if self._gemini_session is not None:
            with contextlib.suppress(Exception):
                await self._gemini_session.close()
        with contextlib.suppress(Exception):
            await self.ws.close(code=1000, reason="Kill switch activated")

    def _build_live_config(self) -> types.LiveConnectConfig:
        s = config_manager.settings
        # Note: Do NOT pass enable_affective_dialog=True — gemini-4-live rejects it with APIError 1007.
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=s.voice_name)
                )
            ),
            system_instruction=YOO_LIVE_SYSTEM_PROMPT,
            tools=[LIVE_TOOLS],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )

    async def run(self) -> None:
        await self.ws.accept()
        safety_controller.reset()
        safety_controller.register_kill_listener(self._on_kill_switch)
        wake_word_service.pause()

        try:
            client = config_manager.get_client()
        except RuntimeError as exc:
            await self.send_json({"type": "error", "message": str(exc)})
            await self.ws.close(code=1008)
            safety_controller.unregister_kill_listener(self._on_kill_switch)
            return

        live_model = config_manager.settings.live_model
        live_config = self._build_live_config()
        logger.info("Opening Gemini Live session model=%s voice=%s", live_model, config_manager.settings.voice_name)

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
                await self.send_json({"type": "notch_state", "state": "listening"})

                tasks = [
                    asyncio.create_task(self._client_to_gemini(session), name="client_to_gemini"),
                    asyncio.create_task(self._gemini_to_client(session), name="gemini_to_client"),
                    asyncio.create_task(self._changed_screen_loop(session), name="changed_screen_loop"),
                    asyncio.create_task(self._auto_sleep_loop(session), name="auto_sleep_loop"),
                    asyncio.create_task(self._tool_worker_loop(session), name="tool_worker_loop"),
                ]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in pending:
                    t.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await t
                for t in done:
                    if not t.cancelled() and t.exception():
                        raise t.exception()
        except WebSocketDisconnect:
            logger.info("Live client disconnected")
        except Exception as exc:
            err_msg = str(exc)
            if self._closed or err_msg.startswith("1000 "):
                logger.info("Live session closed normally (%s)", err_msg)
            else:
                logger.warning("Live session error: %s", exc)
                await self.send_json({"type": "error", "message": f"Live session error: {exc}"})
        finally:
            self._closed = True
            if self._tool_task and not self._tool_task.done():
                self._tool_task.cancel()
            self._gemini_session = None
            safety_controller.unregister_kill_listener(self._on_kill_switch)
            wake_word_service.resume()
            with contextlib.suppress(Exception):
                await self.send_json({"type": "notch_state", "state": "idle"})

    async def _client_to_gemini(self, session: Any) -> None:
        while not self._closed:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                pcm_chunk: bytes = message["bytes"]
                if pcm_chunk:
                    samples = np.frombuffer(pcm_chunk, dtype=np.int16)
                    if len(samples) and float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) > 260.0:
                        self._last_activity = time.monotonic()
                    await session.send_realtime_input(
                        audio=types.Blob(data=pcm_chunk, mime_type="audio/pcm;rate=16000")
                    )
            elif message.get("text") is not None:
                data = json.loads(message["text"])
                msg_type = data.get("type")

                if msg_type == "text":
                    text = (data.get("text") or "").strip()
                    if text:
                        self._last_activity = time.monotonic()
                        await self.send_json({"type": "transcript", "role": "user", "text": text})
                        self._maybe_resolve_voice_confirmation(text)
                        await session.send_client_content(
                            turns=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
                            turn_complete=True,
                        )
                elif msg_type == "screen_share":
                    self._screen_share = bool(data.get("enabled", False))
                    await self.send_json({"type": "screen_share_state", "enabled": self._screen_share})
                elif msg_type == "confirm":
                    safety_controller.resolve_confirmation(
                        str(data.get("action_id", "")),
                        bool(data.get("approved", False)),
                    )
                elif msg_type == "audio_end":
                    await session.send_realtime_input(audio_stream_end=True)

    def _maybe_resolve_voice_confirmation(self, transcript: str) -> None:
        if _CANCEL_TOOL_RE.search(transcript) and self._tool_task and not self._tool_task.done():
            logger.info("Explicit stop/cancel spoken (%r); cancelling active tool task", transcript)
            self._tool_task.cancel()
        if _APPROVE_RE.search(transcript):
            safety_controller.resolve_latest_by_voice(True)
        elif _DENY_RE.search(transcript):
            safety_controller.resolve_latest_by_voice(False)

    async def _gemini_to_client(self, session: Any) -> None:
        # AsyncSession.receive() breaks after each turn_complete; keep an outer loop for multi-turn Live sessions.
        while not self._closed and not safety_controller.is_killed:
            received_any = False
            async for response in session.receive():
                received_any = True
                if self._closed or safety_controller.is_killed:
                    break

                if getattr(response, "tool_call_cancellation", None):
                    if self._tool_task and not self._tool_task.done():
                        logger.info("Server tool_call_cancellation received; cancelling active tool task")
                        self._tool_task.cancel()

                sc = response.server_content
                if sc is not None:
                    if sc.interrupted:
                        await self.send_json({"type": "interrupted"})
                        await self.send_json(
                            {"type": "notch_state", "state": "acting" if self._tool_running else "listening"}
                        )

                    if sc.input_transcription and sc.input_transcription.text:
                        txt = sc.input_transcription.text
                        logger.info("Live user transcript: %s", txt)
                        await self.send_json({"type": "transcript", "role": "user", "text": txt})
                        self._maybe_resolve_voice_confirmation(txt)

                    if sc.output_transcription and sc.output_transcription.text:
                        await self.send_json(
                            {"type": "transcript", "role": "assistant", "text": sc.output_transcription.text}
                        )

                    if sc.model_turn and sc.model_turn.parts:
                        self._last_activity = time.monotonic()
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                await self.send_json({"type": "notch_state", "state": "speaking"})
                                await self.send_audio_bytes(part.inline_data.data)
                            elif part.text:
                                await self.send_json(
                                    {"type": "transcript", "role": "assistant", "text": part.text}
                                )

                    if sc.turn_complete:
                        await self.send_json({"type": "turn_complete"})
                        await self.send_json(
                            {"type": "notch_state", "state": "acting" if self._tool_running else "listening"}
                        )

                if response.tool_call and response.tool_call.function_calls:
                    calls = list(response.tool_call.function_calls)
                    await self._tool_queue.put(calls)

            if not received_any:
                break

    async def _tool_worker_loop(self, session: Any) -> None:
        """Execute incoming tool-call batches sequentially so consecutive calls (click -> type -> enter) never cancel each other."""
        while not self._closed and not safety_controller.is_killed:
            calls = await self._tool_queue.get()
            try:
                self._tool_task = asyncio.create_task(self._run_tool_calls(session, calls))
                await self._tool_task
            except asyncio.CancelledError:
                pass
            finally:
                self._tool_task = None
                self._tool_queue.task_done()

    async def _run_tool_calls(self, session: Any, calls: list[Any]) -> None:
        self._tool_running = True
        self._last_activity = time.monotonic()
        if not safety_controller.is_killed:
            safety_controller.clear_human_takeover()
        await self.send_json({"type": "notch_state", "state": "acting"})
        fn_responses: list[types.FunctionResponse] = []

        try:
            for fc in calls:
                fc_name = fc.name or ""
                fc_args = dict(fc.args or {})
                t_call = time.perf_counter()
                logger.info("Live tool call start: %s args=%s", fc_name, fc_args)
                await event_hub.emit(
                    {
                        "type": "action_step",
                        "stage": "decide",
                        "message": f"Live tool call: {fc_name}({json.dumps(fc_args)})",
                    }
                )
                try:
                    result = await asyncio.wait_for(
                        _dispatch_live_tool(fc_name, fc_args),
                        timeout=45.0,
                    )
                except asyncio.TimeoutError:
                    result = {"ok": False, "error": f"Tool {fc_name} timed out after 45s."}
                except asyncio.CancelledError:
                    logger.info("Live tool call cancelled: %s", fc_name)
                    return
                err_detail = result.get("error") if isinstance(result, dict) else None
                logger.info(
                    "Live tool call done: %s ok=%s%s ms=%d",
                    fc_name,
                    result.get("ok") if isinstance(result, dict) else True,
                    f" error={err_detail!r}" if err_detail else "",
                    int((time.perf_counter() - t_call) * 1000),
                )
                if isinstance(result, dict) and result.get("annotated_image_base64"):
                    ann_b64 = result.pop("annotated_image_base64")
                    if isinstance(ann_b64, str) and ann_b64 and not self._closed:
                        with contextlib.suppress(Exception):
                            await self.send_json(
                                {
                                    "type": "screen_preview",
                                    "image_base64": ann_b64,
                                    "width": 1920,
                                    "height": 1080,
                                    "redacted_count": 0,
                                }
                            )
                fn_responses.append(
                    types.FunctionResponse(
                        id=fc.id,
                        name=fc_name,
                        response={"result": result},
                    )
                )

            if not self._closed:
                await session.send_tool_response(function_responses=fn_responses)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Live tool response error: %s", exc)
        finally:
            self._tool_running = False
            self._last_activity = time.monotonic()
            if not self._closed:
                await self.send_json({"type": "notch_state", "state": "listening"})

    async def _changed_screen_loop(self, session: Any) -> None:
        while not self._closed:
            fps = max(0.2, min(5.0, config_manager.settings.screen_stream_fps))
            await asyncio.sleep(1.0 / fps)
            if not self._screen_share or self._closed or config_manager.settings.private_mode:
                continue
            try:
                frame = await asyncio.to_thread(screen_stream.capture, 1024, 68, False)
                if not frame.changed:
                    continue
                await session.send_realtime_input(
                    video=types.Blob(data=frame.jpeg_bytes, mime_type="image/jpeg")
                )
                await self.send_json(
                    {
                        "type": "screen_preview",
                        "image_base64": frame.to_base64(),
                        "width": frame.width,
                        "height": frame.height,
                        "redacted_count": frame.redacted_count,
                        "active_window": frame.active_window,
                    }
                )
            except Exception:
                pass

    async def _auto_sleep_loop(self, session: Any) -> None:
        while not self._closed:
            await asyncio.sleep(1.0)
            if self._closed or self._tool_running:
                continue
            timeout = max(5, config_manager.settings.auto_sleep_seconds)
            idle = time.monotonic() - self._last_activity
            if idle >= timeout:
                self._closed = True
                await self.send_json({"type": "auto_sleep", "idle_seconds": int(idle)})
                with contextlib.suppress(Exception):
                    await session.close()
                break
