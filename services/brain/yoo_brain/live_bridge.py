"""Bidirectional Gemini Multimodal Live API WebSocket bridge (16kHz PCM in / 24kHz PCM out)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import time
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from google.genai import types

from transport import create_transport_session, mark_tools_non_blocking, resolve_transport_mode
from transport.duplex import (
    MAX_DATACHANNEL_FRAME_BYTES,
    SILENCE_ZERO_PCM_BYTES,
    compress_frame_under_budget,
)
from transport.factory import DEFAULT_API_VERSION, build_live_client
from yoo_brain.actuation import execute_gui_action, get_cursor_position
from yoo_brain.config import ConfigUpdateRequest, EXECUTION_MODES, config_manager
from yoo_brain.engine import event_hub, freefall_engine
from yoo_brain.environment import environment_cache
from yoo_brain.grounding import hybrid_find, locate_and_click
from yoo_brain.learner import format_lessons_for_prompt, teach_rule
from yoo_brain.memory import memory_store
from yoo_brain.perception import get_last_observation, observe_screen, omniparser_available
from yoo_brain.safety import safety_controller
from yoo_brain.screen import get_active_window_info, screen_stream
from yoo_brain.skills import skill_registry
from yoo_brain.verifier import verify_action_with_inference
from yoo_brain.wake_word import wake_word_service

logger = logging.getLogger("yoo_brain.live")

YOO_LIVE_SYSTEM_PROMPT = """You are Yoo, a real-time voice-and-screen OS agent living inside a Dynamic Notch at the top of the user's screen.

Core behavior:
- Speak in brief, natural, calm conversational bursts. Never read out long lists or markdown.
- You can inspect the screen, find elements, execute desktop workflows through the active mode (Dry-Run, Background, Drive, or Guide), or switch modes.
- Before running desktop actions, give a short spoken cue ("On it.") and use the fastest direct tool:
  - Never go quiet for more than a few seconds: acknowledge immediately, stream brief progress if a task takes more than a beat, then report the result.
  - For read-only research questions (comparing GitHub repos, reading READMEs, summarizing docs/pages, "which is my best project"), ALWAYS prefer `yoo_research` or `yoo_web_fetch` directly instead of scrolling or clicking through the browser.
  - Use `yoo_open_url` directly to open websites or web searches.
  - Use `yoo_shell` directly for terminal commands or launching desktop apps.
  - Use `yoo_locate_and_click` for accurate Set-of-Mark ID clicking with automatic BEFORE-vs-AFTER inference verification and retry.
  - Use `yoo_run_task` for multi-step UI tasks — it runs a closed-loop BEFORE-vs-AFTER inference feedback check after every step and re-plans from the new screen if anything changed or missed.
  - Or call `yoo_observe_screen` (returns current `cursor: {x, y}`, `monitor`, and numbered Set-of-Mark `elements`) followed by `yoo_execute_gui_action`:
    - Always check `cursor: {x, y}` before nudging relative to the pointer.
    - For scrolling, pass `action="scroll"` with `dy` (`dy < 0` scrolls down, `dy > 0` scrolls up) and optional `x, y` inside the target pane; never use `click` to scroll.
    - For dragging or drag-selecting text, pass `action="drag"`, `x`, `y`, `end_x`, `end_y`, then `action="hotkey"`, `keys=["ctrl", "c"]` to copy.
    - Before pasting (`keys=["ctrl", "v"]`), always click the destination input field first.
- Every live tool result includes a `verification` object (`verified`, `evidence`, `correction_hint`). Only tell the user an action succeeded when `verified` is true; if `verified` is false, retry or explain cleanly from `evidence`.
- If a confirmation gate pauses an action, tell the user what needs approval and wait for their verbal confirmation ("Yes, go ahead") or Notch click.
- Respect interruptions immediately."""

_APPROVE_RE = re.compile(r"\b(yes|yeah|yep|go ahead|confirm|proceed|do it|approved?)\b", re.IGNORECASE)
_DENY_RE = re.compile(r"\b(no|nope|cancel|stop|abort|don't|deny)\b", re.IGNORECASE)
_CANCEL_TOOL_RE = re.compile(r"\b(stop|abort|cancel)\b", re.IGNORECASE)
TOOL_CALL_TIMEOUT_SECONDS = 14.0  # Strict <15s live tool call budget
SILENCE_PUMP_INTERVAL_SECONDS = 0.1
_ROUTINE_SILENT_TOOLS = frozenset(
    {
        "yoo_execute_gui_action",
        "yoo_locate_and_click",
        "yoo_act",
        "yoo_find",
        "yoo_observe_screen",
        "yoo_screenshot",
        "yoo_set_mode",
        "yoo_remember_rule",
        "yoo_web_fetch",
        "yoo_research",
    }
)


def _build_function_response(
    call_id: str | None,
    name: str,
    result: Any,
) -> types.FunctionResponse:
    """Build FunctionResponse with SILENT scheduling for routine actions on supporting SDKs."""
    kwargs: dict[str, Any] = {
        "id": call_id,
        "name": name,
        "response": {"result": result},
    }
    if hasattr(types, "FunctionResponseScheduling"):
        explicit = result.get("scheduling") if isinstance(result, dict) else None
        if isinstance(explicit, str) and hasattr(types.FunctionResponseScheduling, explicit.upper()):
            kwargs["scheduling"] = getattr(types.FunctionResponseScheduling, explicit.upper())
        elif name in _ROUTINE_SILENT_TOOLS:
            kwargs["scheduling"] = types.FunctionResponseScheduling.SILENT
    return types.FunctionResponse(**kwargs)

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
        types.FunctionDeclaration(
            name="yoo_remember_rule",
            description="Save a user-taught OS, app, or website navigation rule (e.g. 'On Spotify, hover the row and double-click instead of clicking the song title').",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "scope_type": types.Schema(type=types.Type.STRING, description="os, app, site, or global"),
                    "scope_key": types.Schema(type=types.Type.STRING, description="Short target name like 'spotify', 'zorin', 'youtube'"),
                    "rule": types.Schema(type=types.Type.STRING, description="Clear reusable instruction to remember"),
                    "wrong_action": types.Schema(type=types.Type.STRING, description="Optional wrong action to avoid"),
                    "right_action": types.Schema(type=types.Type.STRING, description="Optional correct action to prefer"),
                },
                required=["scope_key", "rule"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_web_fetch",
            description="Fetch a static URL (API JSON, raw README/markdown, docs, HTML) headlessly without launching or scrolling the browser.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "url": types.Schema(type=types.Type.STRING, description="HTTP/HTTPS URL to fetch."),
                    "format": types.Schema(type=types.Type.STRING, description="Output format: markdown, text, or raw (default markdown)."),
                    "max_chars": types.Schema(type=types.Type.INTEGER, description="Maximum characters to return (default 8000)."),
                },
                required=["url"],
            ),
        ),
        types.FunctionDeclaration(
            name="yoo_research",
            description="Run a multi-step read-only research task (e.g. list GitHub repos, read each README in parallel, compare projects, and synthesize a ranked answer) without scrolling the GUI.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "goal": types.Schema(type=types.Type.STRING, description="Research question or comparison goal."),
                },
                required=["goal"],
            ),
        ),
    ]
)
LIVE_TOOLS_NON_BLOCKING = mark_tools_non_blocking([LIVE_TOOLS])[0]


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
    if name == "yoo_remember_rule":
        res = teach_rule(
            scope_type=str(args.get("scope_type") or "app"),
            scope_key=str(args.get("scope_key") or "desktop"),
            rule_text=str(args.get("rule") or ""),
            wrong_action=str(args.get("wrong_action") or ""),
            right_action=str(args.get("right_action") or ""),
        )
        await event_hub.emit({"type": "lesson_updated", "lesson": res.get("lesson")})
        return res
    if name == "yoo_web_fetch":
        from yoo_brain.browser_controller import fetch_url

        url = str(args.get("url") or "").strip()
        fmt = str(args.get("format") or "markdown").strip() or "markdown"
        try:
            max_chars = max(500, min(32000, int(args.get("max_chars") or 8000)))
        except (TypeError, ValueError):
            max_chars = 8000
        await event_hub.emit(
            {
                "type": "action_step",
                "stage": "decide",
                "message": f"Fetching {url}",
            }
        )
        return await fetch_url(url, format=fmt, max_chars=max_chars)
    if name == "yoo_research":
        goal = str(args.get("goal") or "").strip()
        run_research = getattr(freefall_engine, "run_research", None)
        if not callable(run_research):
            return {
                "ok": False,
                "status": "unavailable",
                "error": "Research runner is not available on the active engine.",
            }

        async def _progress(msg: Any) -> None:
            text = str(msg) if not isinstance(msg, dict) else str(msg.get("message") or msg)
            await event_hub.emit(
                {
                    "type": "action_step",
                    "stage": "decide",
                    "message": text,
                }
            )

        try:
            return await run_research(goal, progress_cb=_progress)
        except TypeError:
            return await run_research(goal)
    if name == "yoo_observe_screen":
        obs = await observe_screen(max_captions=14, save_annotated=True, use_omniparser=True)
        win_title, wm_cls = get_active_window_info()
        env_p = environment_cache.get()
        skill_text, matched_skills = skill_registry.build_prompt_block(
            env=env_p, wm_class=wm_cls, window_title=win_title, max_chars=1800, limit=2
        )
        lessons = memory_store.get_relevant_lessons(
            wm_class=wm_cls, window_title=win_title, os_key=f"{env_p.distro_id} {env_p.desktop}", limit=4
        )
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
            "active_skills": [s["id"] for s in matched_skills],
            "skill_guidance": skill_text,
            "learned_lessons": format_lessons_for_prompt(lessons),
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
        mode = config_manager.settings.execution_mode
        if mode == "dry_run":
            args = {**args, "dry_run": True}
            return await execute_gui_action(args)

        before_frame = await asyncio.to_thread(screen_stream.capture, 1920, 92, True, None, True)
        before_obs = get_last_observation(max_age_seconds=5.0)
        if before_obs is None and omniparser_available():
            before_obs = await observe_screen(max_captions=14, save_annotated=False, use_omniparser=True, frame=before_frame)

        act_res = await execute_gui_action(args)
        if action_lower in {"click", "double_click", "right_click", "drag", "scroll", "type_text", "hotkey"} and act_res.get("ok"):
            await asyncio.sleep(0.28)
            after_frame = await asyncio.to_thread(screen_stream.capture, 1920, 92, True, None, True)
            after_obs = (
                await observe_screen(max_captions=14, save_annotated=True, use_omniparser=True, frame=after_frame)
                if omniparser_available()
                else None
            )
            op_name = "type" if action_lower == "type_text" else ("press" if action_lower == "hotkey" else action_lower)
            ver = await verify_action_with_inference(
                instruction=f"{action_lower} {args}",
                action_desc=f"{action_lower} {json.dumps(args)}",
                op=op_name,
                mode=mode,
                action_result=act_res,
                before_frame=before_frame,
                before_obs=before_obs,
                after_frame=after_frame,
                after_obs=after_obs,
                keys=list(args.get("keys") or []) if action_lower == "hotkey" else None,
            )
            act_res["verified"] = ver.verified
            act_res["verification"] = ver.to_dict()
            await event_hub.emit(
                {
                    "type": "action_step",
                    "stage": "verify",
                    "message": f"[{'VERIFIED' if ver.verified else 'UNVERIFIED'}] {action_lower} — {ver.evidence}",
                    "detail": {"verification": ver.to_dict()},
                }
            )
        return act_res
    return {"ok": False, "error": f"Unknown tool: {name}"}


class LiveSessionBridge:
    """Bridges Notch UI WebSocket audio/frames with Gemini Live API."""

    def __init__(
        self,
        websocket: WebSocket,
        *,
        enable_mic_ducking: bool | None = None,
    ) -> None:
        self.ws = websocket
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._session_ready_sent = False
        self._screen_share = False
        self._gemini_session: Any = None
        self._last_activity = time.monotonic()
        self._last_audio_in_ts = 0.0
        self._playback_active = False
        self._last_playback_end_ts = 0.0
        if enable_mic_ducking is None:
            env_duck = os.environ.get("YOO_ENABLE_MIC_DUCKING", "").strip().lower()
            self._enable_mic_ducking = env_duck in {"1", "true", "yes", "on"}
        else:
            self._enable_mic_ducking = bool(enable_mic_ducking)
        self._mic_duck_hangover_seconds = 0.25
        self._silence_pump_enabled = True
        self._tool_running = False
        self._tool_task: asyncio.Task[Any] | None = None
        self._active_inner_tool_task: asyncio.Task[Any] | None = None
        self._tool_queue: asyncio.Queue[list[Any]] = asyncio.Queue()
        self._tool_worker_task: asyncio.Task[Any] | None = None
        self._pending_confirm_tasks: set[asyncio.Task[Any]] = set()

    @property
    def is_playback_active(self) -> bool:
        return self._playback_active

    def set_playback_active(self, active: bool) -> None:
        now = time.monotonic()
        if self._playback_active and not active:
            self._last_playback_end_ts = now
        self._playback_active = bool(active)
        if self._gemini_session is not None and hasattr(self._gemini_session, "set_playback_active"):
            self._gemini_session.set_playback_active(active, now=now)

    def should_duck_mic(self) -> bool:
        if not self._enable_mic_ducking:
            return False
        if self._playback_active:
            return True
        if self._last_playback_end_ts <= 0.0:
            return False
        return (time.monotonic() - self._last_playback_end_ts) < self._mic_duck_hangover_seconds

    def _cancel_active_tools(self, reason: str = "") -> None:
        """Cancel running inner/outer tool tasks immediately and drain queued tool batches."""
        if self._active_inner_tool_task and not self._active_inner_tool_task.done():
            if reason:
                logger.info("Cancelling active inner tool task (%s)", reason)
            self._active_inner_tool_task.cancel()
        if self._tool_task and not self._tool_task.done():
            if reason:
                logger.info("Cancelling active tool task (%s)", reason)
            self._tool_task.cancel()
        drained = 0
        while not self._tool_queue.empty():
            try:
                self._tool_queue.get_nowait()
                self._tool_queue.task_done()
                drained += 1
            except asyncio.QueueEmpty:
                break
        if drained and reason:
            logger.info("Drained %d queued tool batch(es) (%s)", drained, reason)

    async def send_json(self, payload: dict[str, Any], *, force: bool = False) -> None:
        if self._closed and not force:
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
        self._cancel_active_tools(reason="kill_switch")
        await self.send_json(
            {"type": "killed", "message": "Double-Esc / Kill switch activated."},
            force=True,
        )
        self._closed = True
        if self._gemini_session is not None:
            with contextlib.suppress(Exception):
                if hasattr(self._gemini_session, "complete"):
                    await self._gemini_session.complete(reason="double_esc")
                else:
                    await self._gemini_session.close()
        with contextlib.suppress(Exception):
            await self.ws.close(code=1000, reason="Kill switch activated")

    def _build_system_instruction(self) -> str:
        env_p = environment_cache.get()
        win_title, wm_cls = get_active_window_info()
        skill_block, _ = skill_registry.build_prompt_block(
            env=env_p, wm_class=wm_cls, window_title=win_title, max_chars=2400, limit=3
        )
        lessons_block = format_lessons_for_prompt(
            memory_store.get_relevant_lessons(
                wm_class=wm_cls, window_title=win_title, os_key=f"{env_p.distro_id} {env_p.desktop}", limit=5
            )
        )
        sys_inst = f"{YOO_LIVE_SYSTEM_PROMPT}\n\nDesktop Environment:\n{env_p.format_prompt_block()}"
        if skill_block:
            sys_inst += f"\n\nActive Skills:\n{skill_block}"
        if lessons_block:
            sys_inst += f"\n\nLearned Lessons:\n{lessons_block}"
        return sys_inst

    def _build_live_config(self) -> types.LiveConnectConfig:
        s = config_manager.settings
        sys_inst = self._build_system_instruction()
        # Note: Do NOT pass enable_affective_dialog=True — gemini-4-live rejects it with APIError 1007.
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=s.voice_name)
                )
            ),
            system_instruction=sys_inst,
            tools=[LIVE_TOOLS],
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )

    async def _run_session_loops(self, session: Any, *, model: str, transport_mode: str) -> None:
        self._gemini_session = session
        await self.send_json(
            {
                "type": "session_ready",
                "model": model,
                "voice": config_manager.settings.voice_name,
                "transport_mode": transport_mode,
                "aec_warning": True,
                "headphone_recommended": True,
                "mic_ducking_enabled": self._enable_mic_ducking,
            }
        )
        self._session_ready_sent = True
        await self.send_json({"type": "notch_state", "state": "listening"})

        tasks = [
            asyncio.create_task(self._client_to_gemini(session), name="client_to_gemini"),
            asyncio.create_task(self._gemini_to_client(session), name="gemini_to_client"),
            asyncio.create_task(self._changed_screen_loop(session), name="changed_screen_loop"),
            asyncio.create_task(self._auto_sleep_loop(session), name="auto_sleep_loop"),
            asyncio.create_task(self._tool_worker_loop(session), name="tool_worker_loop"),
        ]
        if self._silence_pump_enabled:
            tasks.append(asyncio.create_task(self._silence_pump_loop(session), name="silence_pump_loop"))
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await t
        for t in done:
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    raise exc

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

        s = config_manager.settings
        live_model = s.live_model
        live_config = self._build_live_config()
        resolved_mode = resolve_transport_mode(
            s.transport_mode,
            execution_mode=s.execution_mode,
            has_credentials=bool(s.gemini_api_key.strip()),
            client=client,
        )
        # Ensure live client is pinned to v1beta when constructed from API key
        http_options = getattr(getattr(client, "_api_client", None), "_http_options", None)
        if s.gemini_api_key.strip() and getattr(http_options, "api_version", None) != DEFAULT_API_VERSION:
            client = build_live_client(s.gemini_api_key, api_version=DEFAULT_API_VERSION)
        logger.info(
            "Opening Gemini Live session api_version=%s mode=%s model=%s voice=%s",
            DEFAULT_API_VERSION,
            resolved_mode,
            s.duplex_model if resolved_mode == "duplex" else (s.hybrid_model if resolved_mode == "hybrid" else live_model),
            s.voice_name,
        )

        try:
            transport_session = create_transport_session(
                requested_mode=s.transport_mode,
                execution_mode=s.execution_mode,
                client=client,
                has_credentials=bool(s.gemini_api_key.strip()),
                duplex_model=s.duplex_model,
                hybrid_model=s.hybrid_model,
                system_instruction=str(live_config.system_instruction or ""),
                tools=[LIVE_TOOLS_NON_BLOCKING],
                config=live_config if resolved_mode == "hybrid" else None,
                voice_name=s.voice_name,
                idle_timeout_seconds=s.auto_sleep_seconds,
                api_version=DEFAULT_API_VERSION,
                on_wake_pause=wake_word_service.pause,
                on_wake_resume=wake_word_service.resume,
            )
            if transport_session is not None:
                try:
                    async with transport_session as session:
                        await self._run_session_loops(
                            session,
                            model=transport_session.model,
                            transport_mode=transport_session.transport_mode,
                        )
                except Exception as exc:
                    if self._closed or self._session_ready_sent or isinstance(exc, WebSocketDisconnect):
                        raise
                    logger.warning(
                        "Transport %s failed before session_ready (%s); falling back to legacy BidiGenerateContent",
                        resolved_mode,
                        exc,
                    )
                    async with client.aio.live.connect(model=live_model, config=live_config) as session:
                        await self._run_session_loops(session, model=live_model, transport_mode="legacy")
            else:
                async with client.aio.live.connect(model=live_model, config=live_config) as session:
                    await self._run_session_loops(session, model=live_model, transport_mode="legacy")
        except WebSocketDisconnect:
            logger.info("Live client disconnected")
        except Exception as exc:
            err_msg = str(exc)
            exc_name = type(exc).__name__
            if self._closed or err_msg.startswith("1000 ") or exc_name in {"ConnectionClosedOK", "ConnectionClosed"} and "1000" in err_msg:
                logger.info("Live session closed normally (%s)", err_msg or exc_name)
            else:
                logger.warning("Live session error: %s", exc)
                await self.send_json({"type": "error", "message": f"Live session error: {exc}"})
        finally:
            self._cancel_active_tools(reason="session_exit")
            for ct in list(self._pending_confirm_tasks):
                ct.cancel()
            self._pending_confirm_tasks.clear()
            self.set_playback_active(False)
            self._gemini_session = None
            safety_controller.unregister_kill_listener(self._on_kill_switch)
            wake_word_service.resume()
            with contextlib.suppress(Exception):
                await self.send_json({"type": "notch_state", "state": "idle"}, force=True)
            self._closed = True

    async def _client_to_gemini(self, session: Any) -> None:
        while not self._closed:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                break

            try:
                if message.get("bytes") is not None:
                    pcm_chunk: bytes = message["bytes"]
                    if pcm_chunk:
                        if self.should_duck_mic():
                            continue
                        self._last_audio_in_ts = time.monotonic()
                        pcm_even_len = len(pcm_chunk) - (len(pcm_chunk) % 2)
                        if pcm_even_len > 0:
                            samples = np.frombuffer(pcm_chunk[:pcm_even_len], dtype=np.int16)
                            if len(samples) and float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) > 260.0:
                                self._last_activity = self._last_audio_in_ts
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm_chunk[:pcm_even_len] if pcm_even_len else pcm_chunk, mime_type="audio/pcm;rate=16000")
                        )
                elif message.get("text") is not None:
                    try:
                        data = json.loads(message["text"])
                    except json.JSONDecodeError:
                        continue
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
                        if hasattr(session, "set_video_paused"):
                            await session.set_video_paused(not self._screen_share)
                        await self.send_json({"type": "screen_share_state", "enabled": self._screen_share})
                    elif msg_type == "playback_state":
                        self.set_playback_active(bool(data.get("active", False)))
                    elif msg_type == "confirm":
                        safety_controller.resolve_confirmation(
                            str(data.get("action_id", "")),
                            bool(data.get("approved", False)),
                        )
                    elif msg_type == "audio_end":
                        await session.send_realtime_input(audio_stream_end=True)
            except Exception as exc:
                if type(exc).__name__ == "ConnectionClosedOK" or self._closed:
                    break
                raise

    def _maybe_resolve_voice_confirmation(self, transcript: str) -> None:
        if _CANCEL_TOOL_RE.search(transcript):
            self._cancel_active_tools(reason=f"voice_cancel:{transcript!r}")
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
                    self._cancel_active_tools(reason="tool_call_cancellation")

                sc = response.server_content
                if sc is not None:
                    if sc.interrupted:
                        self.set_playback_active(False)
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
                                self.set_playback_active(True)
                                await self.send_json({"type": "notch_state", "state": "speaking"})
                                await self.send_audio_bytes(part.inline_data.data)
                            elif part.text:
                                await self.send_json(
                                    {"type": "transcript", "role": "assistant", "text": part.text}
                                )

                    if sc.turn_complete:
                        self.set_playback_active(False)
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
                task = asyncio.create_task(_dispatch_live_tool(fc_name, fc_args))
                self._active_inner_tool_task = task
                try:
                    done, _pending = await asyncio.wait({task}, timeout=TOOL_CALL_TIMEOUT_SECONDS)
                    if task in done:
                        result = task.result()
                    else:
                        confirm_id = f"pending-{fc.id or fc_name}-{int(time.time() * 1000)}"
                        if fc_name in {"yoo_research", "yoo_web_fetch"}:
                            result = {
                                "ok": True,
                                "status": "pending",
                                "confirm_id": confirm_id,
                                "message": f"{fc_name} is still running in the background; I will report findings shortly.",
                            }
                        else:
                            result = {
                                "ok": False,
                                "status": "pending_user_confirmation",
                                "confirm_id": confirm_id,
                                "error": f"Tool {fc_name} exceeded {TOOL_CALL_TIMEOUT_SECONDS:.0f}s live budget; awaiting completion or user approval.",
                            }
                        self._schedule_deferred_tool_result(session, fc_name, confirm_id, task)
                except asyncio.CancelledError:
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
                    logger.info("Live tool call cancelled: %s", fc_name)
                    return
                finally:
                    if self._active_inner_tool_task is task:
                        self._active_inner_tool_task = None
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
                fn_responses.append(_build_function_response(fc.id, fc_name, result))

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
                compressed = compress_frame_under_budget(
                    frame.jpeg_bytes,
                    max_bytes=MAX_DATACHANNEL_FRAME_BYTES,
                )
                await session.send_realtime_input(
                    video=types.Blob(data=compressed, mime_type="image/jpeg")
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
            except Exception as exc:
                logger.debug("Changed screen loop error: %s", exc)

    def _schedule_deferred_tool_result(
        self,
        session: Any,
        fc_name: str,
        confirm_id: str,
        task: asyncio.Task[Any],
    ) -> None:
        async def _follow_up() -> None:
            try:
                final_res = await task
                if self._closed:
                    return
                await event_hub.emit(
                    {
                        "type": "action_step",
                        "stage": "verify",
                        "message": f"Deferred tool resolved: {fc_name} ({confirm_id})",
                        "detail": {"confirm_id": confirm_id, "result": final_res},
                    }
                )
                if hasattr(session, "send_client_content"):
                    summary = json.dumps({"confirm_id": confirm_id, "tool": fc_name, "result": final_res})[:600]
                    await session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=f"[async_tool_result] {summary}")],
                        ),
                        turn_complete=True,
                    )
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug("Deferred tool follow-up error (%s): %s", confirm_id, exc)

        ft = asyncio.create_task(_follow_up(), name=f"deferred_{confirm_id}")
        self._pending_confirm_tasks.add(ft)
        ft.add_done_callback(self._pending_confirm_tasks.discard)

    async def _silence_pump_loop(self, session: Any) -> None:
        """Pump 16 kHz zero-PCM silence frames during pauses/tool calls so WebSocket stays alive."""
        while not self._closed and not safety_controller.is_killed:
            await asyncio.sleep(SILENCE_PUMP_INTERVAL_SECONDS)
            if self._closed or safety_controller.is_killed:
                break
            if self._playback_active:
                continue
            idle_audio = (time.monotonic() - self._last_audio_in_ts) if self._last_audio_in_ts > 0 else 999.0
            if not self._tool_running and idle_audio < SILENCE_PUMP_INTERVAL_SECONDS * 2:
                continue
            try:
                if hasattr(session, "send_silence_frame"):
                    await session.send_silence_frame()
                else:
                    await session.send_realtime_input(
                        audio=types.Blob(data=SILENCE_ZERO_PCM_BYTES, mime_type="audio/pcm;rate=16000")
                    )
            except Exception:
                break

    async def _auto_sleep_loop(self, session: Any) -> None:
        while not self._closed:
            await asyncio.sleep(1.0)
            if self._closed or self._tool_running:
                continue
            timeout = max(5, config_manager.settings.auto_sleep_seconds)
            idle = time.monotonic() - self._last_activity
            if idle >= timeout:
                await self.send_json({"type": "auto_sleep", "idle_seconds": int(idle)}, force=True)
                self._closed = True
                with contextlib.suppress(Exception):
                    if hasattr(session, "complete"):
                        await session.complete(reason="idle_timeout")
                    else:
                        await session.close()
                break
