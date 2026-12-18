"""Freefall two-tier streaming engine: Observe -> Decide -> LineParse -> Act -> Verify."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import uuid
import webbrowser
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
from google.genai import types

from yoo_brain.a11y import a11y_engine
from yoo_brain.actuation import execute_gui_action, get_cursor_position
from yoo_brain.config import config_manager
from yoo_brain.grounding import GroundedTarget, hybrid_find
from yoo_brain.line_parser import ParsedCommand, StreamingLineParser, parse_command_line
from yoo_brain.perception import (
    format_elements_for_prompt,
    observe_screen,
    omniparser_available,
)
from yoo_brain.safety import classify_action_risk, safety_controller
from yoo_brain.screen import ScreenFrame, norm_to_physical, screen_stream

logger = logging.getLogger("yoo_brain.engine")

_FAST_DIRECT_CMD_RE = re.compile(
    r"^\s*(open|click|double_click|right_click|find|type|press|scroll|drag|copy_text|paste_at|shell|launch|go\s+to)\b",
    re.IGNORECASE,
)
_NO_SCREEN_CMD_RE = re.compile(r"^\s*(open|shell|launch|press|type)\b", re.IGNORECASE)

PLANNER_SYSTEM_PROMPT = """You are Yoo's streaming OS planner.
Emit ONLY atomic commands, one command per line, with NO markdown fences and NO extra prose.

Supported commands:
- find "<ui target>"
- click "<ui target>"  OR  click <x> <y>
- double_click "<ui target>"  OR  double_click <x> <y>
- right_click "<ui target>"  OR  right_click <x> <y>
- drag <x1> <y1> <x2> <y2>  OR  drag "<start_target>" "<end_target>"
- copy_text <x1> <y1> <x2> <y2>  OR  copy_text "<target_block>"
- paste_at <x> <y>  OR  paste_at "<input_target>"
- type "<text>"
- press <key_or_combo>   (e.g. press ctrl+c, press ctrl+v, press enter, press alt+tab)
- scroll <dx> <dy>       OR  scroll <x> <y> <down|up|dx dy>  (negative dy scrolls DOWN, positive dy scrolls UP)
- wait <ms>
- shell "<bash command>"
- open "<https url or search query>"
- guide "<ui target>" "<short spoken instruction>"
- say "<short status cue>"

Rules:
- For scrolling pages, emails, or lists, ALWAYS emit `scroll <x> <y> down` or `scroll <dx> <dy>` (e.g. `scroll 960 540 down` or `scroll 0 -6`) directly over the scrollable region — NEVER click links instead of scrolling!
- For selecting and copying partial text (e.g. "first four sentences", "select that line and copy"), use `copy_text <start_x> <start_y> <end_x> <end_y>` (or `drag <x1> <y1> <x2> <y2>` -> `wait 80` -> `press ctrl+c`) across the exact start-to-end pixels of that text.
- For drag-and-drop, emit `drag <x1> <y1> <x2> <y2>` (or `drag "#src" "#dst"`).
- For pasting into a field/prompt box, ALWAYS emit `paste_at "#id"` / `paste_at <x> <y>` (or `click` field -> `wait 80` -> `press ctrl+v`), NEVER `press ctrl+v` without focusing the destination first.
- For opening websites, URLs, or web searches, ALWAYS emit `open "https://..."` directly (do NOT open a terminal to launch a browser).
- For launching local Linux desktop apps (terminal, calculator, files, code, etc.), emit `shell "nohup <app> >/dev/null 2>&1 &"`.
- In guide mode, emit ONLY `guide` and `say` commands (never click/type).
- If `Detected Screen Elements` is provided, ALWAYS reference the exact element `#<id>` (e.g. `click "#0"`) or its exact global `(x, y)` coordinates (`click 1630 15`) instead of inventing labels.
- Always end with a short `say "<what was done>"` line.
- Keep sequences short and verifiable."""


def _get_pyautogui():
    import pyautogui

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.04
    return pyautogui


@dataclass
class DroppedFile:
    file_id: str
    filename: str
    mime_type: str
    data: bytes


class EventHub:
    """Broadcasts real-time Notch UI, Reticle, and Action Feed events to WebSocket subscribers."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    async def emit(self, payload: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            try:
                if q.full():
                    q.get_nowait()
                q.put_nowait(payload)
            except Exception:
                pass


event_hub = EventHub()


class FreefallEngine:
    """Two-tier streaming planner + 4-mode OS execution engine."""

    def __init__(self) -> None:
        self._dropped_files: dict[str, DroppedFile] = {}
        self._active_task: asyncio.Task[Any] | None = None
        self._guide_history: list[str] = []
        safety_controller.register_takeover_listener(self._on_human_takeover)
        safety_controller.register_kill_listener(self._on_kill)

    async def _on_human_takeover(self, message: str) -> None:
        await event_hub.emit({"type": "takeover", "message": message})
        await event_hub.emit({"type": "notch_state", "state": "idle"})
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()

    async def _on_kill(self) -> None:
        await event_hub.emit({"type": "killed", "message": "Kill switch activated."})
        await event_hub.emit({"type": "notch_state", "state": "killed"})
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()

    def store_dropped_file(self, filename: str, mime_type: str, data: bytes) -> dict[str, Any]:
        fid = uuid.uuid4().hex[:10]
        self._dropped_files[fid] = DroppedFile(
            file_id=fid,
            filename=filename,
            mime_type=mime_type or "application/octet-stream",
            data=data,
        )
        return {"id": fid, "filename": filename, "mime_type": mime_type, "size": len(data)}

    def remove_dropped_file(self, file_id: str) -> bool:
        return self._dropped_files.pop(file_id, None) is not None

    async def emit_step(self, stage: str, message: str, detail: dict[str, Any] | None = None) -> None:
        await event_hub.emit(
            {
                "type": "action_step",
                "id": uuid.uuid4().hex[:8],
                "stage": stage,
                "message": message,
                "detail": detail or {},
                "timestamp_ms": int(time.time() * 1000),
            }
        )

    async def decide(self, instruction: str, frame: ScreenFrame | None) -> dict[str, Any]:
        """Tier 1 fast decider (<500ms): evaluates relevance, target app, and safety risk."""
        s = config_manager.settings
        if s.provider_mode == "demo" or s.decider_model == "demo":
            return {
                "should_act": True,
                "intent": "demo_plan",
                "target_app": "desktop",
                "risk_level": "low",
                "needs_screen": True,
                "summary": f"Demo plan for: {instruction}",
            }

        if _FAST_DIRECT_CMD_RE.match(instruction):
            needs_screen = not bool(_NO_SCREEN_CMD_RE.match(instruction))
            return {
                "should_act": True,
                "intent": "direct_action",
                "target_app": frame.active_window if frame else "desktop",
                "risk_level": "low",
                "needs_screen": needs_screen,
                "summary": f"Direct action: {instruction[:80]}",
            }

        active_win = frame.active_window if frame else "desktop"
        prompt = (
            f"User request: {instruction}\n"
            f"Active window: {active_win}\n"
            f"Execution mode: {s.execution_mode}\n"
            "Evaluate in JSON ONLY: "
            '{"should_act": true/false, "intent": "short_tag", "target_app": "app or desktop", '
            '"risk_level": "low|medium|high", "needs_screen": true/false, "summary": "one concise sentence"}.'
        )

        try:
            if s.provider_mode == "ollama" or s.decider_model == "ollama":
                async with httpx.AsyncClient(timeout=10.0) as http:
                    resp = await http.post(
                        f"{s.ollama_base_url.rstrip('/')}/api/generate",
                        json={
                            "model": s.ollama_model,
                            "prompt": prompt,
                            "stream": False,
                        },
                    )
                    resp.raise_for_status()
                    m = re.search(r"\{.*\}", resp.json().get("response", ""), re.DOTALL)
                    return json.loads(m.group(0)) if m else {"should_act": True, "needs_screen": True, "summary": instruction}

            client = config_manager.get_client()
            dec_cfg: dict[str, Any] = {
                "temperature": 0.1,
                "response_mime_type": "application/json",
            }
            if s.decider_model.startswith("gemini-2.5"):
                dec_cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=s.decider_model,
                    contents=[prompt],
                    config=types.GenerateContentConfig(**dec_cfg),
                ),
                timeout=3.5,
            )
            return json.loads(resp.text or "{}")
        except Exception as exc:
            logger.warning("Decider fallback (%s: %s)", type(exc).__name__, exc)
            return {"should_act": True, "needs_screen": True, "summary": f"Decider fallback ({type(exc).__name__})"}

    async def _stream_planner_chunks(
        self,
        instruction: str,
        mode: str,
        frame: ScreenFrame | None,
        dropped_files: list[DroppedFile],
        include_screen: bool = True,
        observation: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        s = config_manager.settings
        if s.provider_mode == "demo" or s.planner_model == "demo":
            if mode == "guide":
                yield f'guide "{instruction}" "Here is the target area highlighted on your screen."\n'
                yield 'say "Highlighted the area on your screen."\n'
            else:
                yield f'find "{instruction}"\n'
                yield f'click "{instruction}"\n'
                yield 'say "Dry-run preview complete."\n'
            return

        extra_context = ""
        if mode == "guide" and self._guide_history:
            extra_context = "\nRecent Guide Q&A:\n" + "\n".join(self._guide_history[-4:])
        if dropped_files:
            names = ", ".join(f.filename for f in dropped_files)
            extra_context += f"\nAttached files from Drop Shelf: {names}"

        elements_block = format_elements_for_prompt(observation, limit=120)
        if elements_block:
            extra_context += (
                "\n\nDetected Screen Elements (Set-of-Mark #id | type | (x,y) | label):\n"
                f"{elements_block}"
            )

        res_info = f"{frame.width}x{frame.height}" if frame else "1920x1080"
        active_win = frame.active_window if frame else "desktop"
        cursor_str = "unknown"
        mon_str = "0,0 1920x1080"
        if observation:
            if isinstance(observation.get("cursor"), dict):
                c = observation["cursor"]
                cursor_str = f"({c.get('x')}, {c.get('y')})"
            if isinstance(observation.get("monitor"), dict):
                m = observation["monitor"]
                mon_str = f"offset=({m.get('x')},{m.get('y')}) size={m.get('width')}x{m.get('height')}"
        user_prompt = (
            f"Execution mode: {mode}\n"
            f"Active window: {active_win}\n"
            f"Captured monitor: {mon_str}\n"
            f"Current X11 pointer: {cursor_str}\n"
            f"Screen resolution: {res_info}\n"
            f"Task: {instruction}{extra_context}\n"
            "Emit atomic command lines now:"
        )

        planner_img_bytes: bytes | None = None
        if include_screen or bool(dropped_files):
            ann_b64 = observation.get("annotated_image_base64") if observation else None
            if isinstance(ann_b64, str) and ann_b64:
                planner_img_bytes = base64.b64decode(ann_b64)
            elif frame is not None:
                planner_img_bytes = frame.jpeg_bytes

        if s.provider_mode == "ollama" or s.planner_model == "ollama":
            payload: dict[str, Any] = {
                "model": s.ollama_model,
                "prompt": f"{PLANNER_SYSTEM_PROMPT}\n\n{user_prompt}",
                "stream": True,
            }
            if planner_img_bytes:
                payload["images"] = [base64.b64encode(planner_img_bytes).decode("ascii")]
            async with httpx.AsyncClient(timeout=60.0) as http:
                async with http.stream(
                    "POST",
                    f"{s.ollama_base_url.rstrip('/')}/api/generate",
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        obj = json.loads(line)
                        chunk = obj.get("response", "")
                        if chunk:
                            yield chunk
            return

        client = config_manager.get_client()
        contents: list[Any] = []
        if planner_img_bytes is not None:
            contents.append(types.Part.from_bytes(data=planner_img_bytes, mime_type="image/jpeg"))
        for df in dropped_files:
            if df.mime_type.startswith("image/"):
                contents.append(types.Part.from_bytes(data=df.data, mime_type=df.mime_type))
            elif df.mime_type.startswith("text/") or df.filename.endswith((".md", ".txt", ".json", ".py", ".ts")):
                snippet = df.data.decode("utf-8", errors="replace")[:3500]
                contents.append(f"[File: {df.filename}]\n{snippet}")
        contents.append(user_prompt)

        candidates: list[str] = []
        for m in (s.planner_model, "gemini-2.5-flash", "gemini-3.5-flash-lite"):
            if m and m not in {"ollama", "demo"} and m not in candidates:
                candidates.append(m)

        last_err: Exception | None = None
        for idx, model_name in enumerate(candidates):
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": PLANNER_SYSTEM_PROMPT,
                "temperature": 0.15,
            }
            if model_name.startswith("gemini-2.5"):
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            yielded_any = False
            try:
                stream = await asyncio.wait_for(
                    client.aio.models.generate_content_stream(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    ),
                    timeout=8.0,
                )
                ait = stream.__aiter__()
                while True:
                    chunk = await asyncio.wait_for(ait.__anext__(), timeout=8.0)
                    if chunk.text:
                        yielded_any = True
                        yield chunk.text
            except StopAsyncIteration:
                return
            except Exception as exc:
                last_err = exc
                if yielded_any:
                    return
                if idx + 1 < len(candidates):
                    await self.emit_step(
                        "decide",
                        f"{model_name} timed out/errored ({exc.__class__.__name__}); falling back to {candidates[idx + 1]}",
                    )
                    continue
        if last_err is not None:
            raise last_err

    async def execute_command(
        self,
        cmd: ParsedCommand,
        mode: str,
        frame: ScreenFrame | None = None,
    ) -> dict[str, Any]:
        """Execute a single parsed command under the active mode and safety gate."""
        if safety_controller.is_killed:
            return {"ok": False, "error": "Halted by kill switch."}
        if safety_controller.human_takeover and mode == "drive":
            return {"ok": False, "error": "Yielded to human mouse movement."}

        await event_hub.emit({"type": "command_badge", "badge": cmd.format_badge(), "op": cmd.op})

        # Code-enforced Safety Gate (never relies on LLM prompt alone)
        if config_manager.settings.require_confirmation and cmd.op in {"click", "double_click", "type", "shell", "press"}:
            target_hint = str(cmd.args.get("target") or cmd.args.get("text") or cmd.args.get("command") or "")
            decision = classify_action_risk(cmd.op, cmd.raw, target_hint)
            if decision.requires_confirmation and mode != "dry_run" and mode != "guide":
                approved = await safety_controller.request_confirmation(
                    category=decision.category or "restricted_action",
                    summary=f"[{decision.category}] {cmd.raw}",
                    details={"command": cmd.raw, "reason": decision.reason, "mode": mode},
                    notify_ui=event_hub.emit,
                )
                if not approved:
                    await self.emit_step("safety", f"Blocked/denied: {cmd.raw}")
                    return {"ok": False, "error": "Action denied by safety confirmation gate."}

        if cmd.op == "wait":
            ms = int(cmd.args.get("ms", 300))
            await asyncio.sleep(ms / 1000.0)
            return {"ok": True, "waited_ms": ms}

        if cmd.op == "say":
            text = str(cmd.args.get("text", ""))
            await event_hub.emit({"type": "transcript", "role": "assistant", "text": text})
            return {"ok": True, "said": text}

        # Resolve target for visual commands
        target_info: GroundedTarget | None = None
        if cmd.op in {"find", "click", "double_click", "right_click", "guide"}:
            if "x" in cmd.args and "y" in cmd.args:
                x, y = int(cmd.args["x"]), int(cmd.args["y"])
                target_info = GroundedTarget(
                    found=True,
                    x=x,
                    y=y,
                    bbox={"left": max(0, x - 36), "top": max(0, y - 18), "width": 72, "height": 36},
                    confidence=1.0,
                    label=str(cmd.args.get("label") or f"({x}, {y})"),
                    source="coords",
                    screen_width=frame.width if frame else 1920,
                    screen_height=frame.height if frame else 1080,
                )
            elif "target" in cmd.args:
                target_info = await hybrid_find(str(cmd.args["target"]), frame=frame)
                if not target_info.found:
                    await self.emit_step("verify", f'Target not found: "{cmd.args["target"]}"')
                    return {"ok": False, "error": f'Target "{cmd.args["target"]}" not found on screen.'}

        if cmd.op == "find" and target_info is not None:
            await event_hub.emit(
                {
                    "type": "reticle",
                    "mode": mode,
                    "x": target_info.x,
                    "y": target_info.y,
                    "bbox": target_info.bbox,
                    "label": target_info.label,
                    "duration_ms": 900,
                }
            )
            await self.emit_step("act", f'Found "{target_info.label}" via {target_info.source} at ({target_info.x}, {target_info.y})')
            return {"ok": True, "target": target_info.to_dict()}

        # Mode: Guide (visual highlight + instruction only, never clicks)
        if mode == "guide" or cmd.op == "guide":
            if target_info is not None:
                msg = str(cmd.args.get("message") or f"Look at {target_info.label}")
                self._guide_history.append(f"Pointed out {target_info.label}: {msg}")
                await event_hub.emit(
                    {
                        "type": "reticle",
                        "mode": "guide",
                        "x": target_info.x,
                        "y": target_info.y,
                        "bbox": target_info.bbox,
                        "label": msg,
                        "duration_ms": 3800,
                    }
                )
                await event_hub.emit({"type": "transcript", "role": "assistant", "text": msg})
                await self.emit_step("act", f"[Guide] Highlighted {target_info.label}")
                return {"ok": True, "mode": "guide", "target": target_info.to_dict(), "message": msg}
            return {"ok": True, "mode": "guide", "skipped": cmd.raw}

        # Mode: Dry-Run (reticle preview only, zero OS input)
        if mode == "dry_run":
            if target_info is not None:
                await event_hub.emit(
                    {
                        "type": "reticle",
                        "mode": "dry_run",
                        "x": target_info.x,
                        "y": target_info.y,
                        "bbox": target_info.bbox,
                        "label": f"DRY-RUN: {cmd.format_badge()}",
                        "duration_ms": 900,
                    }
                )
            await self.emit_step("act", f"[Dry-Run] Simulated {cmd.format_badge()}")
            return {"ok": True, "mode": "dry_run", "simulated": cmd.raw}

        # Mode: Background (OS Accessibility APIs without moving cursor)
        if mode == "background":
            if cmd.op in {"click", "double_click"} and target_info and target_info.a11y_match:
                ok = await asyncio.to_thread(a11y_engine.activate_element, target_info.a11y_match)
                await event_hub.emit(
                    {
                        "type": "reticle",
                        "mode": "background",
                        "x": target_info.x,
                        "y": target_info.y,
                        "bbox": target_info.bbox,
                        "label": f"BG: {target_info.label}",
                        "duration_ms": 500,
                    }
                )
                await self.emit_step("act", f"[Background] A11y activate '{target_info.label}' -> {ok}")
                return {"ok": ok, "mode": "background", "target": target_info.to_dict()}
            if cmd.op == "type":
                return {"ok": False, "error": "Background mode requires an accessible editable element target."}
            if cmd.op == "shell":
                return await self._exec_shell(str(cmd.args.get("command", "")))
            if cmd.op == "open":
                return await self._exec_open(str(cmd.args.get("url", "")))
            msg = "Background mode requires AT-SPI; switch to Drive mode for mouse/keyboard control."
            await event_hub.emit({"type": "transcript", "role": "system", "text": msg})
            await self.emit_step("act", f"[Background] {msg}")
            return {"ok": False, "error": msg}

        # Mode: Drive (real mouse & keyboard with 300ms reticle -> act -> 250ms verify + takeover guard)
        if mode == "drive":
            if cmd.op in {"click", "double_click", "right_click"} and target_info is not None:
                await event_hub.emit(
                    {
                        "type": "reticle",
                        "mode": "drive",
                        "x": target_info.x,
                        "y": target_info.y,
                        "bbox": target_info.bbox,
                        "label": target_info.label,
                        "duration_ms": 300,
                    }
                )
                await asyncio.sleep(0.30)
                if safety_controller.is_killed or safety_controller.human_takeover:
                    return {"ok": False, "error": "Aborted before click."}

                res = await self._exec_mouse_click(cmd.op, target_info.x, target_info.y)
                await asyncio.sleep(0.25)
                changed = False
                if res.get("ok"):
                    try:
                        after = await asyncio.to_thread(screen_stream.capture, 1280, 72, False)
                        changed = bool(after.changed)
                    except Exception:
                        pass
                await self.emit_step("verify", f"[Drive] {cmd.format_badge()} -> ok={res.get('ok')} changed={changed}")
                return res

            if cmd.op == "type":
                return await self._exec_type(str(cmd.args.get("text", "")))
            if cmd.op == "press":
                return await self._exec_press(list(cmd.args.get("keys", [])))
            if cmd.op == "scroll":
                sx = cmd.args.get("x")
                sy = cmd.args.get("y")
                if sx is None or sy is None:
                    cur = await get_cursor_position()
                    cx = int(cur.get("x", 0)) if cur.get("ok") else 0
                    cy = int(cur.get("y", 0)) if cur.get("ok") else 0
                    mon = frame.monitor if frame else None
                    mx = mon.left if mon else 0
                    my = mon.top if mon else 0
                    mw = mon.width if mon else 1920
                    mh = mon.height if mon else 1080
                    if not cur.get("ok") or cy < my + 90 or cx < mx or cx >= mx + mw:
                        sx = mx + mw // 2
                        sy = my + mh // 2
                return await self._exec_scroll(
                    int(cmd.args.get("dx", 0)),
                    int(cmd.args.get("dy", 0)),
                    x=int(sx) if sx is not None else None,
                    y=int(sy) if sy is not None else None,
                )
            if cmd.op in {"drag", "copy_text"}:
                sx = cmd.args.get("x")
                sy = cmd.args.get("y")
                ex = cmd.args.get("end_x")
                ey = cmd.args.get("end_y")
                if (sx is None or sy is None or ex is None or ey is None) and "start_target" in cmd.args:
                    st = await hybrid_find(str(cmd.args["start_target"]), frame=frame)
                    en = await hybrid_find(str(cmd.args["end_target"]), frame=frame)
                    if not st.found or not en.found:
                        return {"ok": False, "error": "Could not ground drag start/end target."}
                    sx, sy, ex, ey = st.x, st.y, en.x, en.y
                elif (sx is None or sy is None or ex is None or ey is None) and "target" in cmd.args:
                    tgt = await hybrid_find(str(cmd.args["target"]), frame=frame)
                    if not tgt.found:
                        return {"ok": False, "error": f'Target "{cmd.args["target"]}" not found for copy_text.'}
                    b = tgt.bbox or {}
                    bx = int(b.get("left", tgt.x))
                    by = int(b.get("top", tgt.y))
                    bw = int(b.get("width", 120))
                    bh = int(b.get("height", 24))
                    sx, sy = bx + min(10, bw // 4), by + min(12, bh // 2)
                    ex, ey = bx + max(10, bw - 8), by + max(12, bh - 8)
                drag_res = await execute_gui_action(
                    {
                        "action": "drag",
                        "x": int(sx or 0),
                        "y": int(sy or 0),
                        "end_x": int(ex or 0),
                        "end_y": int(ey or 0),
                    }
                )
                if cmd.op == "copy_text" and drag_res.get("ok"):
                    await asyncio.sleep(0.08)
                    copy_res = await self._exec_press(["ctrl", "c"])
                    return {"ok": bool(copy_res.get("ok")), "op": "copy_text", "drag": drag_res, "copy": copy_res}
                return drag_res
            if cmd.op == "paste_at":
                px = cmd.args.get("x")
                py = cmd.args.get("y")
                if px is None or py is None:
                    pt = await hybrid_find(str(cmd.args.get("target", "")), frame=frame)
                    if not pt.found:
                        return {"ok": False, "error": f'Paste target "{cmd.args.get("target")}" not found.'}
                    px, py = pt.x, pt.y
                clk = await self._exec_mouse_click("click", int(px), int(py))
                if not clk.get("ok"):
                    return clk
                await asyncio.sleep(0.08)
                pst = await self._exec_press(["ctrl", "v"])
                return {"ok": bool(pst.get("ok")), "op": "paste_at", "click": clk, "paste": pst}
            if cmd.op == "shell":
                return await self._exec_shell(str(cmd.args.get("command", "")))
            if cmd.op == "open":
                return await self._exec_open(str(cmd.args.get("url", "")))

        return {"ok": False, "error": f"Unhandled command: {cmd.raw}"}

    async def _exec_mouse_click(self, op: str, x: int, y: int) -> dict[str, Any]:
        action_name = op if op in {"click", "double_click", "right_click"} else "click"
        return await execute_gui_action({"action": action_name, "x": int(x), "y": int(y)})

    async def _exec_type(self, text: str) -> dict[str, Any]:
        res = await execute_gui_action({"action": "type_text", "text": text})
        if res.get("ok"):
            res.setdefault("op", "type")
            res.setdefault("length", len(text))
        return res

    async def _exec_press(self, keys: list[str]) -> dict[str, Any]:
        res = await execute_gui_action({"action": "hotkey", "keys": list(keys)})
        if res.get("ok"):
            res.setdefault("op", "press")
            res.setdefault("keys", keys)
        return res

    async def _exec_scroll(self, dx: int, dy: int, x: int | None = None, y: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": "scroll", "dx": int(dx), "dy": int(dy)}
        if x is not None and y is not None:
            payload["x"] = int(x)
            payload["y"] = int(y)
        res = await execute_gui_action(payload)
        if res.get("ok"):
            res.setdefault("op", "scroll")
        return res

    async def _exec_shell(self, command: str) -> dict[str, Any]:
        if not config_manager.settings.allow_shell:
            return {"ok": False, "error": "Shell execution disabled in settings."}
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=30.0)
        except asyncio.TimeoutError:
            proc.kill()
            return {"ok": False, "error": "Command timed out after 30s."}
        res = {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": out.decode("utf-8", errors="replace")[:4000],
            "stderr": err.decode("utf-8", errors="replace")[:2000],
        }
        await self.emit_step("act", f"Shell: {command} (exit {proc.returncode})")
        return res

    async def _exec_open(self, url: str) -> dict[str, Any]:
        target = url.strip()
        if not target.startswith(("http://", "https://")):
            if "." in target and " " not in target:
                target = f"https://{target}"
            else:
                target = f"https://www.google.com/search?q={urllib.parse.quote_plus(target)}"

        opened = False
        if sys.platform.startswith("linux") and shutil.which("xdg-open"):
            try:
                subprocess.Popen(
                    ["xdg-open", target],
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                opened = True
            except Exception:
                opened = False
        if not opened:
            opened = await asyncio.to_thread(webbrowser.open, target)

        await self.emit_step("act", f"Open URL: {target} -> ok={opened}")
        return {"ok": bool(opened), "url": target}

    async def run_task(
        self,
        instruction: str,
        dropped_file_ids: list[str] | None = None,
        mode_override: str | None = None,
    ) -> dict[str, Any]:
        """Run the full two-tier streaming Freefall pipeline for an instruction."""
        safety_controller.reset()
        mode = mode_override or config_manager.settings.execution_mode
        await event_hub.emit({"type": "notch_state", "state": "acting"})
        await self.emit_step("observe", "Capturing screen state...")

        frame: ScreenFrame | None = None
        try:
            frame = await asyncio.to_thread(screen_stream.capture, 1920, 92, True, None, True)
            await event_hub.emit(
                {
                    "type": "screen_preview",
                    "image_base64": frame.to_base64(),
                    "width": frame.width,
                    "height": frame.height,
                    "redacted_count": frame.redacted_count,
                    "active_window": frame.active_window,
                    "capture_rect": frame.capture_rect.to_dict() if frame.capture_rect else None,
                    "boxes_enabled": False,
                }
            )
        except Exception as exc:
            await self.emit_step("observe", f"Headless/no display ({exc})")

        decision = await self.decide(instruction, frame)
        await self.emit_step("decide", decision.get("summary") or "Proceeding to plan", decision)
        if decision.get("should_act") is False:
            await event_hub.emit({"type": "notch_state", "state": "idle"})
            return {"ok": True, "skipped": True, "decision": decision}

        dropped = [self._dropped_files[fid] for fid in (dropped_file_ids or []) if fid in self._dropped_files]
        parser = StreamingLineParser()
        executed: list[dict[str, Any]] = []

        include_screen = bool(decision.get("needs_screen", True))
        observation: dict[str, Any] | None = None
        if (
            include_screen
            and config_manager.settings.provider_mode != "demo"
            and config_manager.settings.grounding_backend in ("auto", "omniparser")
            and omniparser_available()
        ):
            try:
                await self.emit_step("observe", "Detecting UI elements via OmniParser v2...")
                observation = await observe_screen(max_captions=14, save_annotated=True, use_omniparser=True)
                if observation.get("ok"):
                    await self.emit_step(
                        "observe",
                        f"Detected {observation.get('element_count', 0)} UI elements ({observation.get('detector_version', 'v2')}, {observation.get('device')}, {observation.get('latency_ms')}ms)",
                    )
                    ann_b64 = observation.get("annotated_image_base64")
                    if config_manager.settings.show_omniparser_boxes and isinstance(ann_b64, str) and ann_b64:
                        await event_hub.emit(
                            {
                                "type": "screen_preview",
                                "image_base64": ann_b64,
                                "width": observation.get("width", 1920),
                                "height": observation.get("height", 1080),
                                "redacted_count": 0,
                                "capture_rect": observation.get("capture_rect"),
                                "element_count": observation.get("element_count", 0),
                                "boxes_enabled": True,
                            }
                        )
            except Exception as exc:
                logger.warning("OmniParser observe skipped: %s", exc)

        t_plan = time.perf_counter()
        try:
            async for chunk in self._stream_planner_chunks(
                instruction,
                mode,
                frame,
                dropped,
                include_screen=include_screen,
                observation=observation,
            ):
                if safety_controller.is_killed or safety_controller.human_takeover:
                    break
                for cmd in parser.feed(chunk):
                    await self.emit_step("line_parse", cmd.format_badge())
                    res = await self.execute_command(cmd, mode=mode, frame=frame)
                    executed.append({"command": cmd.raw, "result": res})

            if not safety_controller.is_killed and not safety_controller.human_takeover:
                for cmd in parser.flush():
                    await self.emit_step("line_parse", cmd.format_badge())
                    res = await self.execute_command(cmd, mode=mode, frame=frame)
                    executed.append({"command": cmd.raw, "result": res})

            logger.info(
                "run_task(%r) mode=%s steps=%d ms=%d",
                instruction[:60],
                mode,
                len(executed),
                int((time.perf_counter() - t_plan) * 1000),
            )

            if mode == "dry_run" and executed:
                await event_hub.emit(
                    {
                        "type": "transcript",
                        "role": "system",
                        "text": f"Dry-Run simulated {len(executed)} step(s). Switch mode to Drive to execute live.",
                    }
                )
        except Exception as exc:
            await self.emit_step("verify", f"Planner error: {exc}")
            await event_hub.emit({"type": "transcript", "role": "system", "text": f"Action error: {exc}"})
            return {"ok": False, "mode": mode, "error": str(exc), "steps": executed}
        finally:
            await event_hub.emit({"type": "command_badge", "badge": None})
            await event_hub.emit({"type": "notch_state", "state": "idle"})

        return {
            "ok": not safety_controller.is_killed,
            "mode": mode,
            "decision": decision,
            "steps": executed,
        }

    async def run_single_command(self, command_line: str, mode_override: str | None = None) -> dict[str, Any]:
        """Parse and execute a single atomic command line (used by MCP yoo_act)."""
        safety_controller.reset()
        cmd = parse_command_line(command_line)
        if cmd is None:
            return {"ok": False, "error": f"Invalid command syntax: {command_line}"}
        mode = mode_override or config_manager.settings.execution_mode
        frame: ScreenFrame | None = None
        try:
            frame = await asyncio.to_thread(screen_stream.capture, 1280, 72, True)
        except Exception:
            pass
        await self.emit_step("line_parse", cmd.format_badge())
        return await self.execute_command(cmd, mode=mode, frame=frame)

    async def run_dry_run_demo(self) -> dict[str, Any]:
        """Fire a safe non-destructive Dry-Run reticle demo on screen."""
        safety_controller.reset()
        mon = screen_stream.last_frame.monitor if screen_stream.last_frame else None
        if mon is None:
            try:
                f = await asyncio.to_thread(screen_stream.capture, 1280, 70, True)
                mon = f.monitor
            except Exception:
                from yoo_brain.screen import MonitorInfo

                mon = MonitorInfo(0, 0, 1920, 1080, 1.0)

        x1, y1, b1 = norm_to_physical([430, 420, 500, 580], mon)
        await self.emit_step("observe", "Dry-Run demo: inspecting primary display")
        await event_hub.emit(
            {
                "type": "reticle",
                "mode": "dry_run",
                "x": x1,
                "y": y1,
                "bbox": b1,
                "label": "Safe Target Preview",
                "duration_ms": 1400,
            }
        )
        await self.emit_step("act", f"Dry-Run reticle rendered at ({x1}, {y1}) — zero OS input sent")
        return {"ok": True, "mode": "dry_run", "x": x1, "y": y1}


freefall_engine = FreefallEngine()
