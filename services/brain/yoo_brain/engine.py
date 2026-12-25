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
from yoo_brain.browser_controller import fetch_url
from yoo_brain.config import config_manager
from yoo_brain.environment import environment_cache
from yoo_brain.grounding import GroundedTarget, hybrid_find
from yoo_brain.learner import (
    detect_personal_alias_ambiguity,
    format_lessons_for_prompt,
    record_takeover_delta,
    reflect_on_episode,
    should_reflect,
)
from yoo_brain.line_parser import ParsedCommand, StreamingLineParser, parse_command_line
from yoo_brain.memory import memory_store
from yoo_brain.perception import (
    format_elements_for_prompt,
    observe_screen,
    omniparser_available,
)
from yoo_brain.research import is_research_intent, run_research_task
from yoo_brain.safety import SafetyClearance, classify_action_risk, safety_controller
from yoo_brain.screen import ScreenFrame, norm_to_physical, screen_stream
from yoo_brain.skills import skill_registry
from yoo_brain import telemetry
from yoo_brain.verifier import (
    assess_task_completion,
    check_destination_mismatch,
    verify_action_with_inference,
)

try:
    from actuation import BatchActuator, epoch_controller, is_headless_cli_op
except Exception:  # pragma: no cover - optional in stripped installs
    BatchActuator = None  # type: ignore[assignment,misc]
    epoch_controller = None  # type: ignore[assignment]
    is_headless_cli_op = None  # type: ignore[assignment]

try:
    from local import LocalOllamaClient, ReflexRouter, diff_ui_snapshots
except Exception:  # pragma: no cover
    LocalOllamaClient = None  # type: ignore[assignment,misc]
    ReflexRouter = None  # type: ignore[assignment,misc]
    diff_ui_snapshots = None  # type: ignore[assignment]

try:
    from perception import shadow_grounder as _default_shadow_grounder
except Exception:  # pragma: no cover
    _default_shadow_grounder = None

try:
    from safety import safety_guard as _default_safety_guard
except Exception:  # pragma: no cover
    _default_safety_guard = None

logger = logging.getLogger("yoo_brain.engine")

_MAX_FEEDBACK_STEPS = 10
_MAX_TOTAL_COMMANDS = 30
_MAX_STEP_RETRIES = 2
_MAX_BASH_OUTPUT_CHARS = 6000
_NON_BUDGET_OPS = frozenset({"say", "wait", "find", "done", "note", "fetch", "answer"})

_DANGEROUS_BASH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\brm\s+(?:-[^\s]*r[^\s]*\s+|-[^\s]*\s+-[^\s]*r[^\s]*\s+)*(?:/\s*$|/\s*[;&|]|/\*|\~/?\s*$|\~/?\s*[;&|]|\~/?\*|\$\{?HOME\}?(?:/\*|/?\s*$|/?\s*[;&|]))",
            re.IGNORECASE,
        ),
        "destructive recursive delete on root/home",
    ),
    (
        re.compile(r"\b(?:mkfs(?:\.[a-z0-9]+)?|diskutil\s+erase|dd\s+.*\bof=/dev/)", re.IGNORECASE),
        "disk formatting / raw device overwrite",
    ),
    (
        re.compile(r"\b(?:shutdown|reboot|halt|poweroff)\b", re.IGNORECASE),
        "system power command",
    ),
    (
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        "fork bomb",
    ),
    (
        re.compile(r"\bchmod\s+-[^\s]*R[^\s]*\s+777\s+(?:/\s*$|/\s*[;&|]|/\*)", re.IGNORECASE),
        "recursive world-writable chmod on root",
    ),
)


def check_bash_safety(command: str) -> tuple[bool, str]:
    """Check shell command against destructive patterns. Returns (is_safe, reason)."""
    cmd = (command or "").strip()
    if not cmd:
        return (True, "")
    for pat, reason in _DANGEROUS_BASH_PATTERNS:
        if pat.search(cmd):
            return (False, reason)
    return (True, "")


def detect_action_cycle(signatures: list[str]) -> int | None:
    """Detect repeating 1-, 2-, or 3-step action cycles over the last 8 normalized signatures."""
    window = [re.sub(r"\s+", " ", (s or "").strip().lower()) for s in signatures[-8:] if (s or "").strip()]
    for k in (1, 2, 3):
        if len(window) >= 2 * k and window[-k:] == window[-2 * k : -k]:
            return k
    return None
_SCREEN_TARGETED_OPS = {"find", "hover", "move", "click", "double_click", "right_click", "drag", "copy_text", "paste_at", "scroll"}
_DUPLEX_TRANSPORTS = frozenset({"duplex", "hybrid"})
_BATCH_ACTUATOR_OPS = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "hover",
        "move",
        "click_id",
        "fill_and_submit",
        "scroll_until",
        "ui_act",
        "type",
        "press",
        "key",
        "scroll",
        "wait_settle",
    }
)

_FAST_DIRECT_CMD_RE = re.compile(
    r"^\s*(open|hover|move|click|double_click|right_click|find|type|press|scroll|drag|copy_text|paste_at|shell|launch|go\s+to)\b",
    re.IGNORECASE,
)
_NO_SCREEN_CMD_RE = re.compile(r"^\s*(open|shell|launch|press|type)\b", re.IGNORECASE)

PLANNER_SYSTEM_PROMPT = """You are Yoo's streaming OS planner.
Emit ONLY atomic commands, one command per line, with NO markdown fences and NO extra prose.

Supported commands:
- find "<ui target>"
- hover "<ui target>"  OR  hover <x> <y>   (moves cursor and dwells to reveal hover menus/row play buttons)
- move <x> <y>
- click "<ui target>"  OR  click <x> <y>
- double_click "<ui target>"  OR  double_click <x> <y>
- right_click "<ui target>"  OR  right_click <x> <y>
- drag <x1> <y1> <x2> <y2>  OR  drag "<start_target>" "<end_target>"
- copy_text <x1> <y1> <x2> <y2>  OR  copy_text "<target_block>"
- paste_at <x> <y>  OR  paste_at "<input_target>"
- type "<text>"
- press <key_or_combo>   (e.g. press ctrl+c, press ctrl+v, press enter, press alt+tab)
- scroll <down|up|left|right> [notches|half|page|page<N>|<N>px]  OR  scroll <x> <y> <dir> [amount]  (unit: wheel notches; default 3 notches ~ 1/3 viewport; hard max 10 per op; e.g. `scroll down 3`, `scroll down half`, `scroll 960 540 down 250px`)
- scroll_until:<label_or_id>|<dir>|<max_scrolls>[|<step_notches>]  (default step 3; auto-stops when target appears or page stops moving)
- wait <ms>
- shell "<bash command>"
- open "<https url or search query>"
- fetch "<url>"  (headless read-only fetch; stores text into Scratchpad Notes)
- note "<key>" "<text>"  (persist a finding in Scratchpad Notes across passes)
- answer "<text>"  (deliver synthesized final report for read-only research tasks)
- guide "<ui target>" "<short spoken instruction>"
- say "<short status cue>"
- done "<short completion summary>"

Rules:
- For scrolling pages, emails, or lists, use `scroll <down|up|left|right> [notches|half|page|page<N>|<N>px]` or `scroll <x> <y> <dir> [amount]` (default 3 notches, hard max 10 per op) in small steps and re-check the screen, or `scroll_until:<label_or_id>|<dir>|<max_scrolls>[|<step_notches>]` — NEVER click links instead of scrolling!
- For read-only research tasks (reading READMEs, comparing repos/pages, summarizing docs), use headless `fetch "<url>"`, `note "<key>" "<text>"`, and `answer "<text>"` instead of screenshots/GUI clicks.
- For selecting and copying partial text (e.g. "first four sentences", "select that line and copy"), use `copy_text <start_x> <start_y> <end_x> <end_y>` (or `drag <x1> <y1> <x2> <y2>` -> `wait 80` -> `press ctrl+c`) across the exact start-to-end pixels of that text.
- For drag-and-drop, emit `drag <x1> <y1> <x2> <y2>` (or `drag "#src" "#dst"`).
- For pasting into a field/prompt box, ALWAYS emit `paste_at "#id"` / `paste_at <x> <y>` (or `click` field -> `wait 80` -> `press ctrl+v`), NEVER `press ctrl+v` without focusing the destination first.
- For opening websites, URLs, or web searches, ALWAYS emit `open "https://..."` directly (do NOT open a terminal to launch a browser).
- When opening user resources on web apps, use a valid direct URL (note: on GitHub, `https://github.com/?tab=repositories` only opens the Dashboard — use `https://github.com/<username>?tab=repositories` if the username is known/visible, or open `https://github.com` and click the top-right profile avatar -> `Repositories`). NEVER invent `/login` or `/signin` unless explicitly asked.
- For YouTube search tasks, prefer `open "https://www.youtube.com/results?search_query=<terms>"` directly instead of clicking into the search bar.
- For opening/launching the web browser, use `open "https://..."` (the system default browser) — NEVER run `shell "nohup google-chrome ..."`.
- If the user says "do it again", "try again", or complains a previous task did not work, ALWAYS redo the requested action instead of claiming it is already open/done.
- For launching local Linux desktop apps (terminal, calculator, files, code, etc.), emit `shell "nohup <app> >/dev/null 2>&1 &"`.
- In guide mode, emit ONLY `guide` and `say` commands (never click/type).
- If `Detected Screen Elements` is provided, ALWAYS reference the exact element `#<id>` (e.g. `click "#0"`) or its exact global `(x, y)` coordinates (`click 1630 15`) instead of inventing labels.
- Yoo runs a strict BEFORE-vs-AFTER inference feedback check after each step and re-plans from the new screen when the page changes or a step fails. Do NOT guess `#id`s on future pages that haven't opened yet — emit only the step(s) valid for the CURRENT screen (e.g. `open "..."`, or `click "#id"`), and let the next feedback pass act on the newly loaded page.
- If `Executed Steps & Inference Feedback` is provided and the goal is complete, emit `done "<summary>"`. If a previous step failed verification (`verified=False`), use the correction hint and updated screen elements to retry accurately.
- Always end a finished task with a short `say "<what was done>"` and `done`."""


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
        self._last_episode_id: str | None = None
        self._last_instruction: str = ""
        self._last_attempted_action: str = ""
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._turn_env_context = ""
        self._turn_skill_context = ""
        self._turn_lessons_context = ""
        self._turn_recent_tasks_context = ""
        self._turn_notes: dict[str, str] = {}
        self._turn_sources: list[str] = []
        self._prev_som_snapshot: Any = None
        self._turn_stream_error: str | None = None
        self._session_started_grounder = False
        self.grounder = _default_shadow_grounder
        self.safety_guard = _default_safety_guard
        self.epoch_ctrl = epoch_controller
        self.reflex_router = ReflexRouter(memory_store=memory_store) if ReflexRouter is not None else None
        self.batch_actuator = (
            BatchActuator(
                grounder=self.grounder,
                safety_guard=self.safety_guard,
                epoch_ctrl=self.epoch_ctrl,
            )
            if BatchActuator is not None
            else None
        )
        vram_throttle = getattr(self.grounder, "vram_throttle", None) if self.grounder is not None else None
        self.local_ollama = (
            LocalOllamaClient(
                reflex_router=self.reflex_router,
                memory_store=memory_store,
                vram_throttle=vram_throttle,
            )
            if LocalOllamaClient is not None
            else None
        )
        if self.epoch_ctrl is not None and hasattr(self.epoch_ctrl, "register_cancel_callback"):
            self.epoch_ctrl.register_cancel_callback(self._on_epoch_takeover)
        safety_controller.register_takeover_listener(self._on_human_takeover)
        safety_controller.register_kill_listener(self._on_kill)

    def _transport_mode(self) -> str:
        return str(getattr(config_manager.settings, "transport_mode", "legacy") or "legacy").lower()

    def _is_duplex_transport(self) -> bool:
        return self._transport_mode() in _DUPLEX_TRANSPORTS

    def start_session(self, target_id: str | None = None) -> None:
        """Start background ShadowGrounder when running in duplex/hybrid mode."""
        if self.grounder is None or not self._is_duplex_transport():
            return
        try:
            if hasattr(self.grounder, "is_running") and self.grounder.is_running():
                return
            if hasattr(self.grounder, "start"):
                self.grounder.start(target_id=target_id)
                self._session_started_grounder = True
        except Exception as exc:
            logger.debug("ShadowGrounder start skipped: %s", exc)

    def stop_session(self) -> None:
        """Stop background ShadowGrounder if started by this engine session."""
        if self.grounder is None or not self._session_started_grounder:
            return
        try:
            if hasattr(self.grounder, "stop"):
                self.grounder.stop(timeout=1.0)
        except Exception as exc:
            logger.debug("ShadowGrounder stop skipped: %s", exc)
        finally:
            self._session_started_grounder = False

    def complete(self) -> None:
        """Complete the current session: bump epoch and stop session grounder."""
        if self.epoch_ctrl is not None:
            self.epoch_ctrl.on_task_complete()
        self.stop_session()

    async def _on_human_takeover(self, message: str) -> None:
        if self.epoch_ctrl is not None:
            self.epoch_ctrl.on_manual_mouse_move()
        await event_hub.emit({"type": "takeover", "message": message})
        await event_hub.emit({"type": "notch_state", "state": "idle"})
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()

    async def _on_kill(self) -> None:
        if self.epoch_ctrl is not None:
            self.epoch_ctrl.on_double_esc()
        self.stop_session()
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

        # Pre-LLM deterministic reflex routing (<20 ms) ahead of cloud & local LLMs
        if self.reflex_router is not None:
            app_name = frame.wm_class if frame and getattr(frame, "wm_class", None) else None
            reflex = self.reflex_router.route(instruction, app_name=app_name)
            if reflex is not None:
                return {
                    "should_act": True,
                    "intent": reflex.intent,
                    "target_app": app_name or (frame.active_window if frame else "desktop"),
                    "risk_level": "low",
                    "needs_screen": False,
                    "reflex": reflex.to_dict(),
                    "ops": list(reflex.ops),
                    "summary": f"Reflex [{reflex.intent}] ({reflex.latency_ms:.2f}ms)",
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
        step_history: list[dict[str, Any]] | None = None,
        env_context: str = "",
        skill_context: str = "",
        lessons_context: str = "",
    ) -> AsyncIterator[str]:
        s = config_manager.settings
        if s.provider_mode == "demo" or s.planner_model == "demo":
            if step_history:
                yield 'done "Demo complete."\n'
                return
            if mode == "guide":
                yield f'guide "{instruction}" "Here is the target area highlighted on your screen."\n'
                yield 'say "Highlighted the area on your screen."\n'
                yield 'done "Highlighted target."\n'
            else:
                yield f'find "{instruction}"\n'
                yield f'click "{instruction}"\n'
                yield 'say "Dry-run preview complete."\n'
                yield 'done "Dry-run complete."\n'
            return

        extra_context = ""
        eff_env = env_context or self._turn_env_context
        eff_skill = skill_context or self._turn_skill_context
        eff_lessons = lessons_context or self._turn_lessons_context
        if eff_env:
            extra_context += f"\n\nDesktop Environment:\n{eff_env}"
        if eff_skill:
            extra_context += f"\n\nActive App/OS Skills (FOLLOW THESE RULES):\n{eff_skill}"
        if eff_lessons:
            extra_context += f"\n\nLearned User Lessons (APPLY CAREFULLY):\n{eff_lessons}"
        if self._turn_recent_tasks_context:
            extra_context += f"\n\nRecent tasks:\n{self._turn_recent_tasks_context}"
        if self._turn_notes:
            note_lines = [f"- {k}: {str(v)[:600]}" for k, v in list(self._turn_notes.items())[-25:]]
            extra_context += "\n\nScratchpad Notes (preserved across passes):\n" + "\n".join(note_lines)
        if mode == "guide" and self._guide_history:
            extra_context += "\nRecent Guide Q&A:\n" + "\n".join(self._guide_history[-4:])
        if dropped_files:
            names = ", ".join(f.filename for f in dropped_files)
            extra_context += f"\nAttached files from Drop Shelf: {names}"

        if step_history:
            hist_lines: list[str] = []
            for idx, item in enumerate(step_history[-6:], start=1):
                ver = item.get("verification") or {}
                b_win = (ver.get("before_summary") or {}).get("active_window", "?")
                a_win = (ver.get("after_summary") or {}).get("active_window", "?")
                line = (
                    f"{idx}. `{item.get('command')}` -> verified={ver.get('verified')} "
                    f"| win={b_win!r}->{a_win!r} | evidence={ver.get('evidence', '')!r}"
                )
                if not ver.get("verified") and ver.get("correction_hint"):
                    line += f" | hint={ver.get('correction_hint')!r}"
                hist_lines.append(line)
            extra_context += "\n\nExecuted Steps & Before/After Inference Feedback:\n" + "\n".join(hist_lines)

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
                planner_img_bytes = await asyncio.to_thread(base64.b64decode, ann_b64)
            elif frame is not None:
                planner_img_bytes = frame.jpeg_bytes

        if s.provider_mode == "ollama" or s.planner_model == "ollama":
            # Coordinate model selection with VRAMThrottle (fallback to gemma4:e4b on tight VRAM)
            ollama_model = s.ollama_model
            vram_throttle = getattr(self.grounder, "vram_throttle", None) if self.grounder is not None else None
            if vram_throttle is not None and callable(getattr(vram_throttle, "recommended_ollama_model", None)):
                try:
                    ollama_model = str(
                        vram_throttle.recommended_ollama_model(preferred=s.ollama_model, fallback="gemma4:e4b")
                    )
                except Exception:
                    ollama_model = s.ollama_model

            # Append compact text-only UI delta when consecutive snapshots are available
            ollama_prompt = f"{PLANNER_SYSTEM_PROMPT}\n\n{user_prompt}"
            if diff_ui_snapshots is not None and observation is not None:
                delta_text = diff_ui_snapshots(self._prev_som_snapshot, observation)
                self._prev_som_snapshot = observation
                if delta_text:
                    ollama_prompt += f"\n\nUI Delta:\n{delta_text}"

            payload: dict[str, Any] = {
                "model": ollama_model,
                "prompt": ollama_prompt,
                "stream": True,
                "keep_alive": int(getattr(s, "ollama_keep_alive", -1)),
            }
            if planner_img_bytes:
                payload["images"] = [
                    await asyncio.to_thread(lambda b: base64.b64encode(b).decode("ascii"), planner_img_bytes)
                ]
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
                    err_msg = f"{type(exc).__name__}: {exc}"
                    self._turn_stream_error = err_msg
                    await self.emit_step(
                        "verify",
                        f"Stream terminated abnormally after partial output on {model_name}: {err_msg}",
                        {"stream_error": err_msg, "model": model_name},
                    )
                    return
                if idx + 1 < len(candidates):
                    await self.emit_step(
                        "decide",
                        f"{model_name} timed out/errored ({exc.__class__.__name__}); falling back to {candidates[idx + 1]}",
                    )
                    continue
        if last_err is not None:
            raise last_err

    async def _execute_via_batch_actuator(
        self,
        ops: list[Any],
        *,
        mode: str,
        frame: ScreenFrame | None = None,
    ) -> dict[str, Any]:
        """Run ops via non-blocking BatchActuator with EpochController + TwoTierSafetyGuard."""
        if self.batch_actuator is None:
            return {"ok": False, "error": "BatchActuator unavailable"}
        call_epoch = self.epoch_ctrl.current() if self.epoch_ctrl is not None else None
        result = await self.batch_actuator.ui_act(
            ops,
            epoch=call_epoch,
            dry_run=(mode == "dry_run"),
        )
        status = result.get("status")
        result["ok"] = status in {"ok", "dry_run", "headless_cli"}
        return result

    def _make_clearance(self, action: str, reason: str = "post-safety-gate") -> SafetyClearance:
        ep = int(self.epoch_ctrl.current()) if self.epoch_ctrl is not None else 0
        return SafetyClearance(
            source="engine",
            action=action,
            epoch=ep,
            tier=1,
            allowed=True,
            reason=reason,
        )

    @staticmethod
    def _should_replan_for_stale_state(
        cmd: ParsedCommand,
        pass_had_mutating: bool,
        executed: list[dict[str, Any]],
    ) -> bool:
        """Return True if a previous mutating step invalidated screen state for cmd."""
        if not pass_had_mutating or not executed:
            return False
        last_ver = executed[-1].get("verification") or {}
        if cmd.op in _SCREEN_TARGETED_OPS and last_ver.get("page_changed"):
            return True
        if cmd.op in {"type", "press"}:
            diff = last_ver.get("diff") or {}
            if diff.get("window_changed"):
                return True
            b_count = int(diff.get("before_count", 0) or 0)
            a_count = int(diff.get("after_count", 0) or 0)
            if (b_count > 0 or a_count > 0) and float(diff.get("overlap_ratio", 1.0)) < 0.65:
                return True
        return False

    async def execute_command(
        self,
        cmd: ParsedCommand,
        mode: str,
        frame: ScreenFrame | None = None,
        skip_post_verify: bool = False,
    ) -> dict[str, Any]:
        """Execute a single parsed command under the active mode and safety gate."""
        if safety_controller.is_killed:
            return {"ok": False, "error": "Halted by kill switch."}
        if safety_controller.human_takeover and mode == "drive":
            return {"ok": False, "error": "Yielded to human mouse movement."}

        await event_hub.emit({"type": "command_badge", "badge": cmd.format_badge(), "op": cmd.op})

        # Duplex/hybrid fast path: route routine visual & batched ops through BatchActuator
        if (
            self._is_duplex_transport()
            and self.batch_actuator is not None
            and mode in {"drive", "dry_run"}
            and cmd.op in _BATCH_ACTUATOR_OPS
        ):
            batch_res = await self._execute_via_batch_actuator([cmd], mode=mode, frame=frame)
            if batch_res.get("status") == "cancelled_by_barge_in":
                await self.emit_step("act", f"Cancelled by barge-in: {cmd.format_badge()}")
            elif batch_res.get("status") == "blocked_by_safety":
                await self.emit_step("safety", f"Blocked by Tier 1 safety: {cmd.raw}")
            return batch_res

        # Resolve target for visual commands (including drag, copy_text, paste_at for dry-run previews)
        target_info: GroundedTarget | None = None
        end_target_info: GroundedTarget | None = None
        skip_shadow = mode == "background"
        if cmd.op in {"find", "hover", "move", "click", "double_click", "right_click", "guide", "paste_at"}:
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
                target_info = await hybrid_find(str(cmd.args["target"]), frame=frame, skip_shadow=skip_shadow)
                if not target_info.found and mode != "dry_run":
                    await self.emit_step("verify", f'Target not found: "{cmd.args["target"]}"')
                    return {"ok": False, "error": f'Target "{cmd.args["target"]}" not found on screen.'}
        elif cmd.op in {"drag", "copy_text"}:
            if "x" in cmd.args and "y" in cmd.args and "end_x" in cmd.args and "end_y" in cmd.args:
                x, y = int(cmd.args["x"]), int(cmd.args["y"])
                ex, ey = int(cmd.args["end_x"]), int(cmd.args["end_y"])
                target_info = GroundedTarget(
                    found=True,
                    x=x,
                    y=y,
                    bbox={"left": max(0, x - 20), "top": max(0, y - 14), "width": 40, "height": 28},
                    confidence=1.0,
                    label=f"({x}, {y})",
                    source="coords",
                    screen_width=frame.width if frame else 1920,
                    screen_height=frame.height if frame else 1080,
                )
                end_target_info = GroundedTarget(
                    found=True,
                    x=ex,
                    y=ey,
                    bbox={"left": max(0, ex - 20), "top": max(0, ey - 14), "width": 40, "height": 28},
                    confidence=1.0,
                    label=f"({ex}, {ey})",
                    source="coords",
                    screen_width=frame.width if frame else 1920,
                    screen_height=frame.height if frame else 1080,
                )
            elif "start_target" in cmd.args and "end_target" in cmd.args:
                target_info = await hybrid_find(str(cmd.args["start_target"]), frame=frame, skip_shadow=skip_shadow)
                end_target_info = await hybrid_find(str(cmd.args["end_target"]), frame=frame, skip_shadow=skip_shadow)
            elif "target" in cmd.args:
                target_info = await hybrid_find(str(cmd.args["target"]), frame=frame, skip_shadow=skip_shadow)

        # Mode: Dry-Run (truly side-effect-free preview ABOVE fetch/note/answer/guide)
        if mode == "dry_run":
            target_hint = str(
                cmd.args.get("target")
                or cmd.args.get("start_target")
                or cmd.args.get("text")
                or cmd.args.get("command")
                or cmd.args.get("url")
                or ""
            )
            risk_decision = classify_action_risk(cmd.op, cmd.raw, target_hint)
            safety_preview = {
                "would_require_confirmation": bool(risk_decision.requires_confirmation),
                "category": risk_decision.category,
                "reason": risk_decision.reason,
                "risk_level": getattr(
                    risk_decision,
                    "risk_level",
                    "high" if risk_decision.requires_confirmation else "low",
                ),
            }
            if target_info is not None and target_info.found:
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
            await self.emit_step(
                "act",
                f"[Dry-Run] Simulated {cmd.format_badge()}"
                + (
                    f" (would require confirmation: {risk_decision.category})"
                    if risk_decision.requires_confirmation
                    else ""
                ),
                {
                    "would_require_confirmation": bool(risk_decision.requires_confirmation),
                    "safety_preview": safety_preview,
                },
            )
            dry_out: dict[str, Any] = {
                "ok": True,
                "mode": "dry_run",
                "simulated": cmd.raw,
                "would_require_confirmation": bool(risk_decision.requires_confirmation),
                "safety_preview": safety_preview,
            }
            if target_info is not None:
                dry_out["target"] = target_info.to_dict()
            if end_target_info is not None:
                dry_out["end_target"] = end_target_info.to_dict()
            return dry_out

        # Code-enforced Safety Gate (never relies on LLM prompt alone)
        if config_manager.settings.require_confirmation and cmd.op in {"click", "double_click", "type", "shell", "press"}:
            target_hint = str(cmd.args.get("target") or cmd.args.get("text") or cmd.args.get("command") or "")
            decision = classify_action_risk(cmd.op, cmd.raw, target_hint)
            if decision.requires_confirmation and mode != "guide":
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

        if cmd.op == "done":
            return {"ok": True, "done": True, "summary": str(cmd.args.get("summary") or "")}

        if cmd.op == "fetch":
            url = str(cmd.args.get("url") or cmd.args.get("target") or "").strip()
            if not url:
                return {"ok": False, "error": "fetch requires a URL"}
            fres = await fetch_url(url, format="markdown", max_chars=4096)
            body = str(fres.get("content") or fres.get("text") or fres.get("markdown") or "").strip()
            if fres.get("ok") and body:
                self._turn_notes[url] = body[:4096]
                if url not in self._turn_sources:
                    self._turn_sources.append(url)
                await self.emit_step("research", f"Fetched {url} ({len(body)} chars)")
                return {"ok": True, "op": "fetch", "url": url, "chars": len(body)}
            return {"ok": False, "op": "fetch", "url": url, "error": fres.get("error") or "fetch failed"}

        if cmd.op == "note":
            key = str(cmd.args.get("key") or "note").strip()
            val = str(cmd.args.get("text") or "").strip()
            self._turn_notes[key] = val[:4096]
            await self.emit_step("research", f"Saved note: {key}")
            return {"ok": True, "op": "note", "key": key, "chars": len(val)}

        if cmd.op == "answer":
            text = str(cmd.args.get("text") or "").strip()
            await event_hub.emit({"type": "transcript", "role": "assistant", "text": text})
            return {
                "ok": True,
                "done": True,
                "op": "answer",
                "method": "research_synthesis",
                "answer": text,
                "sources": list(self._turn_sources),
                "notes": dict(self._turn_notes),
            }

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
                if target_info and target_info.a11y_match:
                    ok = await asyncio.to_thread(
                        a11y_engine.insert_text,
                        target_info.a11y_match,
                        str(cmd.args.get("text", "")),
                    )
                    await self.emit_step("act", f"[Background] A11y insert_text '{target_info.label}' -> {ok}")
                    return {"ok": ok, "mode": "background", "target": target_info.to_dict()}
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
            if cmd.op in {"hover", "move"} and target_info is not None:
                await event_hub.emit(
                    {
                        "type": "reticle",
                        "mode": "drive",
                        "x": target_info.x,
                        "y": target_info.y,
                        "bbox": target_info.bbox,
                        "label": f"{cmd.op}: {target_info.label}",
                        "duration_ms": 220,
                    }
                )
                if safety_controller.is_killed or safety_controller.human_takeover:
                    return {"ok": False, "error": "Aborted before hover."}
                res = await execute_gui_action(
                    {"action": "move", "x": target_info.x, "y": target_info.y, "smooth": True},
                    clearance=self._make_clearance("move"),
                )
                res["target"] = target_info.to_dict()
                if cmd.op == "hover":
                    await asyncio.sleep(0.15)
                return res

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
                res["target"] = target_info.to_dict()
                if not skip_post_verify:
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
                    },
                    clearance=self._make_clearance("drag"),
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
        return await execute_gui_action(
            {"action": action_name, "x": int(x), "y": int(y)},
            clearance=self._make_clearance(action_name),
        )

    async def _exec_type(self, text: str) -> dict[str, Any]:
        res = await execute_gui_action(
            {"action": "type_text", "text": text},
            clearance=self._make_clearance("type_text"),
        )
        if res.get("ok"):
            res.setdefault("op", "type")
            res.setdefault("length", len(text))
        return res

    async def _exec_press(self, keys: list[str]) -> dict[str, Any]:
        res = await execute_gui_action(
            {"action": "hotkey", "keys": list(keys)},
            clearance=self._make_clearance("hotkey"),
        )
        if res.get("ok"):
            res.setdefault("op", "press")
            res.setdefault("keys", keys)
        return res

    async def _exec_scroll(self, dx: int, dy: int, x: int | None = None, y: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"action": "scroll", "dx": int(dx), "dy": int(dy)}
        if x is not None and y is not None:
            payload["x"] = int(x)
            payload["y"] = int(y)
        res = await execute_gui_action(payload, clearance=self._make_clearance("scroll"))
        if res.get("ok"):
            res.setdefault("op", "scroll")
        return res

    async def _exec_shell(self, command: str) -> dict[str, Any]:
        is_safe, reason = check_bash_safety(command)
        if not is_safe:
            await self.emit_step("safety", f"Blocked unsafe shell command ({reason}): {command}")
            return {"ok": False, "blocked": True, "error": f"Blocked by shell safety guardrail: {reason}"}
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
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            return {"ok": False, "error": "Command timed out after 30s."}
        res = {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": out.decode("utf-8", errors="replace")[:_MAX_BASH_OUTPUT_CHARS],
            "stderr": err.decode("utf-8", errors="replace")[:_MAX_BASH_OUTPUT_CHARS],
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

    async def _capture_page_inference(
        self,
        *,
        mode: str,
        include_omni: bool = True,
        emit_preview: bool = True,
    ) -> tuple[ScreenFrame | None, dict[str, Any] | None]:
        """Capture native CaptureRect frame + OmniParser Set-of-Mark inference and push UI preview."""
        frame: ScreenFrame | None = None
        try:
            frame = await asyncio.to_thread(screen_stream.capture, 1920, 92, True, None, True)
        except Exception as exc:
            await self.emit_step("observe", f"Headless/no display ({exc})")
            return None, None

        observation: dict[str, Any] | None = None
        use_omni = (
            include_omni
            and config_manager.settings.provider_mode != "demo"
            and config_manager.settings.grounding_backend in ("auto", "omniparser")
            and omniparser_available()
        )
        if use_omni:
            try:
                observation = await observe_screen(
                    max_captions=14,
                    save_annotated=True,
                    use_omniparser=True,
                    frame=frame,
                )
            except Exception as exc:
                logger.warning("OmniParser observe skipped: %s", exc)

        if emit_preview:
            ann_b64 = observation.get("annotated_image_base64") if observation else None
            show_boxes = bool(
                config_manager.settings.show_omniparser_boxes
                and isinstance(ann_b64, str)
                and ann_b64
            )
            await event_hub.emit(
                {
                    "type": "screen_preview",
                    "image_base64": ann_b64 if show_boxes else frame.to_base64(),
                    "width": frame.width,
                    "height": frame.height,
                    "redacted_count": frame.redacted_count,
                    "active_window": frame.active_window,
                    "capture_rect": frame.capture_rect.to_dict() if frame.capture_rect else None,
                    "element_count": observation.get("element_count", 0) if observation else 0,
                    "boxes_enabled": show_boxes,
                }
            )
        return frame, observation

    async def _wait_for_open_settle(
        self,
        *,
        max_s: float = 3.2,
        min_s: float = 1.5,
        poll_s: float = 0.25,
    ) -> None:
        """Wait for a newly opened browser tab/window to finish leaving blank/loading titles."""
        from yoo_brain.screen import get_active_window_info

        t0 = time.monotonic()
        await asyncio.sleep(min_s)
        placeholder_tokens = ("untitled", "new tab", "loading", "about:blank")
        while (time.monotonic() - t0) < max_s:
            try:
                title, _app = await asyncio.to_thread(get_active_window_info)
            except Exception:
                return
            t_low = (title or "").strip().lower()
            if t_low and not any(tok in t_low for tok in placeholder_tokens):
                return
            await asyncio.sleep(poll_s)

    async def _verify_executed_step(
        self,
        *,
        instruction: str,
        cmd: ParsedCommand,
        mode: str,
        action_res: dict[str, Any],
        before_frame: ScreenFrame | None,
        before_obs: dict[str, Any] | None,
    ) -> tuple[Any, ScreenFrame | None, dict[str, Any] | None]:
        """Wait for UI settle, infer the NEXT screen image, and compare BEFORE vs AFTER state."""
        non_mutating = mode in {"dry_run", "guide"} or cmd.op in {"wait", "say", "guide", "find", "done", "note", "fetch"}
        target_meta = action_res.get("target") if isinstance(action_res.get("target"), dict) else None
        target_label = (
            (target_meta.get("label") if target_meta else None)
            or cmd.args.get("target")
            or cmd.args.get("label")
            or cmd.args.get("url")
            or cmd.args.get("command")
        )
        element_id = target_meta.get("element_id") if target_meta else None
        if element_id is None and isinstance(cmd.args.get("target"), str):
            m = re.match(r"^[\[#]?\s*(\d+)\s*\]?$", cmd.args["target"].strip())
            if m:
                element_id = int(m.group(1))

        after_frame = before_frame
        after_obs = before_obs
        if not non_mutating and before_frame is not None and action_res.get("ok") is not False:
            if cmd.op == "open":
                await self._wait_for_open_settle(max_s=3.2, min_s=1.5)
            elif cmd.op == "shell":
                await asyncio.sleep(0.45)
            elif cmd.op in {"hover", "move"}:
                await asyncio.sleep(0.22)
            else:
                await asyncio.sleep(0.28)
            nf, nobs = await self._capture_page_inference(
                mode=mode,
                include_omni=True,
                emit_preview=False,
            )
            if nf is not None:
                after_frame = nf
                after_obs = nobs

        ver = await verify_action_with_inference(
            instruction=instruction,
            action_desc=cmd.raw,
            op=cmd.op,
            mode=mode,
            action_result=action_res,
            before_frame=before_frame,
            before_obs=before_obs,
            after_frame=after_frame,
            after_obs=after_obs,
            target_label=str(target_label) if target_label is not None else None,
            element_id=int(element_id) if element_id is not None else None,
            keys=list(cmd.args.get("keys", [])) if cmd.op == "press" else None,
        )

        # Warn against blindly repeating toggle actions on stale/unchanged frames.
        if not non_mutating:
            diff_info = ver.diff or {}
            frame_stale_or_unchanged = (
                after_frame is None
                or after_frame is before_frame
                or (
                    not diff_info.get("pixel_changed")
                    and not diff_info.get("window_changed")
                    and not diff_info.get("elements_changed")
                )
            )
            if frame_stale_or_unchanged:
                toggle_warning = (
                    "Frame is stale or unchanged — do NOT blindly repeat toggle actions "
                    "(e.g. space, play/pause, mute); inspect the state or try a different approach."
                )
                if "toggle" not in (ver.correction_hint or "").lower():
                    ver.correction_hint = (
                        f"{ver.correction_hint} {toggle_warning}".strip()
                        if ver.correction_hint
                        else toggle_warning
                    )

        status_tag = "SIMULATED" if ver.method == "simulated" else ("VERIFIED" if ver.verified else "UNVERIFIED")
        await self.emit_step(
            "verify",
            f"[{status_tag}] {cmd.format_badge()} — {ver.evidence}",
            {"verification": ver.to_dict()},
        )
        return ver, after_frame, after_obs

    async def run_research(
        self,
        goal: str,
        *,
        github_user: str | None = None,
        urls: list[str] | None = None,
        max_items: int = 25,
        active_window: str = "",
        fetcher: Any | None = None,
        llm: Any | None = None,
        progress_cb: Any | None = None,
    ) -> dict[str, Any]:
        """Run a headless parallel multi-step research task and stream progress to the notch."""

        async def _progress(msg: str) -> None:
            await self.emit_step("research", msg)
            if progress_cb is not None:
                try:
                    maybe = progress_cb(msg)
                    if asyncio.iscoroutine(maybe):
                        await maybe
                except Exception:
                    pass

        if not active_window:
            last_f = getattr(screen_stream, "last_frame", None)
            if last_f is not None:
                active_window = str(getattr(last_f, "active_window", "") or "")

        return await run_research_task(
            goal,
            github_user=github_user,
            urls=urls,
            max_items=max_items,
            progress_cb=_progress,
            llm=llm,
            fetcher=fetcher,
            active_window=active_window,
        )

    async def run_task(
        self,
        instruction: str,
        dropped_file_ids: list[str] | None = None,
        mode_override: str | None = None,
    ) -> dict[str, Any]:
        """Run the closed-loop Freefall pipeline with BEFORE-vs-AFTER inference feedback per step."""
        safety_controller.reset()
        t_turn_start = time.perf_counter()
        mode = mode_override or config_manager.settings.execution_mode
        is_duplex = self._is_duplex_transport()
        await event_hub.emit({"type": "notch_state", "state": "acting"})

        # Headless multi-step research fast path (skipped in dry_run to avoid live HTTP fetches)
        if mode != "dry_run" and is_research_intent(instruction):
            research_res = await self.run_research(instruction)
            if research_res.get("ok"):
                answer = str(research_res.get("answer") or "")
                await event_hub.emit({"type": "transcript", "role": "assistant", "text": answer})
                telemetry.record_stage(
                    "e2e_turn_ms",
                    (time.perf_counter() - t_turn_start) * 1000.0,
                    meta={"source": "research_synthesis", "mode": mode, "count": research_res.get("count", 0)},
                )
                await event_hub.emit({"type": "command_badge", "badge": None})
                await event_hub.emit({"type": "notch_state", "state": "idle"})
                return {
                    **research_res,
                    "mode": mode,
                    "source": "research_synthesis",
                    "steps": [
                        {
                            "command": f"answer ({research_res.get('count', 0)} items)",
                            "op": "answer",
                            "result": research_res,
                            "verified": bool(research_res.get("verified")),
                            "verification": {
                                "verified": bool(research_res.get("verified")),
                                "method": "research_synthesis",
                                "evidence": f"Synthesized from {len(research_res.get('sources') or [])} source(s).",
                            },
                        }
                    ],
                }
            # If rate-limited/private/fallback requested, emit note and fall through to browser GUI path.
            if research_res.get("error"):
                await self.emit_step("research", str(research_res["error"]))

        # Pre-LLM deterministic reflex fast path (<20 ms, zero LLM / OmniParser wakeup)
        self._last_instruction = instruction
        last_frame = getattr(screen_stream, "last_frame", None)
        app_name = last_frame.wm_class if last_frame and getattr(last_frame, "wm_class", None) else None
        win_title = last_frame.active_window if last_frame and getattr(last_frame, "active_window", None) else ""
        if self.reflex_router is not None:
            reflex = self.reflex_router.route(instruction, app_name=app_name, window_title=win_title)
            if reflex is not None:
                # Safety parity: every learned reflex op MUST pass TwoTierSafetyGuard before actuation.
                if self.safety_guard is not None and mode != "dry_run":
                    for op_line in reflex.ops:
                        op_head = op_line.strip().split(None, 1)[0].lower() if op_line.strip() else "act"
                        guard_res = await self.safety_guard.guard_action(
                            op=op_head,
                            text=op_line,
                            app_name=app_name or "",
                            window_title=win_title,
                            dry_run=False,
                        )
                        if not guard_res.get("allowed"):
                            verdict = guard_res.get("verdict") or {}
                            await self.emit_step(
                                "safety",
                                f"Reflex [{reflex.intent}] blocked by TwoTierSafetyGuard: {verdict.get('reason') or 'unsafe'}",
                            )
                            if reflex.rule_id:
                                await asyncio.to_thread(
                                    memory_store.record_knowledge_outcome,
                                    reflex.rule_id,
                                    succeeded=False,
                                    reason=f"Blocked by TwoTierSafetyGuard: {verdict.get('reason') or 'unsafe'}",
                                )
                            await event_hub.emit({"type": "command_badge", "badge": None})
                            await event_hub.emit({"type": "notch_state", "state": "idle"})
                            return {
                                "ok": False,
                                "blocked": True,
                                "verified": False,
                                "mode": mode,
                                "source": "reflex",
                                "reflex": reflex.to_dict(),
                                "error": verdict.get("reason") or "Reflex blocked by safety gate.",
                                "safety": guard_res,
                                "steps": [],
                            }

                self._last_attempted_action = "; ".join(reflex.ops)[:200]
                await self.emit_step(
                    "decide",
                    f"Reflex [{reflex.intent}] ({reflex.latency_ms:.2f}ms)",
                    {"reflex": reflex.to_dict()},
                )
                if self.batch_actuator is not None:
                    res = await self._execute_via_batch_actuator(reflex.ops, mode=mode, frame=last_frame)
                else:
                    res = {"ok": True, "ops": list(reflex.ops), "mode": mode}
                reflex_ok = bool(res.get("ok", True))
                if reflex.rule_id and mode != "dry_run":
                    await asyncio.to_thread(
                        memory_store.record_knowledge_outcome,
                        reflex.rule_id,
                        succeeded=reflex_ok,
                        reason=f"Reflex [{reflex.intent}] execution ok={reflex_ok}",
                    )
                telemetry.record_stage(
                    "e2e_turn_ms",
                    (time.perf_counter() - t_turn_start) * 1000.0,
                    meta={"source": "reflex", "intent": reflex.intent, "mode": mode},
                )
                await event_hub.emit({"type": "command_badge", "badge": None})
                await event_hub.emit({"type": "notch_state", "state": "idle"})
                return {
                    "ok": reflex_ok,
                    "verified": reflex_ok,
                    "mode": mode,
                    "source": "reflex",
                    "reflex": reflex.to_dict(),
                    "result": res,
                    "steps": [{"command": op, "op": "reflex", "result": res, "verified": reflex_ok} for op in reflex.ops],
                }

        # PAHF pre-action clarification: emit at most one concise monochrome prompt on ambiguous personal alias
        clarification = detect_personal_alias_ambiguity(instruction, store=memory_store)
        if clarification is not None:
            await event_hub.emit(clarification)
            await event_hub.emit({"type": "transcript", "role": "assistant", "text": clarification["question"]})
            await event_hub.emit({"type": "command_badge", "badge": None})
            await event_hub.emit({"type": "notch_state", "state": "idle"})
            return {
                "ok": True,
                "needs_clarification": True,
                "clarification": clarification,
                "mode": mode,
                "source": "pahf_clarification",
                "steps": [],
            }

        if is_duplex:
            self.start_session()

        current_frame: ScreenFrame | None = None
        current_obs: dict[str, Any] | None = None
        if is_duplex and self.grounder is not None and hasattr(self.grounder, "get_snapshot"):
            snap = self.grounder.get_snapshot()
            if snap is not None:
                current_obs = {
                    "ok": True,
                    "parser_backend": "shadow_grounder",
                    "elements": [e.to_dict() if hasattr(e, "to_dict") else e for e in (getattr(snap, "elements", None) or [])],
                    "element_count": len(getattr(snap, "elements", None) or []),
                }
        if current_obs is None:
            await self.emit_step("observe", "Capturing current screen inference...")
            current_frame, current_obs = await self._capture_page_inference(
                mode=mode,
                include_omni=(mode != "dry_run" and not is_duplex),
                emit_preview=True,
            )
            if current_obs and current_obs.get("ok") and current_obs.get("parser_backend") == "omniparser-v2":
                await self.emit_step(
                    "observe",
                    f"Detected {current_obs.get('element_count', 0)} UI elements "
                    f"({current_obs.get('detector_version', 'v2')}, {current_obs.get('device')}, {current_obs.get('latency_ms')}ms)",
                )

        decision = await self.decide(instruction, current_frame)
        await self.emit_step("decide", decision.get("summary") or "Proceeding to plan", decision)
        if decision.get("should_act") is False:
            await event_hub.emit({"type": "notch_state", "state": "idle"})
            return {"ok": True, "skipped": True, "decision": decision}

        include_screen = bool(decision.get("needs_screen", True))
        if (
            include_screen
            and current_frame is not None
            and current_obs is None
            and mode == "dry_run"
            and config_manager.settings.provider_mode != "demo"
            and omniparser_available()
        ):
            _, current_obs = await self._capture_page_inference(
                mode=mode,
                include_omni=True,
                emit_preview=True,
            )

        dropped = [self._dropped_files[fid] for fid in (dropped_file_ids or []) if fid in self._dropped_files]
        executed: list[dict[str, Any]] = []
        started_at = time.time()
        t_plan = time.perf_counter()
        consecutive_failures = 0
        task_done = False

        env_profile = await asyncio.to_thread(environment_cache.get)
        env_context = env_profile.format_prompt_block()
        init_win = current_frame.active_window if current_frame else ""
        init_wm = current_frame.wm_class if current_frame else ""
        skill_context, matched_skills = await asyncio.to_thread(
            skill_registry.build_prompt_block,
            env=env_profile,
            wm_class=init_wm,
            window_title=init_win,
            instruction=instruction,
        )
        matched_skill_ids = [str(s["id"]) for s in matched_skills]
        relevant_lessons = await asyncio.to_thread(
            memory_store.get_relevant_lessons,
            wm_class=init_wm,
            window_title=init_win,
            os_key=f"{env_profile.distro_id} {env_profile.desktop} {env_profile.os_name}",
            instruction=instruction,
        )
        applied_lesson_ids = [str(l["id"]) for l in relevant_lessons]
        lessons_context = format_lessons_for_prompt(relevant_lessons)
        self._turn_env_context = env_context
        self._turn_skill_context = skill_context
        self._turn_lessons_context = lessons_context
        try:
            recent_eps = await asyncio.to_thread(memory_store.list_episodes, 2)
        except Exception:
            recent_eps = []
        recent_lines: list[str] = []
        for ep in (recent_eps or [])[:2]:
            ep_instr = str(ep.get("instruction") or "").strip()[:120]
            if not ep_instr:
                continue
            ep_steps = ep.get("steps") or []
            ep_final_win = str(
                (ep_steps[-1].get("after_inference") or {}).get("active_window")
                if ep_steps and isinstance(ep_steps[-1], dict)
                else (ep.get("initial_window") or "")
            )
            mismatch = check_destination_mismatch(ep_instr, ep_final_win)
            ep_ok = bool(ep.get("verified_ok")) and not mismatch
            ep_sum = str(ep.get("summary") or "").strip()[:140]
            outcome = "ok" if ep_ok else "unverified"
            line = f'- "{ep_instr}" -> {outcome}'
            if mismatch:
                line += f" ({mismatch})"
            elif ep_sum:
                line += f" ({ep_sum})"
            recent_lines.append(line)
        self._turn_recent_tasks_context = "\n".join(recent_lines)
        await event_hub.emit(
            {
                "type": "active_skills",
                "skills": matched_skills,
                "lessons": relevant_lessons,
                "environment": env_profile.to_dict(),
            }
        )
        if matched_skills:
            names = ", ".join(s["name"] for s in matched_skills)
            await self.emit_step("decide", f"Loaded skills: {names}", {"skill_ids": matched_skill_ids})

        try:
            mutating_step_count = 0
            repeated_cycle_count = 0
            action_signatures: list[str] = []
            while mutating_step_count < _MAX_FEEDBACK_STEPS and len(executed) < _MAX_TOTAL_COMMANDS and not task_done:
                if safety_controller.is_killed or safety_controller.human_takeover:
                    break

                parser = StreamingLineParser()
                self._turn_stream_error = None
                pass_needs_replan = False
                pass_had_mutating = False
                pass_had_navigation = False
                pass_ended_with_done = False
                last_mutating_ver: dict[str, Any] = {}

                async def _run_cmd(cmd: ParsedCommand) -> bool:
                    nonlocal current_frame, current_obs, consecutive_failures, task_done, mutating_step_count
                    nonlocal pass_needs_replan, pass_had_mutating, pass_had_navigation
                    nonlocal pass_ended_with_done, last_mutating_ver, mode, repeated_cycle_count

                    if mode_override is None:
                        mode = config_manager.settings.execution_mode

                    await self.emit_step("line_parse", cmd.format_badge())
                    before_frame = current_frame
                    before_obs = current_obs

                    res = await self.execute_command(cmd, mode=mode, frame=before_frame, skip_post_verify=True)
                    skip_inline_vlm = is_duplex and cmd.op in _BATCH_ACTUATOR_OPS
                    if skip_inline_vlm:
                        ok_res = bool(res.get("ok", False))
                        prev_snap = None
                        after_snap = None
                        delta_text = ""
                        page_changed = False
                        if self.grounder is not None and hasattr(self.grounder, "get_snapshot"):
                            prev_snap = self.grounder.get_snapshot()
                            if hasattr(self.grounder, "is_running") and self.grounder.is_running() and hasattr(self.grounder, "async_wait_for_settle"):
                                try:
                                    prev_fid = self.grounder.latest_dirty_frame_id() if hasattr(self.grounder, "latest_dirty_frame_id") else None
                                    await self.grounder.async_wait_for_settle(prev_frame_id=prev_fid, timeout_ms=120.0)
                                except Exception:
                                    pass
                            after_snap = self.grounder.get_snapshot()
                            if after_snap is not None:
                                current_obs = {
                                    "ok": True,
                                    "parser_backend": "shadow_grounder",
                                    "active_window": getattr(after_snap, "window_title", "") or (before_frame.active_window if before_frame else ""),
                                    "elements": [e.to_dict() if hasattr(e, "to_dict") else e for e in (getattr(after_snap, "elements", None) or [])],
                                    "element_count": len(getattr(after_snap, "elements", None) or []),
                                }
                            if diff_ui_snapshots is not None and before_obs is not None and current_obs is not None:
                                try:
                                    delta_text = str(diff_ui_snapshots(before_obs, current_obs) or "")
                                except Exception:
                                    delta_text = ""
                            page_changed = bool(
                                delta_text
                                or (
                                    prev_snap is not None
                                    and after_snap is not None
                                    and getattr(after_snap, "frame_id", None) != getattr(prev_snap, "frame_id", None)
                                )
                            )
                        ver_dict = {
                            "verified": ok_res,
                            "method": "shadow_stream",
                            "evidence": (
                                f"ShadowGrounder delta detected: {delta_text[:120]}"
                                if delta_text
                                else "Evaluated via ShadowGrounder snapshot."
                            ),
                            "page_changed": page_changed,
                            "diff": {
                                "delta_text": delta_text,
                                "window_changed": bool(
                                    prev_snap is not None
                                    and after_snap is not None
                                    and getattr(prev_snap, "window_title", "") != getattr(after_snap, "window_title", "")
                                ),
                                "before_count": int((before_obs or {}).get("element_count", 0) or 0),
                                "after_count": int((current_obs or {}).get("element_count", 0) or 0),
                            },
                            "before_summary": {"active_window": before_frame.active_window if before_frame else ""},
                            "after_summary": {"active_window": (current_obs or {}).get("active_window") or (before_frame.active_window if before_frame else "")},
                        }
                        step_entry = {
                            "command": cmd.raw,
                            "op": cmd.op,
                            "result": res,
                            "verified": ok_res,
                            "verification": ver_dict,
                            "before_inference": ver_dict["before_summary"],
                            "after_inference": ver_dict["after_summary"],
                        }
                        executed.append(step_entry)
                        if cmd.op not in _NON_BUDGET_OPS:
                            mutating_step_count += 1
                        if not ok_res:
                            consecutive_failures += 1
                            pass_needs_replan = True
                            if consecutive_failures >= _MAX_STEP_RETRIES:
                                task_done = True
                            return False
                        pass_had_mutating = True
                        last_mutating_ver = ver_dict
                        consecutive_failures = 0
                        action_signatures.append(f"{cmd.op}:{cmd.raw}")
                        cycle_len = detect_action_cycle(action_signatures)
                        if cycle_len is not None:
                            repeated_cycle_count += 1
                            pass_needs_replan = True
                            await self.emit_step("verify", f"Cycle detected (k={cycle_len}, repeat={repeated_cycle_count}); triggering replan.")
                            if repeated_cycle_count >= 2:
                                task_done = True
                            return False
                        return True

                    ver, after_frame, after_obs = await self._verify_executed_step(
                        instruction=instruction,
                        cmd=cmd,
                        mode=mode,
                        action_res=res,
                        before_frame=before_frame,
                        before_obs=before_obs,
                    )

                    if after_frame is not None:
                        current_frame = after_frame
                        current_obs = after_obs

                    ver_dict = ver.to_dict()
                    step_entry = {
                        "command": cmd.raw,
                        "op": cmd.op,
                        "result": res,
                        "verified": ver.verified,
                        "verification": ver_dict,
                        "before_inference": ver.before_summary,
                        "after_inference": ver.after_summary,
                    }
                    executed.append(step_entry)
                    if cmd.op not in _NON_BUDGET_OPS:
                        mutating_step_count += 1

                    if cmd.op in {"done", "answer"}:
                        task_done = True
                        pass_ended_with_done = True
                        return False

                    if cmd.op in {"say", "wait", "guide", "find", "note", "fetch"}:
                        return True

                    pass_had_mutating = True
                    if cmd.op == "open":
                        pass_had_navigation = True
                    last_mutating_ver = ver_dict
                    if not ver.verified:
                        consecutive_failures += 1
                        pass_needs_replan = True
                    else:
                        consecutive_failures = 0
                    action_signatures.append(f"{cmd.op}:{cmd.raw}")
                    cycle_len = detect_action_cycle(action_signatures)
                    if cycle_len is not None:
                        repeated_cycle_count += 1
                        cycle_hint = (
                            f"Detected repeating {cycle_len}-step action cycle. "
                            "Do NOT repeat the same action sequence; stop looping and try a different control or strategy."
                        )
                        existing_hint = str(executed[-1]["verification"].get("correction_hint") or "").strip()
                        executed[-1]["verification"]["correction_hint"] = (
                            f"{existing_hint} {cycle_hint}".strip() if existing_hint else cycle_hint
                        )
                        pass_needs_replan = True
                        await self.emit_step("verify", f"Cycle detected (k={cycle_len}, repeat={repeated_cycle_count}); triggering replan.")
                        if consecutive_failures >= _MAX_STEP_RETRIES or repeated_cycle_count >= 2:
                            task_done = True
                        return False
                    if not ver.verified:
                        if consecutive_failures >= _MAX_STEP_RETRIES:
                            await event_hub.emit(
                                {
                                    "type": "transcript",
                                    "role": "system",
                                    "text": f"Step '{cmd.format_badge()}' could not be verified: {ver.evidence}",
                                }
                            )
                            task_done = True
                        return False

                    return True

                async for chunk in self._stream_planner_chunks(
                    instruction,
                    mode,
                    current_frame,
                    dropped,
                    include_screen=(include_screen or bool(executed)),
                    observation=current_obs,
                    step_history=executed or None,
                ):
                    if safety_controller.is_killed or safety_controller.human_takeover or task_done or pass_needs_replan:
                        break
                    for cmd in parser.feed(chunk):
                        if self._should_replan_for_stale_state(cmd, pass_had_mutating, executed):
                            pass_needs_replan = True
                            break
                        keep_going = await _run_cmd(cmd)
                        if not keep_going or mutating_step_count >= _MAX_FEEDBACK_STEPS or len(executed) >= _MAX_TOTAL_COMMANDS:
                            break
                    if pass_needs_replan or task_done or mutating_step_count >= _MAX_FEEDBACK_STEPS or len(executed) >= _MAX_TOTAL_COMMANDS:
                        break

                if (
                    not self._turn_stream_error
                    and not pass_needs_replan
                    and not task_done
                    and not safety_controller.is_killed
                    and not safety_controller.human_takeover
                ):
                    for cmd in parser.flush():
                        if mutating_step_count >= _MAX_FEEDBACK_STEPS or len(executed) >= _MAX_TOTAL_COMMANDS:
                            break
                        if self._should_replan_for_stale_state(cmd, pass_had_mutating, executed):
                            pass_needs_replan = True
                            break
                        keep_going = await _run_cmd(cmd)
                        if not keep_going:
                            break

                # Terminate cleanly if pass emitted nothing new, or completed cleanly without needing re-observation
                if task_done:
                    break
                if not pass_needs_replan:
                    last_ver = last_mutating_ver or ((executed[-1].get("verification") or {}) if executed else {})
                    if pass_ended_with_done and (not pass_had_mutating or last_ver.get("verified")):
                        break
                    if not pass_had_mutating:
                        break
                    # If the last mutating step changed the page or opened a URL and planner hasn't emitted `done`, loop once more on the new page!
                    if not last_ver.get("page_changed") and not pass_had_navigation:
                        break

            logger.info(
                "run_task(%r) mode=%s steps=%d verified=%d ms=%d",
                instruction[:60],
                mode,
                len(executed),
                sum(1 for s in executed if s.get("verified")),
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
            self._turn_env_context = ""
            self._turn_skill_context = ""
            self._turn_lessons_context = ""
            self._turn_recent_tasks_context = ""
            self._turn_notes = {}
            self._turn_sources = []
            self._prev_som_snapshot = None
            self._turn_stream_error = None
            await event_hub.emit({"type": "command_badge", "badge": None})
            await event_hub.emit({"type": "notch_state", "state": "idle"})

        # End-of-task Assessor check (ported from NVIDIA/NOCA): do not equate finished steps with task success
        skill_ver_checks = await asyncio.to_thread(skill_registry.extract_verification_checks, matched_skill_ids)
        assessment = await assess_task_completion(
            instruction=instruction,
            mode=mode,
            steps=executed,
            final_frame=current_frame,
            final_obs=current_obs,
            skill_verification_notes=skill_ver_checks,
            consecutive_failures=consecutive_failures,
            killed=safety_controller.is_killed,
        )
        await self.emit_step(
            "verify",
            f"[Assessor:{assessment.status.upper()}] {assessment.conclusion}",
            {"assessment": assessment.to_dict()},
        )
        final_verified = (consecutive_failures == 0) and (
            not executed or bool(executed[-1].get("verified", True))
        ) and assessment.satisfied
        episode_id: str | None = None
        if mode not in {"dry_run", "guide"} and executed:
            try:
                ep_summary = str(assessment.conclusion or decision.get("summary") or "")
                ep = await asyncio.to_thread(
                    memory_store.record_episode,
                    instruction=instruction,
                    mode=mode,
                    os_profile=f"{env_profile.distro_pretty or env_profile.os_name} | {env_profile.desktop}",
                    initial_app=init_wm,
                    initial_window=init_win,
                    active_skill_ids=matched_skill_ids,
                    applied_lesson_ids=applied_lesson_ids,
                    started_at=started_at,
                    ended_at=time.time(),
                    verified_ok=final_verified,
                    steps=executed,
                    summary=ep_summary,
                )
                episode_id = str(ep.get("id") or "")
                self._last_episode_id = episode_id or None
                for lid in applied_lesson_ids:
                    await asyncio.to_thread(memory_store.record_lesson_outcome, lid, succeeded=final_verified)
                # Locked decision #2: reflect ONLY when retries occurred or verification failed
                if episode_id and should_reflect(ep):
                    task = asyncio.create_task(reflect_on_episode(episode_id))
                    self._background_tasks.add(task)
                    task.add_done_callback(self._background_tasks.discard)
                await event_hub.emit(
                    {
                        "type": "episode_recorded",
                        "episode_id": episode_id,
                        "verified_ok": final_verified,
                        "had_retries": bool(ep.get("had_retries")),
                        "active_skills": matched_skills,
                        "assessment": assessment.to_dict(),
                    }
                )
            except Exception as exc:
                logger.warning("Episode recording skipped: %s", exc)
        telemetry.record_stage(
            "e2e_turn_ms",
            (time.perf_counter() - t_turn_start) * 1000.0,
            meta={"source": self._transport_mode(), "mode": mode, "steps": len(executed)},
        )
        is_demo = s.provider_mode == "demo" or s.planner_model == "demo" if (s := config_manager.settings) else False
        return {
            "ok": not safety_controller.is_killed and (final_verified or mode in {"dry_run", "guide"}),
            "verified": final_verified,
            "assessment": assessment.to_dict(),
            "mode": mode,
            "demo": is_demo,
            "decision": decision,
            "steps": executed,
            "episode_id": episode_id,
            "active_skills": matched_skills,
            "applied_lessons": applied_lesson_ids,
        }

    async def run_single_command(self, command_line: str, mode_override: str | None = None) -> dict[str, Any]:
        """Parse and execute a single atomic command line with BEFORE-vs-AFTER inference check."""
        safety_controller.reset()
        cmd = parse_command_line(command_line)
        if cmd is None:
            return {"ok": False, "error": f"Invalid command syntax: {command_line}"}
        mode = mode_override or config_manager.settings.execution_mode
        before_frame, before_obs = await self._capture_page_inference(
            mode=mode,
            include_omni=(mode not in {"dry_run", "guide"}),
            emit_preview=False,
        )
        await self.emit_step("line_parse", cmd.format_badge())
        res = await self.execute_command(cmd, mode=mode, frame=before_frame, skip_post_verify=True)
        ver, _, _ = await self._verify_executed_step(
            instruction=cmd.raw,
            cmd=cmd,
            mode=mode,
            action_res=res,
            before_frame=before_frame,
            before_obs=before_obs,
        )
        res["verified"] = ver.verified
        res["verification"] = ver.to_dict()
        return res

    def _on_epoch_takeover(self, _epoch: int, reason: str = "") -> None:
        """Capture manual human takeover deltas safely (never in excluded apps or password fields)."""
        if "takeover" not in (reason or "").lower() and "mouse" not in (reason or "").lower():
            return
        if not self._last_instruction:
            return
        last_frame = getattr(screen_stream, "last_frame", None)
        app_name = str(getattr(last_frame, "wm_class", "") or "") if last_frame else ""
        win_title = str(getattr(last_frame, "active_window", "") or "") if last_frame else ""
        try:
            record_takeover_delta(
                instruction=self._last_instruction,
                attempted_action=self._last_attempted_action,
                app_name=app_name,
                window_title=win_title,
                store=memory_store,
            )
        except Exception as exc:
            logger.debug("Takeover delta recording skipped: %s", exc)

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
