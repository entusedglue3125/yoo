"""Code-enforced safety gate, global Double-Esc kill switch, and instant human mouse takeover."""

from __future__ import annotations

import asyncio
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

_DELETE_PATTERNS = [
    re.compile(r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+|/)", re.IGNORECASE),
    re.compile(r"\b(rmdir|shred|unlink|mkfs|dd|fdisk|parted|wipefs)\b", re.IGNORECASE),
    re.compile(r"\b(DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE\s+TABLE)\b", re.IGNORECASE),
    re.compile(r"\b(delete|remove\s+permanently|empty\s+trash|erase)\b", re.IGNORECASE),
]
_SEND_MESSAGE_PATTERNS = [
    re.compile(r"\b(send\s+(email|mail|message|dm|reply|tweet)|post\s+to|submit\s+form)\b", re.IGNORECASE),
    re.compile(r"\b(sendmail|mutt|msmtp|mail\s+-s)\b", re.IGNORECASE),
]
_PAYMENT_PATTERNS = [
    re.compile(r"\b(pay\s+now|checkout|place\s+order|complete\s+purchase|buy\s+now|wire\s+transfer|send\s+money)\b", re.IGNORECASE),
]
_PASSWORD_PATTERNS = [
    re.compile(r"\b(password|passcode|passphrase|pin\s+code|cvv|secret\s+key|one-time\s+code|otp)\b", re.IGNORECASE),
]
_DESTRUCTIVE_SHELL_PATTERNS = [
    re.compile(r"\b(shutdown|reboot|poweroff|halt|init\s+0)\b", re.IGNORECASE),
    re.compile(r"\bkill\s+-9\b|\bkillall\b|\bpkill\b", re.IGNORECASE),
    re.compile(r"\bchmod\s+(-R\s+)?777\b", re.IGNORECASE),
    re.compile(r"(curl|wget)[^|]*\|\s*(sh|bash|zsh)", re.IGNORECASE),
    re.compile(r"\bsudo\b", re.IGNORECASE),
]


@dataclass(frozen=True)
class SafetyDecision:
    requires_confirmation: bool
    category: str | None = None
    reason: str | None = None


def classify_action_risk(
    command_type: str,
    raw_command: str,
    target_text: str = "",
) -> SafetyDecision:
    """Deterministic Python-enforced safety classification for OS actions."""
    combined = f"{command_type} {raw_command} {target_text}".strip()

    for pat in _DELETE_PATTERNS:
        if pat.search(combined):
            return SafetyDecision(True, "delete_file", f"Deletion pattern matched: {pat.pattern}")

    for pat in _DESTRUCTIVE_SHELL_PATTERNS:
        if pat.search(combined):
            return SafetyDecision(True, "destructive_shell", f"Restricted shell pattern matched: {pat.pattern}")

    for pat in _PAYMENT_PATTERNS:
        if pat.search(combined):
            return SafetyDecision(True, "payment", f"Financial/payment action matched: {pat.pattern}")

    for pat in _SEND_MESSAGE_PATTERNS:
        if pat.search(combined):
            return SafetyDecision(True, "send_message", f"Outbound message/email action matched: {pat.pattern}")

    for pat in _PASSWORD_PATTERNS:
        if pat.search(combined):
            return SafetyDecision(True, "password_entry", f"Credential/password entry matched: {pat.pattern}")

    return SafetyDecision(False, None, None)


@dataclass
class PendingConfirmation:
    action_id: str
    category: str
    summary: str
    details: dict[str, Any]
    future: asyncio.Future[bool] = field(default_factory=lambda: asyncio.get_running_loop().create_future())


def _point_to_segment_distance(px: float, py: float, sx: float, sy: float, ex: float, ey: float) -> float:
    """Minimum Euclidean distance from point (px, py) to line segment (sx, sy) -> (ex, ey)."""
    dx = ex - sx
    dy = ey - sy
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-6:
        return math.hypot(px - ex, py - ey)
    t = max(0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / len_sq))
    proj_x = sx + t * dx
    proj_y = sy + t * dy
    return math.hypot(px - proj_x, py - proj_y)


class SafetyController:
    """Coordinates confirmations, Double-Esc / UI kill switch, and human mouse takeover."""

    def __init__(self) -> None:
        self._killed = False
        self._human_takeover = False
        self._pending: dict[str, PendingConfirmation] = {}
        self._kill_listeners: list[Callable[[], Awaitable[None]]] = []
        self._takeover_listeners: list[Callable[[str], Awaitable[None]]] = []
        self._drive_active = False
        self._expected_cursor: tuple[int, int] | None = None
        self._move_start: tuple[int, int] | None = None
        self._expected_waypoints: list[tuple[int, int]] | None = None
        self._last_pointer: tuple[int, int] | None = None
        self._expectation_grace_until: float = 0.0

    @property
    def is_killed(self) -> bool:
        return self._killed

    @property
    def human_takeover(self) -> bool:
        return self._human_takeover

    def reset(self) -> None:
        self._killed = False
        self._human_takeover = False

    def clear_human_takeover(self) -> None:
        self._human_takeover = False

    def record_pointer(self, x: int, y: int) -> None:
        self._last_pointer = (int(x), int(y))

    def set_drive_cursor_expectation(
        self,
        active: bool,
        pos: tuple[int, int] | None = None,
        start_pos: tuple[int, int] | None = None,
        waypoints: list[tuple[int, int]] | None = None,
    ) -> None:
        if active:
            self._drive_active = True
            self._expectation_grace_until = 0.0
            self._expected_cursor = pos
            if start_pos is not None:
                self._move_start = start_pos
            elif self._last_pointer is not None:
                self._move_start = self._last_pointer
            else:
                self._move_start = pos
            self._expected_waypoints = waypoints
        else:
            self._drive_active = False
            self._expected_cursor = None
            self._move_start = None
            self._expected_waypoints = None
            self._expectation_grace_until = time.monotonic() + 0.15

    def register_kill_listener(self, cb: Callable[[], Awaitable[None]]) -> None:
        if cb not in self._kill_listeners:
            self._kill_listeners.append(cb)

    def unregister_kill_listener(self, cb: Callable[[], Awaitable[None]]) -> None:
        if cb in self._kill_listeners:
            self._kill_listeners.remove(cb)

    def register_takeover_listener(self, cb: Callable[[str], Awaitable[None]]) -> None:
        if cb not in self._takeover_listeners:
            self._takeover_listeners.append(cb)

    async def trigger_kill_switch(self, reason: str = "Double-Esc / Kill switch triggered.") -> int:
        """Immediately halt all automation, deny pending confirmations, and abort active streams."""
        self._killed = True
        self._drive_active = False
        cancelled_count = 0
        for pending in list(self._pending.values()):
            if not pending.future.done():
                pending.future.set_result(False)
                cancelled_count += 1
        self._pending.clear()

        for listener in list(self._kill_listeners):
            try:
                await listener()
            except Exception:
                pass
        return cancelled_count

    async def trigger_human_takeover(self, x: int, y: int) -> None:
        """Yield control immediately when the user physically moves the mouse during Drive mode."""
        if not self._drive_active or self._human_takeover:
            return
        self._human_takeover = True
        self._drive_active = False
        msg = f"Physical mouse movement detected at ({x}, {y}) — Yoo yielded control."
        for cb in list(self._takeover_listeners):
            try:
                await cb(msg)
            except Exception:
                pass

    def check_mouse_movement(self, x: int, y: int, loop: asyncio.AbstractEventLoop) -> None:
        self._last_pointer = (int(x), int(y))
        if not self._drive_active or self._expected_cursor is None:
            return
        if time.monotonic() < self._expectation_grace_until:
            return
        if self._expected_waypoints and len(self._expected_waypoints) >= 2:
            dists = [
                _point_to_segment_distance(
                    float(x),
                    float(y),
                    float(self._expected_waypoints[i][0]),
                    float(self._expected_waypoints[i][1]),
                    float(self._expected_waypoints[i + 1][0]),
                    float(self._expected_waypoints[i + 1][1]),
                )
                for i in range(len(self._expected_waypoints) - 1)
            ]
            min_dist = min(dists)
        else:
            ex, ey = self._expected_cursor
            sx, sy = self._move_start or (ex, ey)
            min_dist = _point_to_segment_distance(float(x), float(y), float(sx), float(sy), float(ex), float(ey))
        if min_dist > 55.0:
            loop.call_soon_threadsafe(lambda: asyncio.create_task(self.trigger_human_takeover(x, y)))

    async def request_confirmation(
        self,
        category: str,
        summary: str,
        details: dict[str, Any],
        notify_ui: Callable[[dict[str, Any]], Awaitable[None]],
        timeout_seconds: float = 60.0,
    ) -> bool:
        if self._killed or self._human_takeover:
            return False

        action_id = uuid.uuid4().hex[:10]
        pending = PendingConfirmation(
            action_id=action_id,
            category=category,
            summary=summary,
            details=details,
        )
        self._pending[action_id] = pending

        await notify_ui(
            {
                "type": "confirmation_required",
                "action_id": action_id,
                "category": category,
                "summary": summary,
                "details": details,
            }
        )

        try:
            return await asyncio.wait_for(pending.future, timeout=timeout_seconds)
        except asyncio.TimeoutError:
            return False
        finally:
            self._pending.pop(action_id, None)

    def resolve_confirmation(self, action_id: str, approved: bool) -> bool:
        pending = self._pending.get(action_id)
        if not pending or pending.future.done():
            return False
        pending.future.set_result(approved)
        return True

    def resolve_latest_by_voice(self, approved: bool) -> str | None:
        if not self._pending:
            return None
        latest_id = list(self._pending.keys())[-1]
        if self.resolve_confirmation(latest_id, approved):
            return latest_id
        return None


class InputWatchers:
    """Background pynput listeners for Double-Esc kill switch and human mouse takeover."""

    def __init__(self, controller: SafetyController) -> None:
        self.controller = controller
        self._kb_listener: Any = None
        self._mouse_listener: Any = None
        self._last_esc_ts: float = 0.0
        self._loop: asyncio.AbstractEventLoop | None = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        try:
            from pynput import keyboard, mouse  # type: ignore[import-untyped]

            def on_press(key: Any) -> None:
                if key == keyboard.Key.esc:
                    now = time.monotonic()
                    if now - self._last_esc_ts <= 0.45:
                        self._last_esc_ts = 0.0
                        if self._loop and self._loop.is_running():
                            self._loop.call_soon_threadsafe(
                                lambda: asyncio.create_task(
                                    self.controller.trigger_kill_switch("Double-Esc pressed.")
                                )
                            )
                    else:
                        self._last_esc_ts = now

            def on_move(x: int, y: int) -> None:
                self.controller.record_pointer(int(x), int(y))
                if self._loop and self._loop.is_running():
                    self.controller.check_mouse_movement(int(x), int(y), self._loop)

            self._kb_listener = keyboard.Listener(on_press=on_press)
            self._kb_listener.daemon = True
            self._kb_listener.start()

            self._mouse_listener = mouse.Listener(on_move=on_move)
            self._mouse_listener.daemon = True
            self._mouse_listener.start()
        except Exception:
            # Headless environment or missing input permissions
            self._kb_listener = None
            self._mouse_listener = None

    def stop(self) -> None:
        for listener in (self._kb_listener, self._mouse_listener):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
        self._kb_listener = None
        self._mouse_listener = None


safety_controller = SafetyController()
input_watchers = InputWatchers(safety_controller)
