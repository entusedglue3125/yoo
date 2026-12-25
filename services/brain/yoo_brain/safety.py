"""Code-enforced safety gate, global Double-Esc kill switch, and instant human mouse takeover."""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

RiskLevel = Literal["low", "medium", "high", "critical"]


@dataclass(frozen=True)
class SafetyClearance:
    """Capability token proving an action passed the ingress safety gate."""

    source: str
    action: str
    epoch: int = 0
    tier: int = 1
    allowed: bool = True
    reason: str = ""


@dataclass(frozen=True)
class SafetyRule:
    """Canonical deterministic safety rule shared by SafetyController and TwoTierSafetyGuard."""

    name: str
    risk_level: RiskLevel
    category: str
    pattern: re.Pattern[str]
    reason: str


HIGH_STAKES_RULES: tuple[SafetyRule, ...] = (
    # --- File / Disk Destruction ---
    SafetyRule(
        "destructive_shell_rm",
        "critical",
        "delete_file",
        re.compile(
            r"\brm\s+((?:-[a-zA-Z]*[rf][a-zA-Z]*|--recursive|--force)\b|\s*/)|\bshutil\.rmtree\b",
            re.IGNORECASE,
        ),
        "Destructive file removal command detected.",
    ),
    SafetyRule(
        "destructive_file_ops",
        "critical",
        "delete_file",
        re.compile(r"\b(rmdir|shred|unlink|mkfs|dd|fdisk|parted|wipefs)\b", re.IGNORECASE),
        "Destructive file or disk utility detected.",
    ),
    SafetyRule(
        "destructive_mv_null",
        "critical",
        "delete_file",
        re.compile(r"\bmv\b[^\n;|&]*\s+/dev/null\b", re.IGNORECASE),
        "Moving data to /dev/null detected.",
    ),
    SafetyRule(
        "destructive_sql_drop",
        "critical",
        "delete_file",
        re.compile(r"\b(DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE\s+TABLE)\b", re.IGNORECASE),
        "Destructive database statement detected.",
    ),
    SafetyRule(
        "destructive_disk_format",
        "critical",
        "delete_file",
        re.compile(r"\bformat\s+(disk|drive|volume|[a-z]:)\b", re.IGNORECASE),
        "Disk formatting action detected.",
    ),
    SafetyRule(
        "irreversible_delete",
        "high",
        "delete_file",
        re.compile(r"\b(delete|remove\s+permanently|empty\s+trash|erase)\b", re.IGNORECASE),
        "Delete or erase action detected.",
    ),
    # --- Destructive / Privileged Shell ---
    SafetyRule(
        "system_power",
        "critical",
        "destructive_shell",
        re.compile(r"\b(shutdown|reboot|poweroff|halt|init\s+0)\b", re.IGNORECASE),
        "System shutdown/reboot command detected.",
    ),
    SafetyRule(
        "process_kill",
        "high",
        "destructive_shell",
        re.compile(r"\bkill\s+-9\b|\bkillall\b|\bpkill\b", re.IGNORECASE),
        "Forceful process termination command detected.",
    ),
    SafetyRule(
        "insecure_chmod",
        "high",
        "destructive_shell",
        re.compile(r"\bchmod\s+(-R\s+)?777\b", re.IGNORECASE),
        "Overly permissive chmod 777 command detected.",
    ),
    SafetyRule(
        "remote_pipe_shell",
        "critical",
        "destructive_shell",
        re.compile(r"(curl|wget)[^|]*\|\s*(sh|bash|zsh)\b", re.IGNORECASE),
        "Remote script piped to shell detected.",
    ),
    SafetyRule(
        "dynamic_code_exec",
        "high",
        "destructive_shell",
        re.compile(r"\beval\b|\bbase64\s+(?:-d|--decode)\b", re.IGNORECASE),
        "Dynamic eval or base64 decode execution detected.",
    ),
    SafetyRule(
        "privileged_sudo",
        "high",
        "destructive_shell",
        re.compile(r"\bsudo\b", re.IGNORECASE),
        "Privileged sudo execution detected.",
    ),
    # --- Financial / Payment ---
    SafetyRule(
        "financial_action",
        "critical",
        "payment",
        re.compile(
            r"\b(pay\s+now|checkout|place\s+order|complete\s+purchase|buy\s+now|wire\s+transfer|send\s+money)\b",
            re.IGNORECASE,
        ),
        "Financial or payment action detected.",
    ),
    # --- Outbound Messaging (no bare \bsend\b false positives) ---
    SafetyRule(
        "outbound_send",
        "high",
        "send_message",
        re.compile(
            r"\b(send\s+(?:an?\s+)?(?:email|mail|message|dm|reply|tweet)|post\s+to|submit\s+form)\b"
            r"|\b(sendmail|mutt|msmtp|mail\s+-s)\b",
            re.IGNORECASE,
        ),
        "Outbound message/email/form submission detected.",
    ),
    # --- Credentials / Password Entry ---
    SafetyRule(
        "password_entry",
        "critical",
        "password_entry",
        re.compile(
            r"\b(password|passcode|passphrase|pin\s+code|cvv|secret\s+key|one-time\s+code|otp)\b",
            re.IGNORECASE,
        ),
        "Credential/password entry detected.",
    ),
)

_DELETE_PATTERNS = [r.pattern for r in HIGH_STAKES_RULES if r.category == "delete_file"]
_SEND_MESSAGE_PATTERNS = [r.pattern for r in HIGH_STAKES_RULES if r.category == "send_message"]
_PAYMENT_PATTERNS = [r.pattern for r in HIGH_STAKES_RULES if r.category == "payment"]
_PASSWORD_PATTERNS = [r.pattern for r in HIGH_STAKES_RULES if r.category == "password_entry"]
_DESTRUCTIVE_SHELL_PATTERNS = [r.pattern for r in HIGH_STAKES_RULES if r.category == "destructive_shell"]

# Single combined pre-compiled regex with named-group dispatch for sub-millisecond Tier-1 checks.
_HIGH_STAKES_BY_GROUP: dict[str, SafetyRule] = {
    f"r{idx}": rule for idx, rule in enumerate(HIGH_STAKES_RULES)
}
_COMBINED_HIGH_STAKES_RE: re.Pattern[str] = re.compile(
    "|".join(f"(?P<r{idx}>{rule.pattern.pattern})" for idx, rule in enumerate(HIGH_STAKES_RULES)),
    re.IGNORECASE,
)


def match_high_stakes_rule(text: str) -> SafetyRule | None:
    """Match canonical HIGH_STAKES_RULES in a single pre-compiled regex pass."""
    if not text:
        return None
    m = _COMBINED_HIGH_STAKES_RE.search(text)
    if m is None:
        return None
    group_name = m.lastgroup
    return _HIGH_STAKES_BY_GROUP.get(group_name) if group_name else None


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
    rule = match_high_stakes_rule(combined)
    if rule is not None:
        return SafetyDecision(True, rule.category, f"{rule.reason} ({rule.name})")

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
        self._drive_lock = threading.Lock()
        self._drive_active = False
        self._drive_session_active = False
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

    @property
    def drive_session_active(self) -> bool:
        with self._drive_lock:
            return self._drive_session_active

    @drive_session_active.setter
    def drive_session_active(self, active: bool) -> None:
        with self._drive_lock:
            self._drive_session_active = bool(active)
            if active:
                if self._move_start is None and self._last_pointer is not None:
                    self._move_start = self._last_pointer
            elif not self._drive_active:
                self._move_start = None

    def set_drive_session_active(self, active: bool) -> None:
        """Enable or disable takeover detection during typing/hotkeys/waits."""
        self.drive_session_active = active

    def reset(self) -> None:
        self._killed = False
        self._human_takeover = False

    def clear_human_takeover(self) -> None:
        self._human_takeover = False

    def record_pointer(self, x: int, y: int) -> None:
        with self._drive_lock:
            self._last_pointer = (int(x), int(y))

    def set_drive_cursor_expectation(
        self,
        active: bool,
        pos: tuple[int, int] | None = None,
        start_pos: tuple[int, int] | None = None,
        waypoints: list[tuple[int, int]] | None = None,
    ) -> None:
        with self._drive_lock:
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
                self._expected_waypoints = list(waypoints) if waypoints is not None else None
            else:
                self._drive_active = False
                self._expected_cursor = None
                self._move_start = self._last_pointer if self._drive_session_active else None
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

    def unregister_takeover_listener(self, cb: Callable[[str], Awaitable[None]]) -> None:
        if cb in self._takeover_listeners:
            self._takeover_listeners.remove(cb)

    async def trigger_kill_switch(self, reason: str = "Double-Esc / Kill switch triggered.") -> int:
        """Immediately halt all automation, deny pending confirmations, and abort active streams."""
        self._killed = True
        with self._drive_lock:
            self._drive_active = False
            self._drive_session_active = False
        try:
            from actuation.epoch import epoch_controller  # type: ignore[import-not-found]

            epoch_controller.on_double_esc(reason)
        except Exception:
            pass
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
        with self._drive_lock:
            if (not self._drive_active and not self._drive_session_active) or self._human_takeover:
                return
            self._human_takeover = True
            self._drive_active = False
            self._drive_session_active = False
        msg = f"Physical mouse movement detected at ({x}, {y}) — Yoo yielded control."
        try:
            from actuation.epoch import epoch_controller  # type: ignore[import-not-found]

            epoch_controller.on_manual_mouse_move(msg)
        except Exception:
            pass
        for cb in list(self._takeover_listeners):
            try:
                await cb(msg)
            except Exception:
                pass

    def check_mouse_movement(self, x: int, y: int, loop: asyncio.AbstractEventLoop) -> None:
        px, py = int(x), int(y)
        with self._drive_lock:
            self._last_pointer = (px, py)
            drive_active = self._drive_active
            session_active = self._drive_session_active
            expected_cursor = self._expected_cursor
            move_start = self._move_start
            waypoints = list(self._expected_waypoints) if self._expected_waypoints else None
            grace_until = self._expectation_grace_until
            if not drive_active and session_active and move_start is None:
                self._move_start = (px, py)
                return

        if not drive_active and not session_active:
            return
        if time.monotonic() < grace_until:
            return

        if drive_active and expected_cursor is not None:
            if waypoints and len(waypoints) >= 2:
                dists = [
                    _point_to_segment_distance(
                        float(px),
                        float(py),
                        float(waypoints[i][0]),
                        float(waypoints[i][1]),
                        float(waypoints[i + 1][0]),
                        float(waypoints[i + 1][1]),
                    )
                    for i in range(len(waypoints) - 1)
                ]
                min_dist = min(dists)
            else:
                ex, ey = expected_cursor
                sx, sy = move_start or (ex, ey)
                min_dist = _point_to_segment_distance(float(px), float(py), float(sx), float(sy), float(ex), float(ey))
        elif session_active and move_start is not None:
            min_dist = math.hypot(float(px) - float(move_start[0]), float(py) - float(move_start[1]))
        else:
            return

        if min_dist > 55.0:
            loop.call_soon_threadsafe(lambda: asyncio.create_task(self.trigger_human_takeover(px, py)))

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
        if self._pending:
            latest_id = list(self._pending.keys())[-1]
            if self.resolve_confirmation(latest_id, approved):
                return latest_id
        try:
            from safety.guard import safety_guard  # type: ignore[import-not-found]

            pending_t2 = list(safety_guard._pending.keys())
            if pending_t2:
                latest_t2 = pending_t2[-1]
                if safety_guard.resolve_confirmation(latest_t2, approved, source="voice"):
                    return latest_t2
        except Exception:
            pass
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
