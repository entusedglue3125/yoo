"""Safety guardrails, destructive-action confirmation gate, and global kill switch."""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

DESTRUCTIVE_SHELL_PATTERNS = [
    re.compile(r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+|/)", re.IGNORECASE),
    re.compile(r"\b(mkfs|dd|fdisk|parted|wipefs)\b", re.IGNORECASE),
    re.compile(r"\b(shutdown|reboot|poweroff|halt|init\s+0)\b", re.IGNORECASE),
    re.compile(r"\bkill\s+-9\b|\bkillall\b|\bpkill\b", re.IGNORECASE),
    re.compile(r"\bchmod\s+(-R\s+)?777\b", re.IGNORECASE),
    re.compile(r"(curl|wget)[^|]*\|\s*(sh|bash|zsh)", re.IGNORECASE),
    re.compile(r"\b(DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE\s+TABLE)\b", re.IGNORECASE),
    re.compile(r"\bsudo\b", re.IGNORECASE),
    re.compile(r"\bmv\s+.*\s+/dev/null\b", re.IGNORECASE),
]


def is_destructive_command(command: str) -> tuple[bool, str | None]:
    """Return (True, reason) if a shell command matches a potentially destructive pattern."""
    for pattern in DESTRUCTIVE_SHELL_PATTERNS:
        if pattern.search(command):
            return True, f"Command matches restricted pattern: {pattern.pattern}"
    return False, None


@dataclass
class PendingConfirmation:
    action_id: str
    tool_name: str
    summary: str
    details: dict[str, Any]
    future: asyncio.Future[bool] = field(default_factory=lambda: asyncio.get_running_loop().create_future())


class SafetyController:
    """Coordinates the global kill switch and pending user confirmations."""

    def __init__(self) -> None:
        self._killed = False
        self._pending: dict[str, PendingConfirmation] = {}
        self._kill_listeners: list[Callable[[], Awaitable[None]]] = []

    @property
    def is_killed(self) -> bool:
        return self._killed

    def reset_kill_switch(self) -> None:
        self._killed = False

    def register_kill_listener(self, cb: Callable[[], Awaitable[None]]) -> None:
        self._kill_listeners.append(cb)

    def unregister_kill_listener(self, cb: Callable[[], Awaitable[None]]) -> None:
        if cb in self._kill_listeners:
            self._kill_listeners.remove(cb)

    async def trigger_kill_switch(self) -> int:
        """Immediately halt all automation, deny pending confirmations, and close active sessions."""
        self._killed = True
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

    async def request_confirmation(
        self,
        tool_name: str,
        summary: str,
        details: dict[str, Any],
        notify_ui: Callable[[dict[str, Any]], Awaitable[None]],
        timeout_seconds: float = 60.0,
    ) -> bool:
        """Pause tool execution until the user approves via UI click or voice, or timeout/kill."""
        if self._killed:
            return False

        action_id = uuid.uuid4().hex[:10]
        pending = PendingConfirmation(
            action_id=action_id,
            tool_name=tool_name,
            summary=summary,
            details=details,
        )
        self._pending[action_id] = pending

        await notify_ui(
            {
                "type": "confirmation_required",
                "action_id": action_id,
                "tool_name": tool_name,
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
        """Resolve a pending confirmation by action_id."""
        pending = self._pending.get(action_id)
        if not pending or pending.future.done():
            return False
        pending.future.set_result(approved)
        return True

    def resolve_latest_by_voice(self, approved: bool) -> str | None:
        """Resolve the most recent pending confirmation (e.g., from verbal 'Yes, go ahead')."""
        if not self._pending:
            return None
        latest_id = list(self._pending.keys())[-1]
        if self.resolve_confirmation(latest_id, approved):
            return latest_id
        return None


safety_controller = SafetyController()
