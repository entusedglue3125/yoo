"""Thread/async-safe monotonic epoch controller for instant actuation barge-in."""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)

CancelCallback = Callable[..., Any]


class EpochController:
    """Tracks a monotonic task epoch ID to abort stale batched actuations instantly."""

    def __init__(self, initial_epoch: int = 0) -> None:
        self._lock = threading.RLock()
        self._epoch_id: int = int(initial_epoch)
        self._last_reason: str | None = None
        self._callbacks: list[CancelCallback] = []

    def current(self) -> int:
        with self._lock:
            return self._epoch_id

    def last_reason(self) -> str | None:
        with self._lock:
            return self._last_reason

    def is_valid(self, call_epoch: int) -> bool:
        with self._lock:
            return call_epoch == self._epoch_id

    def register_cancel_callback(self, cb: CancelCallback) -> None:
        with self._lock:
            if cb not in self._callbacks:
                self._callbacks.append(cb)

    def unregister_cancel_callback(self, cb: CancelCallback) -> None:
        with self._lock:
            if cb in self._callbacks:
                self._callbacks.remove(cb)

    def _invoke_callback(self, cb: CancelCallback, new_epoch: int, reason: str) -> None:
        try:
            sig = inspect.signature(cb)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if has_varargs or len(positional) >= 2:
                result = cb(new_epoch, reason)
            elif len(positional) == 1:
                result = cb(reason)
            else:
                result = cb()
        except Exception:
            logger.exception("Epoch cancel callback failed (epoch=%s, reason=%s): %r", new_epoch, reason, cb)
            return

        if inspect.isawaitable(result):
            try:
                loop = asyncio.get_running_loop()
                if inspect.iscoroutine(result):
                    loop.create_task(result)
                else:
                    asyncio.ensure_future(result, loop=loop)
            except RuntimeError:
                logger.warning(
                    "Epoch cancel callback returned awaitable with no running event loop (epoch=%s, reason=%s): %r",
                    new_epoch,
                    reason,
                    cb,
                )
                if inspect.iscoroutine(result):
                    result.close()

    def bump(self, reason: str) -> int:
        """Advance the epoch counter and notify all registered cancel callbacks."""
        with self._lock:
            self._epoch_id += 1
            self._last_reason = reason
            new_epoch = self._epoch_id
            callbacks = list(self._callbacks)

        for cb in callbacks:
            self._invoke_callback(cb, new_epoch, reason)

        return new_epoch

    def on_voice_barge_in(self, reason: str = "voice_barge_in") -> int:
        return self.bump(reason)

    def on_manual_mouse_move(self, reason: str = "manual_mouse_move") -> int:
        return self.bump(reason)

    def on_double_esc(self, reason: str = "double_esc") -> int:
        return self.bump(reason)

    def on_task_complete(self, reason: str = "task_complete") -> int:
        return self.bump(reason)


epoch_controller = EpochController()
