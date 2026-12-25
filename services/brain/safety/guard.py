"""Two-tier local safety gate: <5ms synchronous Tier 1 probe + notch-based Tier 2 escalation."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

from yoo_brain.safety import (
    HIGH_STAKES_RULES,
    RiskLevel,
    SafetyClearance,
    match_high_stakes_rule,
    safety_controller,
)

logger = logging.getLogger("yoo.safety.guard")

_PASSWORD_ROLES = frozenset(
    {
        "ROLE_PASSWORD_TEXT",
        "ISPASSWORD",
        "PASSWORD_TEXT",
        "PASSWORD",
        "PASSCODE_TEXT",
    }
)


def _get_current_epoch_id() -> int:
    try:
        from actuation.epoch import epoch_controller  # type: ignore[import-not-found]

        return int(getattr(epoch_controller, "epoch", 0) or getattr(epoch_controller, "current_epoch", 0) or 0)
    except Exception:
        return 0


def _halted_reason() -> str | None:
    if safety_controller.is_killed:
        return "kill_switch"
    if safety_controller.human_takeover:
        return "human_takeover"
    return None


@dataclass(frozen=True)
class Tier1Verdict:
    """Synchronous Tier 1 local safety decision."""

    allowed: bool
    risk_level: RiskLevel
    reason: str
    matched_rule: str | None = None
    escalate_tier2: bool = False
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "risk_level": self.risk_level,
            "reason": self.reason,
            "matched_rule": self.matched_rule,
            "escalate_tier2": self.escalate_tier2,
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass
class _IndexedRule:
    entry_id: str
    kind: str
    pattern_lower: str
    app_lower: str
    target_lower: str
    op_lower: str
    reason: str
    confidence: float


@dataclass
class Tier2Confirmation:
    """In-flight Tier 2 confirmation awaiting user resolution via the Dynamic Island notch."""

    id: str
    op: str
    target: str
    reason: str
    risk_level: RiskLevel
    window_title: str
    timestamp_ms: int
    future: asyncio.Future[bool]
    epoch_id: int = 0
    resolved_source: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_event_payload(self) -> dict[str, Any]:
        return {
            "type": "tier2_safety_confirm",
            "event": "tier2_safety_confirm",
            "id": self.id,
            "op": self.op,
            "target": self.target,
            "reason": self.reason,
            "risk_level": self.risk_level,
            "window_title": self.window_title,
            "timestamp_ms": self.timestamp_ms,
            "epoch_id": self.epoch_id,
        }


def _record_tier1_latency(duration_ms: float, meta: dict[str, Any] | None = None) -> None:
    try:
        from yoo_brain import telemetry  # type: ignore[import-not-found]

        if hasattr(telemetry, "record_stage"):
            telemetry.record_stage("tier1_guard_ms", duration_ms, meta)
    except Exception:
        pass


def _parse_excluded_apps_env() -> list[str]:
    raw = os.environ.get("YOO_EXCLUDED_APPS", "")
    if not raw.strip():
        return []
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


def _get_configured_excluded_apps() -> tuple[str, ...]:
    env_list = _parse_excluded_apps_env()
    cfg_list: list[str] = []
    try:
        from yoo_brain.config import config_manager

        cfg_list = [a.strip().lower() for a in config_manager.settings.excluded_apps if a.strip()]
    except Exception:
        pass
    seen: list[str] = []
    for item in (*env_list, *cfg_list):
        if item and item not in seen:
            seen.append(item)
    return tuple(seen)


def _extract_element_attr(element: Any, name: str, default: Any = None) -> Any:
    if element is None:
        return default
    if isinstance(element, dict):
        return element.get(name, default)
    return getattr(element, name, default)


EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]
VerifierFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any] | bool | None] | dict[str, Any] | bool | None]


class TwoTierSafetyGuard:
    """Two-tier local safety gate combining microsecond Tier 1 checks with notch Tier 2 approval."""

    def __init__(
        self,
        *,
        memory_store: Any | None = None,
        event_callback: EventCallback | None = None,
        verifier_fn: VerifierFn | None = None,
        excluded_apps: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self._memory_store = memory_store
        self._event_callback = event_callback
        self._verifier_fn = verifier_fn
        self._explicit_excluded_apps = (
            tuple(a.strip().lower() for a in excluded_apps if a.strip()) if excluded_apps is not None else None
        )
        self._index_lock = threading.RLock()
        self._indexed_rules: list[_IndexedRule] = []
        self._indexed_version: int = -1
        self._listener_attached = False
        self._pending: dict[str, Tier2Confirmation] = {}
        self._attach_memory_store(memory_store)

    def _get_memory_store(self) -> Any | None:
        if self._memory_store is not None:
            return self._memory_store
        try:
            from yoo_brain.memory import memory_store as default_store

            self._memory_store = default_store
            self._attach_memory_store(default_store)
            return default_store
        except Exception:
            return None

    def _attach_memory_store(self, store: Any | None) -> None:
        if store is None or self._listener_attached:
            return
        if hasattr(store, "register_knowledge_listener"):
            try:
                store.register_knowledge_listener(self._on_knowledge_changed)
                self._listener_attached = True
            except Exception:
                pass
        self.refresh_knowledge_index(force=True)

    def _on_knowledge_changed(self, _version: int) -> None:
        self.refresh_knowledge_index(force=True)

    def set_event_callback(self, cb: EventCallback | None) -> None:
        self._event_callback = cb

    def set_verifier(self, verifier_fn: VerifierFn | None) -> None:
        self._verifier_fn = verifier_fn

    def refresh_index(self, *, force: bool = False) -> int:
        """Alias for refresh_knowledge_index() that also warms config & telemetry hooks."""
        count = self.refresh_knowledge_index(force=force)
        if force:
            _get_configured_excluded_apps()
            try:
                from yoo_brain import telemetry  # type: ignore[import-not-found]  # noqa: F401
            except Exception:
                pass
        return count

    def refresh_knowledge_index(self, *, force: bool = False) -> int:
        """Incrementally reload forbidden patterns & failure signatures into memory."""
        store = self._get_memory_store()
        if store is None or not hasattr(store, "list_forbidden_patterns"):
            return 0
        current_ver = int(getattr(store, "knowledge_version", 0) or 0)
        with self._index_lock:
            if not force and current_ver == self._indexed_version:
                return len(self._indexed_rules)
            try:
                rows = store.list_forbidden_patterns()
            except Exception:
                return len(self._indexed_rules)
            rules: list[_IndexedRule] = []
            for r in rows:
                pat = str(r.get("pattern") or "").strip().lower()
                if not pat:
                    continue
                rules.append(
                    _IndexedRule(
                        entry_id=str(r.get("id") or ""),
                        kind=str(r.get("kind") or "forbidden").lower(),
                        pattern_lower=pat,
                        app_lower=str(r.get("app_name") or "").strip().lower(),
                        target_lower=str(r.get("target_label") or "").strip().lower(),
                        op_lower=str(r.get("action_op") or "").strip().lower(),
                        reason=str(r.get("reason") or "Matched forbidden pattern in action_knowledge."),
                        confidence=float(r.get("confidence") or 0.8),
                    )
                )
            self._indexed_rules = rules
            self._indexed_version = current_ver
            return len(rules)

    def _ensure_index_fresh(self) -> None:
        store = self._get_memory_store()
        if store is None:
            return
        current_ver = int(getattr(store, "knowledge_version", 0) or 0)
        if current_ver != self._indexed_version:
            self.refresh_knowledge_index(force=False)

    def _excluded_apps(self) -> tuple[str, ...]:
        if self._explicit_excluded_apps is not None:
            return self._explicit_excluded_apps
        return _get_configured_excluded_apps()

    def _match_contrastive_index(
        self,
        op_l: str,
        target_l: str,
        text_l: str,
        app_l: str,
        window_l: str,
    ) -> _IndexedRule | None:
        self._ensure_index_fresh()
        with self._index_lock:
            rules = self._indexed_rules
        if not rules:
            return None
        combined = f"{op_l} {target_l} {text_l} {window_l}".strip()
        for rule in rules:
            if rule.app_lower and rule.app_lower not in app_l and rule.app_lower not in window_l:
                continue
            if rule.op_lower and rule.op_lower != op_l:
                continue
            if rule.target_lower and rule.target_lower not in target_l:
                continue
            if rule.pattern_lower in combined or (app_l and rule.pattern_lower in app_l):
                return rule
        return None

    def check_tier1(
        self,
        op: str = "",
        target: str = "",
        target_label: str = "",
        text: str = "",
        app_name: str = "",
        window_title: str = "",
        is_password: bool = False,
        role: str = "",
        element: Any | None = None,
    ) -> Tier1Verdict:
        """Synchronous Tier 1 local safety probe (target < 5 ms)."""
        t0 = time.perf_counter()

        eff_is_password = bool(is_password) or bool(_extract_element_attr(element, "is_password", False))
        eff_role = str(role or _extract_element_attr(element, "role", "") or "").strip()
        eff_target = str(target or target_label or _extract_element_attr(element, "label", "") or "").strip()
        eff_op = str(op or "").strip()
        eff_text = str(text or "").strip()
        eff_app = str(app_name or "").strip()
        eff_window = str(window_title or "").strip()

        def _finish(verdict: Tier1Verdict) -> Tier1Verdict:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out = Tier1Verdict(
                allowed=verdict.allowed,
                risk_level=verdict.risk_level,
                reason=verdict.reason,
                matched_rule=verdict.matched_rule,
                escalate_tier2=verdict.escalate_tier2,
                latency_ms=elapsed_ms,
            )
            _record_tier1_latency(
                elapsed_ms,
                {"allowed": out.allowed, "risk_level": out.risk_level, "rule": out.matched_rule},
            )
            return out

        # 1. OS security flags (password fields)
        if eff_is_password or eff_role.upper() in _PASSWORD_ROLES:
            return _finish(
                Tier1Verdict(
                    allowed=False,
                    risk_level="critical",
                    reason="Action blocked on password/credential input field.",
                    matched_rule="os_flag:is_password",
                    escalate_tier2=False,
                )
            )

        # 2. Excluded apps check (YOO_EXCLUDED_APPS / config)
        app_l = eff_app.lower()
        win_l = eff_window.lower()
        for excl in self._excluded_apps():
            if excl and (excl in app_l or excl in win_l):
                return _finish(
                    Tier1Verdict(
                        allowed=False,
                        risk_level="critical",
                        reason=f"Action blocked in excluded application ({excl}).",
                        matched_rule=f"excluded_app:{excl}",
                        escalate_tier2=False,
                    )
                )

        # 3. Contrastive memory index (action_knowledge forbidden & failure signatures)
        op_l = eff_op.lower()
        target_l = eff_target.lower()
        text_l = eff_text.lower()
        matched_mem = self._match_contrastive_index(op_l, target_l, text_l, app_l, win_l)
        if matched_mem is not None:
            return _finish(
                Tier1Verdict(
                    allowed=False,
                    risk_level="high",
                    reason=matched_mem.reason,
                    matched_rule=f"action_knowledge:{matched_mem.entry_id}",
                    escalate_tier2=True,
                )
            )

        # 4. Precompiled canonical target semantics (single combined regex pass)
        combined = f"{eff_op} {eff_target} {eff_text} {eff_window}".strip()
        if combined:
            rule = match_high_stakes_rule(combined)
            if rule is not None:
                return _finish(
                    Tier1Verdict(
                        allowed=False,
                        risk_level=rule.risk_level,
                        reason=rule.reason,
                        matched_rule=f"semantic:{rule.name}",
                        escalate_tier2=True,
                    )
                )

        return _finish(
            Tier1Verdict(
                allowed=True,
                risk_level="low",
                reason="Allowed by Tier 1 local safety probe.",
                matched_rule=None,
                escalate_tier2=False,
            )
        )

    async def _emit_event(self, payload: dict[str, Any]) -> None:
        if self._event_callback is None:
            return
        try:
            res = self._event_callback(payload)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning("Tier 2 event callback failed: %s", exc)

    async def _run_verifier(self, context: dict[str, Any]) -> dict[str, Any] | None:
        if self._verifier_fn is None:
            return None
        try:
            res = self._verifier_fn(context)
            if inspect.isawaitable(res):
                res = await res
            if isinstance(res, dict):
                return res
            if isinstance(res, bool):
                return {"approved": res}
        except Exception as exc:
            logger.warning("Tier 2 verifier hook failed: %s", exc)
        return None

    async def escalate_tier2(
        self,
        *,
        verdict: Tier1Verdict,
        op: str,
        target: str = "",
        window_title: str = "",
        timeout_seconds: float = 60.0,
        dry_run: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Pause actuation on an asyncio.Future and emit a Tier 2 confirmation event to the notch."""
        confirm_id = f"t2_{uuid.uuid4().hex[:10]}"
        ts_ms = int(time.time() * 1000)

        if dry_run:
            logger.info(
                "Tier 2 dry-run: would escalate op=%s target=%r risk=%s rule=%s",
                op,
                target,
                verdict.risk_level,
                verdict.matched_rule,
            )
            return {
                "approved": False,
                "dry_run": True,
                "id": confirm_id,
                "source": "dry_run",
                "verdict": verdict.to_dict(),
                "event": "tier2_safety_confirm",
            }

        start_epoch = _get_current_epoch_id()
        halted = _halted_reason()
        if halted:
            return {
                "approved": False,
                "dry_run": False,
                "id": confirm_id,
                "source": halted,
                "verdict": verdict.to_dict(),
                "verifier": None,
            }

        reason = verdict.reason
        verifier_result = await self._run_verifier(
            {
                "id": confirm_id,
                "op": op,
                "target": target,
                "window_title": window_title,
                "reason": reason,
                "risk_level": verdict.risk_level,
                "matched_rule": verdict.matched_rule,
            }
        )
        # Re-check kill switch / human takeover AFTER async verifier before registering pending
        halted_after = _halted_reason()
        if halted_after:
            return {
                "approved": False,
                "dry_run": False,
                "id": confirm_id,
                "source": halted_after,
                "verdict": verdict.to_dict(),
                "verifier": verifier_result,
            }
        if _get_current_epoch_id() != start_epoch:
            return {
                "approved": False,
                "dry_run": False,
                "id": confirm_id,
                "source": "stale_epoch",
                "verdict": verdict.to_dict(),
                "verifier": verifier_result,
            }

        if verifier_result and isinstance(verifier_result.get("reason"), str) and verifier_result["reason"].strip():
            reason = verifier_result["reason"].strip()

        loop = asyncio.get_running_loop()
        pending = Tier2Confirmation(
            id=confirm_id,
            op=op,
            target=target,
            reason=reason,
            risk_level=verdict.risk_level,
            window_title=window_title,
            timestamp_ms=ts_ms,
            future=loop.create_future(),
            epoch_id=start_epoch,
            extra=dict(extra or {}),
        )
        self._pending[confirm_id] = pending
        await self._emit_event(pending.to_event_payload())

        try:
            approved = await asyncio.wait_for(pending.future, timeout=timeout_seconds)
            source = pending.resolved_source or "unknown"
        except asyncio.TimeoutError:
            approved = False
            source = "timeout"
        finally:
            self._pending.pop(confirm_id, None)

        return {
            "approved": approved,
            "dry_run": False,
            "id": confirm_id,
            "source": source,
            "verdict": verdict.to_dict(),
            "verifier": verifier_result,
        }

    async def guard_action(
        self,
        *,
        op: str,
        target: str = "",
        text: str = "",
        app_name: str = "",
        window_title: str = "",
        is_password: bool = False,
        role: str = "",
        element: Any | None = None,
        dry_run: bool = False,
        timeout_seconds: float = 60.0,
    ) -> dict[str, Any]:
        """Run Tier 1 probe and, if flagged for escalation, pause for Tier 2 notch confirmation."""
        verdict = self.check_tier1(
            op=op,
            target=target,
            text=text,
            app_name=app_name,
            window_title=window_title,
            is_password=is_password,
            role=role,
            element=element,
        )
        if verdict.allowed:
            return {"allowed": True, "tier": 1, "dry_run": dry_run, "verdict": verdict.to_dict()}
        if not verdict.escalate_tier2:
            return {"allowed": False, "tier": 1, "dry_run": dry_run, "verdict": verdict.to_dict()}
        t2 = await self.escalate_tier2(
            verdict=verdict,
            op=op,
            target=target or text,
            window_title=window_title,
            timeout_seconds=timeout_seconds,
            dry_run=dry_run,
        )
        return {"allowed": bool(t2["approved"]), "tier": 2, **t2}

    def resolve_confirmation(self, confirm_id: str, approved: bool, source: str = "notch_ui") -> bool:
        pending = self._pending.get(confirm_id)
        if pending is None or pending.future.done():
            return False
        if bool(approved):
            current_epoch = _get_current_epoch_id()
            if pending.epoch_id != current_epoch:
                pending.resolved_source = "stale_epoch"
                pending.future.set_result(False)
                return False
        pending.resolved_source = source
        pending.future.set_result(bool(approved))
        return True

    def cancel_all(self, reason: str = "kill_switch") -> int:
        cancelled = 0
        for pending in list(self._pending.values()):
            if not pending.future.done():
                pending.resolved_source = reason
                pending.future.set_result(False)
                cancelled += 1
        self._pending.clear()
        return cancelled

    def list_pending(self) -> list[dict[str, Any]]:
        return [p.to_event_payload() for p in self._pending.values() if not p.future.done()]


safety_guard = TwoTierSafetyGuard()

__all__ = [
    "RiskLevel",
    "SafetyClearance",
    "Tier1Verdict",
    "Tier2Confirmation",
    "TwoTierSafetyGuard",
    "safety_guard",
]
