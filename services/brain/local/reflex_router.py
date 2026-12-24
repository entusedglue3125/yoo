"""Pre-LLM deterministic reflex router (<20 ms) with optional SQLite playbook loading."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ReflexMatch:
    """Result returned when a command matches a deterministic reflex rule."""

    intent: str
    ops: list[str]
    confidence: float
    source: str  # "builtin_regex" | "action_knowledge"
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "ops": list(self.ops),
            "confidence": self.confidence,
            "source": self.source,
            "latency_ms": round(self.latency_ms, 4),
        }


@dataclass(frozen=True)
class _CompiledRule:
    intent: str
    regex: re.Pattern[str]
    ops_builder: Any  # Callable[[re.Match[str]], list[str]]
    confidence: float
    source: str
    app_name: str | None = None


_TRAILING_PUNCT_RE = re.compile(r"[.!?,;:]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _normalize_command(text: str) -> str:
    cleaned = _MULTI_SPACE_RE.sub(" ", text.strip().lower())
    return _TRAILING_PUNCT_RE.sub("", cleaned).strip()


def _parse_ops(raw_ops: Any) -> list[str]:
    if raw_ops is None:
        return []
    if isinstance(raw_ops, (list, tuple)):
        return [str(op).strip() for op in raw_ops if str(op).strip()]
    text = str(raw_ops).strip()
    if not text:
        return []
    return [line.strip() for line in text.splitlines() if line.strip()]


def _build_builtin_rules() -> list[_CompiledRule]:
    return [
        _CompiledRule(
            intent="scroll_down",
            regex=re.compile(r"^(?:please\s+)?scroll\s+down(?:\s+(\d+))?$"),
            ops_builder=lambda m: [f"scroll down {m.group(1)}" if m.group(1) else "scroll down"],
            confidence=1.0,
            source="builtin_regex",
        ),
        _CompiledRule(
            intent="scroll_up",
            regex=re.compile(r"^(?:please\s+)?scroll\s+up(?:\s+(\d+))?$"),
            ops_builder=lambda m: [f"scroll up {m.group(1)}" if m.group(1) else "scroll up"],
            confidence=1.0,
            source="builtin_regex",
        ),
        _CompiledRule(
            intent="switch_workspace",
            regex=re.compile(
                r"^(?:please\s+)?switch\s+workspace\s+(next|prev|previous|\d+)$"
            ),
            ops_builder=lambda m: [
                f"switch workspace {'prev' if m.group(1) == 'previous' else m.group(1)}"
            ],
            confidence=1.0,
            source="builtin_regex",
        ),
        _CompiledRule(
            intent="toggle_mute",
            regex=re.compile(r"^(?:please\s+)?toggle\s+mute$"),
            ops_builder=lambda _m: ["toggle mute"],
            confidence=1.0,
            source="builtin_regex",
        ),
        _CompiledRule(
            intent="unmute",
            regex=re.compile(r"^(?:please\s+)?unmute(?:\s+audio|\s+sound|\s+mic)?$"),
            ops_builder=lambda _m: ["unmute"],
            confidence=1.0,
            source="builtin_regex",
        ),
        _CompiledRule(
            intent="mute",
            regex=re.compile(r"^(?:please\s+)?mute(?:\s+audio|\s+sound|\s+mic)?$"),
            ops_builder=lambda _m: ["mute"],
            confidence=1.0,
            source="builtin_regex",
        ),
        _CompiledRule(
            intent="close_tab",
            regex=re.compile(r"^(?:please\s+)?close\s+tab$"),
            ops_builder=lambda _m: ["hotkey ctrl+w"],
            confidence=1.0,
            source="builtin_regex",
        ),
        _CompiledRule(
            intent="volume_up",
            regex=re.compile(r"^(?:please\s+)?volume\s+up$"),
            ops_builder=lambda _m: ["volume up"],
            confidence=1.0,
            source="builtin_regex",
        ),
        _CompiledRule(
            intent="volume_down",
            regex=re.compile(r"^(?:please\s+)?volume\s+down$"),
            ops_builder=lambda _m: ["volume down"],
            confidence=1.0,
            source="builtin_regex",
        ),
    ]


class ReflexRouter:
    """Fast pre-LLM command router using compiled regexes and learned playbooks."""

    def __init__(
        self,
        memory_store: Any | None = None,
        min_confidence: float = 0.8,
    ) -> None:
        self._memory_store = memory_store
        self._min_confidence = float(min_confidence)
        self._builtin_rules: list[_CompiledRule] = _build_builtin_rules()
        self._playbook_rules: list[_CompiledRule] = []
        self._known_version: Any = None
        if memory_store is not None:
            self.refresh_playbooks()

    def _fetch_playbooks(self) -> list[Any]:
        if self._memory_store is None:
            return []
        fn = getattr(self._memory_store, "list_reflex_playbooks", None)
        if not callable(fn):
            return []
        try:
            return list(fn(min_confidence=self._min_confidence) or [])
        except TypeError:
            return list(fn() or [])

    def refresh_playbooks(self) -> int:
        """Reload high-confidence reflex playbooks from the duck-typed memory store."""
        compiled: list[_CompiledRule] = []
        for entry in self._fetch_playbooks():
            if isinstance(entry, dict):
                pattern = str(entry.get("pattern") or "").strip()
                action_op = entry.get("action_op")
                confidence = float(entry.get("confidence", 0.0) or 0.0)
                app_name = entry.get("app_name") or None
                intent = str(entry.get("intent") or entry.get("target_label") or pattern).strip()
            else:
                pattern = str(getattr(entry, "pattern", "") or "").strip()
                action_op = getattr(entry, "action_op", None)
                confidence = float(getattr(entry, "confidence", 0.0) or 0.0)
                app_name = getattr(entry, "app_name", None) or None
                intent = str(
                    getattr(entry, "intent", "")
                    or getattr(entry, "target_label", "")
                    or pattern
                ).strip()

            ops = _parse_ops(action_op)
            if not pattern or not ops or confidence < self._min_confidence:
                continue

            try:
                regex = re.compile(pattern, re.IGNORECASE)
            except re.error:
                regex = re.compile(rf"^{re.escape(_normalize_command(pattern))}$", re.IGNORECASE)

            compiled.append(
                _CompiledRule(
                    intent=intent or "playbook_reflex",
                    regex=regex,
                    ops_builder=lambda _m, fixed_ops=ops: list(fixed_ops),
                    confidence=confidence,
                    source="action_knowledge",
                    app_name=str(app_name).lower() if app_name else None,
                )
            )

        self._playbook_rules = compiled
        self._known_version = getattr(self._memory_store, "knowledge_version", None)
        return len(compiled)

    def _maybe_refresh(self) -> None:
        if self._memory_store is None:
            return
        version = getattr(self._memory_store, "knowledge_version", None)
        if version is not None and version != self._known_version:
            self.refresh_playbooks()

    def route(self, command: str, app_name: str | None = None) -> ReflexMatch | None:
        """Match a user command deterministically in <20 ms, or return None."""
        start = time.perf_counter()
        normalized = _normalize_command(command)
        if not normalized:
            return None

        for rule in self._builtin_rules:
            m = rule.regex.match(normalized)
            if m:
                latency_ms = (time.perf_counter() - start) * 1000.0
                return ReflexMatch(
                    intent=rule.intent,
                    ops=rule.ops_builder(m),
                    confidence=rule.confidence,
                    source=rule.source,
                    latency_ms=latency_ms,
                )

        self._maybe_refresh()
        app_lower = app_name.lower() if app_name else None
        for rule in self._playbook_rules:
            if rule.app_name and rule.app_name != app_lower:
                continue
            m = rule.regex.match(normalized)
            if m:
                latency_ms = (time.perf_counter() - start) * 1000.0
                return ReflexMatch(
                    intent=rule.intent,
                    ops=rule.ops_builder(m),
                    confidence=rule.confidence,
                    source=rule.source,
                    latency_ms=latency_ms,
                )

        return None


__all__ = ["ReflexMatch", "ReflexRouter"]
