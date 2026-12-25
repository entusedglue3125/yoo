"""Pre-LLM deterministic reflex router (<20 ms) with safe {slot} templates and scope precedence."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, urlparse

# Known browser wm_class / window title indicators for web-scope routing
_BROWSER_HINTS = (
    "chrome",
    "chromium",
    "brave",
    "firefox",
    "edge",
    "msedge",
    "vivaldi",
    "opera",
    "safari",
    "arc",
    "librewolf",
    "zen-browser",
    "waterfox",
)

# Explicit web/URL intent markers allow web-scope reflexes even when a non-browser is focused
_EXPLICIT_WEB_INTENT_RE = re.compile(
    r"\b(?:https?://|www\.|github|gitlab|youtube|reddit|website|webpage|browser|repo|repository|portfolio|profile)\b",
    re.IGNORECASE,
)

# Bounded allowlists for safe {slot} templates (no arbitrary LLM regexes)
_SLOT_TOKEN_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_SLOT_PATTERNS: dict[str, str] = {
    "repo": r"[a-zA-Z0-9._-]{1,64}",
    "slug": r"[a-zA-Z0-9._-]{1,64}",
    "domain": r"[a-zA-Z0-9](?:[a-zA-Z0-9.-]{0,251}[a-zA-Z0-9])?",
    "site": r"[a-zA-Z0-9](?:[a-zA-Z0-9.-]{0,251}[a-zA-Z0-9])?",
    "alias": r"[a-zA-Z0-9_:-]{1,64}",
}
_DEFAULT_SLOT_PATTERN = r"[a-zA-Z0-9._-]{1,64}"

_DANGEROUS_SLOT_CHARS_RE = re.compile(r"[;&|`$<>\\'\"]|\r|\n|\.\.")
_URL_SCHEME_RE = re.compile(r"^(?:open\s+)?([a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"']+)", re.IGNORECASE)
_OPEN_OP_RE = re.compile(r"^open\s+(?:\")?([^\"]+)(?:\")?$", re.IGNORECASE)

_TRAILING_PUNCT_RE = re.compile(r"[.!?,;:]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")

_SCOPE_RANK = {"app": 3, "web": 2, "global": 1}


@dataclass(frozen=True)
class ReflexMatch:
    """Result returned when a command matches a deterministic reflex rule."""

    intent: str
    ops: list[str]
    confidence: float
    source: str  # "builtin_regex" | "action_knowledge"
    latency_ms: float
    rule_id: str | None = None
    scope_type: str = "global"
    slots: dict[str, str] = field(default_factory=dict)
    post_condition: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "ops": list(self.ops),
            "confidence": self.confidence,
            "source": self.source,
            "latency_ms": round(self.latency_ms, 4),
            "rule_id": self.rule_id,
            "scope_type": self.scope_type,
            "slots": dict(self.slots),
            "post_condition": dict(self.post_condition),
        }


@dataclass(frozen=True)
class _CompiledRule:
    intent: str
    regex: re.Pattern[str]
    ops_builder: Any  # Callable[[re.Match[str], dict[str, str]], list[str] | None]
    confidence: float
    source: str
    rule_id: str | None = None
    scope_type: str = "global"  # app | web | global
    app_name: str | None = None
    slot_names: tuple[str, ...] = ()
    post_condition: dict[str, Any] = field(default_factory=dict)


def _normalize_command(text: str) -> str:
    cleaned = _MULTI_SPACE_RE.sub(" ", (text or "").strip().lower())
    return _TRAILING_PUNCT_RE.sub("", cleaned).strip()


def _normalize_command_preserve_case(text: str) -> str:
    cleaned = _MULTI_SPACE_RE.sub(" ", (text or "").strip())
    return _TRAILING_PUNCT_RE.sub("", cleaned).strip()


def _parse_ops(raw_ops: Any) -> list[str]:
    if raw_ops is None:
        return []
    if isinstance(raw_ops, (list, tuple)):
        return [str(op).strip() for op in raw_ops if str(op).strip()]
    text = str(raw_ops).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            loaded = json.loads(text)
            if isinstance(loaded, list):
                return [str(op).strip() for op in loaded if str(op).strip()]
        except Exception:
            pass
    return [line.strip() for line in text.splitlines() if line.strip()]


def is_browser_context(app_name: str | None = None, window_title: str | None = None) -> bool:
    """Return True if the active window appears to be a web browser."""
    combined = f"{app_name or ''} {window_title or ''}".lower()
    if not combined.strip():
        return False
    return any(hint in combined for hint in _BROWSER_HINTS)


def is_safe_url(url: str) -> bool:
    """Strictly allow only http:// and https:// URLs (blocks javascript:, file://, etc.)."""
    candidate = (url or "").strip().strip('"').strip("'")
    if not candidate:
        return False
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if not parsed.netloc:
        return False
    return True


def _validate_slot_value(name: str, value: str, slot_schema: dict[str, Any] | None = None) -> bool:
    val = (value or "").strip()
    if not val:
        return False
    if _DANGEROUS_SLOT_CHARS_RE.search(val):
        return False
    low = val.lower()
    if low.startswith(("javascript:", "file:", "data:", "vbscript:")):
        return False
    # Check optional per-slot allowlist
    if isinstance(slot_schema, dict) and name in slot_schema:
        meta = slot_schema[name]
        if isinstance(meta, dict):
            allowlist = meta.get("allowlist")
            if isinstance(allowlist, (list, tuple)) and allowlist:
                if val.lower() not in {str(x).lower() for x in allowlist}:
                    return False
    if name in {"domain", "site"}:
        if "." not in val or " " in val:
            return False
    return True


def compile_trigger_template(
    template: str,
    slot_schema: dict[str, Any] | None = None,
) -> tuple[re.Pattern[str], tuple[str, ...]]:
    """Deterministically compile a safe `{slot}` template without raw LLM regexes.

    All literal text is `re.escape()`d; each typed `{slot}` maps to a bounded allowlist.
    """
    norm_template = _MULTI_SPACE_RE.sub(" ", (template or "").strip().lower()).strip()
    if not norm_template:
        raise ValueError("trigger_template cannot be empty.")
    parts: list[str] = ["^"]
    pos = 0
    seen_slots: list[str] = []
    for m in _SLOT_TOKEN_RE.finditer(norm_template):
        literal = norm_template[pos : m.start()]
        if literal:
            parts.append(re.escape(literal))
        raw_slot = m.group(1)
        slot_name = raw_slot.lower()
        if slot_name in seen_slots:
            # Backreference would complicate safety; disallow duplicate named groups
            parts.append(re.escape(m.group(0)))
        else:
            slot_type = slot_name
            if isinstance(slot_schema, dict) and isinstance(slot_schema.get(raw_slot), dict):
                slot_type = str(slot_schema[raw_slot].get("type") or slot_name).lower()
            pat = _SLOT_PATTERNS.get(slot_type, _DEFAULT_SLOT_PATTERN)
            parts.append(f"(?P<{slot_name}>{pat})")
            seen_slots.append(slot_name)
        pos = m.end()
    tail = norm_template[pos:]
    if tail:
        parts.append(re.escape(tail))
    parts.append("$")
    return re.compile("".join(parts), re.IGNORECASE), tuple(seen_slots)


def _interpolate_ops(
    raw_ops: list[str],
    slots: dict[str, str],
    slot_schema: dict[str, Any] | None,
    alias_resolver: Any | None,
) -> list[str] | None:
    """Safely interpolate `{slot}` and alias tokens into ops, enforcing URL/injection checks."""
    out: list[str] = []
    for k, v in slots.items():
        if not _validate_slot_value(k, v, slot_schema):
            return None

    for op_tmpl in raw_ops:
        is_open_op = bool(_OPEN_OP_RE.match(op_tmpl.strip()))

        def _replace(match: re.Match[str]) -> str:
            token = match.group(1).lower()
            if token == "alias" and token in slots:
                if callable(alias_resolver):
                    resolved = alias_resolver(slots[token])
                    if resolved:
                        return str(resolved)
                return ""
            if token in slots:
                val = slots[token]
                return quote(val, safe="._-") if is_open_op else val
            if callable(alias_resolver):
                resolved = alias_resolver(token)
                if resolved:
                    return str(resolved)
            return match.group(0)

        rendered = _SLOT_TOKEN_RE.sub(_replace, op_tmpl).strip()
        # Reject unresolved tokens
        if _SLOT_TOKEN_RE.search(rendered):
            return None
        # Validate any URL in open ops or URL-bearing ops
        m_url = _URL_SCHEME_RE.match(rendered)
        if m_url:
            if not is_safe_url(m_url.group(1)):
                return None
        elif is_open_op:
            m_open = _OPEN_OP_RE.match(rendered)
            if m_open:
                target = m_open.group(1).strip()
                if not is_safe_url(target):
                    return None
        out.append(rendered)
    return out


def _build_builtin_rules() -> list[_CompiledRule]:
    return [
        _CompiledRule(
            intent="scroll_down",
            regex=re.compile(r"^(?:please\s+)?scroll\s+down(?:\s+(\d+))?$"),
            ops_builder=lambda m, _s: [f"scroll down {m.group(1)}" if m.group(1) else "scroll down"],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
        _CompiledRule(
            intent="scroll_up",
            regex=re.compile(r"^(?:please\s+)?scroll\s+up(?:\s+(\d+))?$"),
            ops_builder=lambda m, _s: [f"scroll up {m.group(1)}" if m.group(1) else "scroll up"],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
        _CompiledRule(
            intent="switch_workspace",
            regex=re.compile(
                r"^(?:please\s+)?switch\s+workspace\s+(next|prev|previous|\d+)$"
            ),
            ops_builder=lambda m, _s: [
                f"switch workspace {'prev' if m.group(1) == 'previous' else m.group(1)}"
            ],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
        _CompiledRule(
            intent="toggle_mute",
            regex=re.compile(r"^(?:please\s+)?toggle\s+mute$"),
            ops_builder=lambda _m, _s: ["toggle mute"],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
        _CompiledRule(
            intent="unmute",
            regex=re.compile(r"^(?:please\s+)?unmute(?:\s+audio|\s+sound|\s+mic)?$"),
            ops_builder=lambda _m, _s: ["unmute"],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
        _CompiledRule(
            intent="mute",
            regex=re.compile(r"^(?:please\s+)?mute(?:\s+audio|\s+sound|\s+mic)?$"),
            ops_builder=lambda _m, _s: ["mute"],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
        _CompiledRule(
            intent="close_tab",
            regex=re.compile(r"^(?:please\s+)?close\s+tab$"),
            ops_builder=lambda _m, _s: ["hotkey ctrl+w"],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
        _CompiledRule(
            intent="volume_up",
            regex=re.compile(r"^(?:please\s+)?volume\s+up$"),
            ops_builder=lambda _m, _s: ["volume up"],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
        _CompiledRule(
            intent="volume_down",
            regex=re.compile(r"^(?:please\s+)?volume\s+down$"),
            ops_builder=lambda _m, _s: ["volume down"],
            confidence=1.0,
            source="builtin_regex",
            scope_type="global",
        ),
    ]


class ReflexRouter:
    """Fast pre-LLM command router using safe {slot} templates, scope precedence, and active playbooks."""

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

    def _resolve_alias(self, token: str) -> str | None:
        if self._memory_store is None:
            return None
        getter = getattr(self._memory_store, "get_user_alias", None)
        if not callable(getter):
            return None
        row = getter(token)
        if isinstance(row, dict) and row.get("value"):
            return str(row["value"]).strip()
        return None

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
        """Reload active, high-confidence reflex playbooks using full ops_json & safe templates."""
        compiled: list[_CompiledRule] = []
        for entry in self._fetch_playbooks():
            if isinstance(entry, dict):
                status = str(entry.get("status") or "active").strip().lower()
                if status != "active":
                    continue
                entry_id = entry.get("id")
                pattern = str(entry.get("pattern") or "").strip()
                trigger_template = str(entry.get("trigger_template") or "").strip()
                raw_ops = entry.get("ops") or entry.get("ops_json") or entry.get("action_op")
                confidence = float(entry.get("confidence", 0.0) or 0.0)
                app_name = entry.get("app_name") or None
                scope_type = str(entry.get("scope_type") or ("app" if app_name else "global")).strip().lower()
                slot_schema = entry.get("slot_schema") or {}
                if not isinstance(slot_schema, dict):
                    raw_ss = entry.get("slot_schema_json") or "{}"
                    try:
                        slot_schema = json.loads(raw_ss) if isinstance(raw_ss, str) else {}
                    except Exception:
                        slot_schema = {}
                post_cond = entry.get("post_condition") or {}
                if not isinstance(post_cond, dict):
                    post_cond = {}
                intent = str(
                    entry.get("intent")
                    or entry.get("target_label")
                    or trigger_template
                    or pattern
                ).strip()
            else:
                status = str(getattr(entry, "status", "active") or "active").strip().lower()
                if status != "active":
                    continue
                entry_id = getattr(entry, "id", None)
                pattern = str(getattr(entry, "pattern", "") or "").strip()
                trigger_template = str(getattr(entry, "trigger_template", "") or "").strip()
                raw_ops = getattr(entry, "ops", None) or getattr(entry, "ops_json", None) or getattr(entry, "action_op", None)
                confidence = float(getattr(entry, "confidence", 0.0) or 0.0)
                app_name = getattr(entry, "app_name", None) or None
                scope_type = str(getattr(entry, "scope_type", None) or ("app" if app_name else "global")).strip().lower()
                slot_schema = getattr(entry, "slot_schema", {}) or {}
                post_cond = getattr(entry, "post_condition", {}) or {}
                intent = str(
                    getattr(entry, "intent", "")
                    or getattr(entry, "target_label", "")
                    or trigger_template
                    or pattern
                ).strip()

            ops = _parse_ops(raw_ops)
            if not ops or confidence < self._min_confidence:
                continue
            if scope_type not in _SCOPE_RANK:
                scope_type = "global"

            slot_names: tuple[str, ...] = ()
            if trigger_template:
                try:
                    regex, slot_names = compile_trigger_template(trigger_template, slot_schema)
                except ValueError:
                    continue
            elif pattern:
                # Never trust arbitrary raw LLM regexes: treat literal patterns via re.escape()
                # unless it's a safe {slot} template.
                if _SLOT_TOKEN_RE.search(pattern):
                    try:
                        regex, slot_names = compile_trigger_template(pattern, slot_schema)
                    except ValueError:
                        continue
                else:
                    regex = re.compile(rf"^{re.escape(_normalize_command(pattern))}$", re.IGNORECASE)
            else:
                continue

            def _make_builder(
                fixed_ops: list[str],
                schema: dict[str, Any],
                resolver_fn: Any,
            ) -> Any:
                def _builder(_m: re.Match[str], slots: dict[str, str]) -> list[str] | None:
                    return _interpolate_ops(fixed_ops, slots, schema, resolver_fn)

                return _builder

            compiled.append(
                _CompiledRule(
                    intent=intent or "playbook_reflex",
                    regex=regex,
                    ops_builder=_make_builder(ops, slot_schema, self._resolve_alias),
                    confidence=confidence,
                    source="action_knowledge",
                    rule_id=str(entry_id) if entry_id else None,
                    scope_type=scope_type,
                    app_name=str(app_name).lower() if (scope_type == "app" and app_name) else None,
                    slot_names=slot_names,
                    post_condition=post_cond,
                )
            )

        # Sort by scope precedence (app > web > global) then confidence descending
        compiled.sort(key=lambda r: (-_SCOPE_RANK.get(r.scope_type, 1), -r.confidence))
        self._playbook_rules = compiled
        self._known_version = getattr(self._memory_store, "knowledge_version", None)
        return len(compiled)

    def _maybe_refresh(self) -> None:
        if self._memory_store is None:
            return
        version = getattr(self._memory_store, "knowledge_version", None)
        if version is not None and version != self._known_version:
            self.refresh_playbooks()

    def route(
        self,
        command: str,
        app_name: str | None = None,
        window_title: str | None = None,
    ) -> ReflexMatch | None:
        """Match a user command deterministically in <20 ms with app > web > global precedence."""
        start = time.perf_counter()
        raw_clean = _normalize_command_preserve_case(command)
        normalized = raw_clean.lower()
        if not normalized:
            return None

        for rule in self._builtin_rules:
            m = rule.regex.match(normalized)
            if m:
                ops = rule.ops_builder(m, {})
                if not ops:
                    continue
                latency_ms = (time.perf_counter() - start) * 1000.0
                return ReflexMatch(
                    intent=rule.intent,
                    ops=ops,
                    confidence=rule.confidence,
                    source=rule.source,
                    latency_ms=latency_ms,
                    scope_type="global",
                )

        self._maybe_refresh()
        app_lower = (app_name or "").strip().lower()
        in_browser = is_browser_context(app_name, window_title)
        explicit_web = bool(_EXPLICIT_WEB_INTENT_RE.search(normalized))

        for rule in self._playbook_rules:
            if rule.scope_type == "app":
                if not rule.app_name or rule.app_name != app_lower:
                    continue
            elif rule.scope_type == "web":
                if not in_browser and not explicit_web:
                    continue

            # Match against raw_clean (re.IGNORECASE) so slot values preserve case (e.g. AuraStage).
            m = rule.regex.match(raw_clean)
            if not m:
                continue
            slots = {k: (v or "").strip() for k, v in m.groupdict().items() if k in rule.slot_names}
            ops = rule.ops_builder(m, slots)
            if not ops:
                continue
            latency_ms = (time.perf_counter() - start) * 1000.0
            return ReflexMatch(
                intent=rule.intent,
                ops=ops,
                confidence=rule.confidence,
                source=rule.source,
                latency_ms=latency_ms,
                rule_id=rule.rule_id,
                scope_type=rule.scope_type,
                slots=slots,
                post_condition=dict(rule.post_condition),
            )

        return None

    def retrieve_miss_context(
        self,
        command: str,
        *,
        app_name: str = "",
        window_title: str = "",
        os_key: str = "",
        limit: int = 6,
    ) -> dict[str, list[dict[str, Any]]]:
        """Hybrid miss-path retrieval returning top-K aliases, action_knowledge, and lessons."""
        if self._memory_store is None:
            return {"aliases": [], "knowledge": [], "lessons": []}
        fn = getattr(self._memory_store, "hybrid_retrieve_context", None)
        if callable(fn):
            return fn(
                command,
                wm_class=app_name,
                window_title=window_title,
                os_key=os_key,
                limit=limit,
            )
        return {"aliases": [], "knowledge": [], "lessons": []}


__all__ = [
    "ReflexMatch",
    "ReflexRouter",
    "compile_trigger_template",
    "is_browser_context",
    "is_safe_url",
]
