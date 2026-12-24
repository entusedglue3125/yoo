"""Compact Shadow Grounder UI snapshot delta-diffing and event-driven keyframe scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_KEYFRAME_DELAY_MS = 150.0
_MAX_LABEL_LEN = 80


@dataclass(frozen=True)
class _NormalizedElement:
    elem_id: int
    elem_type: str
    label: str

    def format_short(self) -> str:
        if self.label:
            return f'[{self.elem_id}] {self.elem_type} "{self.label}"'
        return f"[{self.elem_id}] {self.elem_type}"


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split()).strip()
    if len(text) > _MAX_LABEL_LEN:
        return text[: _MAX_LABEL_LEN - 3] + "..."
    return text


def _normalize_type(raw: Any) -> str:
    cleaned = _clean_text(raw)
    if not cleaned:
        return "Element"
    if cleaned.islower() or cleaned.isupper():
        return cleaned.replace("_", " ").title()
    return cleaned


def _get_field(item: Any, *names: str) -> Any:
    if isinstance(item, dict):
        for name in names:
            if name in item and item[name] is not None:
                return item[name]
        return None
    for name in names:
        if hasattr(item, name):
            val = getattr(item, name)
            if val is not None:
                return val
    return None


def _extract_elements(snapshot: Any) -> dict[int, _NormalizedElement]:
    if snapshot is None:
        return {}
    if isinstance(snapshot, dict):
        raw_elements = snapshot.get("elements") or []
    elif hasattr(snapshot, "elements"):
        raw_elements = getattr(snapshot, "elements") or []
    else:
        raw_elements = snapshot

    result: dict[int, _NormalizedElement] = {}
    for fallback_idx, item in enumerate(raw_elements):
        raw_id = _get_field(item, "som_id", "id", "element_id")
        try:
            elem_id = int(raw_id) if raw_id is not None else fallback_idx
        except (TypeError, ValueError):
            elem_id = fallback_idx

        elem_type = _normalize_type(_get_field(item, "role", "type", "kind", "element_type"))
        label = _clean_text(
            _get_field(item, "label", "ocr_text", "text", "name", "icon_description", "title")
        )
        result[elem_id] = _NormalizedElement(elem_id=elem_id, elem_type=elem_type, label=label)
    return result


def diff_ui_snapshots(prev: Any, curr: Any) -> str:
    """Diff consecutive Shadow Grounder snapshots into compact text-only lines.

    Accepts `SoMSnapshot`-like objects (with `.elements`) or dicts with `"elements"`.
    Returns `""` when nothing changed so callers spend zero tokens on unchanged frames.
    """
    prev_map = _extract_elements(prev)
    curr_map = _extract_elements(curr)

    lines: list[str] = []
    all_ids = sorted(set(prev_map) | set(curr_map))
    for elem_id in all_ids:
        old = prev_map.get(elem_id)
        new = curr_map.get(elem_id)
        if old is None and new is not None:
            lines.append(f"+ {new.format_short()}")
        elif new is None and old is not None:
            lines.append(f"- {old.format_short()}")
        elif old is not None and new is not None:
            if old.elem_type == new.elem_type and old.label == new.label:
                continue
            if old.elem_type == new.elem_type:
                lines.append(
                    f'~ [{elem_id}] {new.elem_type} "{old.label}" -> "{new.label}"'
                )
            elif old.label == new.label:
                suffix = f' "{new.label}"' if new.label else ""
                lines.append(f"~ [{elem_id}] {old.elem_type} -> {new.elem_type}{suffix}")
            else:
                old_part = f'{old.elem_type} "{old.label}"' if old.label else old.elem_type
                new_part = f'{new.elem_type} "{new.label}"' if new.label else new.elem_type
                lines.append(f"~ [{elem_id}] {old_part} -> {new_part}")

    return "\n".join(lines)


def should_send_keyframe(
    last_actuation_settle_ts: float | None,
    now_ts: float,
    delay_ms: float = DEFAULT_KEYFRAME_DELAY_MS,
) -> bool:
    """Return True strictly once `delay_ms` has elapsed after actuation settles."""
    if last_actuation_settle_ts is None:
        return False
    elapsed_ms = (now_ts - last_actuation_settle_ts) * 1000.0
    return elapsed_ms + 1e-6 >= delay_ms


class KeyframeScheduler:
    """Tracks single-shot event-driven post-actuation keyframes (never fixed-FPS)."""

    def __init__(self, delay_ms: float = DEFAULT_KEYFRAME_DELAY_MS) -> None:
        self.delay_ms = float(delay_ms)
        self._last_settle_ts: float | None = None
        self._sent_for_settle: bool = True

    def mark_settled(self, settle_ts: float) -> None:
        """Record when the latest actuation settled, arming one delayed keyframe."""
        self._last_settle_ts = float(settle_ts)
        self._sent_for_settle = False

    def is_due(self, now_ts: float) -> bool:
        """Check whether the armed post-actuation keyframe is due at `now_ts`."""
        if self._sent_for_settle:
            return False
        return should_send_keyframe(self._last_settle_ts, now_ts, delay_ms=self.delay_ms)

    def consume_if_due(self, now_ts: float) -> bool:
        """Return True once when the post-actuation keyframe fires, then disarm."""
        if not self.is_due(now_ts):
            return False
        self._sent_for_settle = True
        return True

    def reset(self) -> None:
        """Disarm any pending keyframe."""
        self._last_settle_ts = None
        self._sent_for_settle = True


__all__ = [
    "DEFAULT_KEYFRAME_DELAY_MS",
    "KeyframeScheduler",
    "diff_ui_snapshots",
    "should_send_keyframe",
]
