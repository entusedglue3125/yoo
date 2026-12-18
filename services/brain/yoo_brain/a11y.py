"""Cross-platform OS Accessibility tree adapter for Background Mode and hybrid find."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Any


@dataclass
class A11yMatch:
    name: str
    role: str
    x: int
    y: int
    bbox: dict[str, int]
    app_name: str
    backend: str
    node: Any = None


class AccessibilityEngine:
    """Queries native OS Accessibility APIs (AT-SPI on Linux, UIA on Windows, AX on macOS)."""

    def __init__(self) -> None:
        self._system = platform.system().lower()
        self._atspi = self._load_atspi() if self._system == "linux" else None

    @staticmethod
    def _load_atspi() -> Any | None:
        try:
            import gi  # type: ignore[import-untyped]

            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi  # type: ignore[import-untyped]

            return Atspi
        except Exception:
            return None

    def is_available(self) -> bool:
        return self._atspi is not None

    def backend_name(self) -> str:
        if self._atspi is not None:
            return "at-spi2"
        return f"unavailable ({self._system})"

    def find_element(self, target: str, max_nodes: int = 350) -> A11yMatch | None:
        """Search accessible tree for a control matching target text and return its bounds."""
        query = target.strip().lower()
        if not query or self._atspi is None:
            return None

        Atspi = self._atspi
        try:
            desktop = Atspi.get_desktop(0)
            app_count = desktop.get_child_count()
            visited = 0

            for idx in range(app_count):
                app = desktop.get_child_at_index(idx)
                if app is None:
                    continue
                app_name = app.get_name() or ""
                if "yoo" in app_name.lower():
                    continue
                stack = [app]
                while stack and visited < max_nodes:
                    node = stack.pop()
                    visited += 1
                    try:
                        name = (node.get_name() or "").strip()
                        desc = (node.get_description() or "").strip()
                        if query in name.lower() or (desc and query in desc.lower()):
                            comp = node.get_component_iface()
                            if comp is not None:
                                rect = comp.get_extents(Atspi.CoordType.SCREEN)
                                if rect.width > 0 and rect.height > 0:
                                    return A11yMatch(
                                        name=name or desc,
                                        role=node.get_role_name() or "control",
                                        x=int(rect.x + rect.width // 2),
                                        y=int(rect.y + rect.height // 2),
                                        bbox={
                                            "left": int(rect.x),
                                            "top": int(rect.y),
                                            "width": int(rect.width),
                                            "height": int(rect.height),
                                        },
                                        app_name=app_name,
                                        backend="at-spi2",
                                        node=node,
                                    )
                        child_count = node.get_child_count()
                        for c_idx in range(min(child_count, 40) - 1, -1, -1):
                            child = node.get_child_at_index(c_idx)
                            if child is not None:
                                stack.append(child)
                    except Exception:
                        continue
        except Exception:
            return None
        return None

    def activate_element(self, match: A11yMatch) -> bool:
        """Trigger the default accessibility action (click/press) without moving the cursor."""
        if match.node is None or self._atspi is None:
            return False
        try:
            action_iface = match.node.get_action_iface()
            if action_iface is None or action_iface.get_n_actions() <= 0:
                return False
            return bool(action_iface.do_action(0))
        except Exception:
            return False

    def insert_text(self, match: A11yMatch, text: str) -> bool:
        """Insert text into an accessible editable text node without moving the cursor."""
        if match.node is None or self._atspi is None:
            return False
        try:
            editable = match.node.get_editable_text_iface()
            if editable is None:
                return False
            comp = match.node.get_component_iface()
            if comp is not None:
                comp.grab_focus()
            return bool(editable.insert_text(0, text, len(text)))
        except Exception:
            return False


a11y_engine = AccessibilityEngine()
