"""Cross-platform OS Accessibility tree adapter for Background Mode and hybrid find."""

from __future__ import annotations

import atexit
import json
import os
import platform
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any

# Persistent helper script executed under system /usr/bin/python3 when the venv
# Python version (e.g. 3.14) lacks compiled PyGObject/gi C-extension wheels.
_ATSPI_BRIDGE_SCRIPT = r"""
import json, sys
import gi
gi.require_version("Atspi", "2.0")
from gi.repository import Atspi

desktop = Atspi.get_desktop(0)

def _is_excluded(app_name, excluded_apps):
    low = (app_name or "").strip().lower()
    if "yoo" in low:
        return True
    for pat in (excluded_apps or []):
        p = (pat or "").strip().lower()
        if p and p in low:
            return True
    return False

def _walk(app_filter="", max_nodes=250, excluded_apps=None):
    out = []
    visited = 0
    som_id = 1
    try:
        app_count = desktop.get_child_count()
        for idx in range(app_count):
            app = desktop.get_child_at_index(idx)
            if app is None:
                continue
            cur_app = (app.get_name() or "").strip()
            if _is_excluded(cur_app, excluded_apps):
                continue
            if app_filter and app_filter not in cur_app.lower():
                continue
            stack = [app]
            while stack and visited < max_nodes:
                node = stack.pop()
                visited += 1
                try:
                    role = (node.get_role_name() or "control").strip()
                    name = (node.get_name() or node.get_description() or "").strip()
                    if name or "password" in role.lower():
                        comp = node.get_component_iface()
                        if comp is not None:
                            rect = comp.get_extents(Atspi.CoordType.SCREEN)
                            if rect.width > 0 and rect.height > 0:
                                out.append({
                                    "som_id": som_id,
                                    "name": name,
                                    "role": role,
                                    "x": int(rect.x + rect.width // 2),
                                    "y": int(rect.y + rect.height // 2),
                                    "bbox": {
                                        "left": int(rect.x),
                                        "top": int(rect.y),
                                        "width": int(rect.width),
                                        "height": int(rect.height),
                                    },
                                    "is_password": "password" in role.lower(),
                                    "app_name": cur_app,
                                    "backend": "at-spi2-bridge",
                                })
                                som_id += 1
                    child_count = node.get_child_count()
                    for c_idx in range(min(child_count, 32) - 1, -1, -1):
                        child = node.get_child_at_index(c_idx)
                        if child is not None:
                            stack.append(child)
                except Exception:
                    continue
    except Exception:
        pass
    return out

def _find_node(query, max_nodes=350, excluded_apps=None, app_filter=""):
    q = (query or "").strip().lower()
    if not q:
        return None
    visited = 0
    try:
        app_count = desktop.get_child_count()
        for idx in range(app_count):
            app = desktop.get_child_at_index(idx)
            if app is None:
                continue
            cur_app = (app.get_name() or "").strip()
            if _is_excluded(cur_app, excluded_apps):
                continue
            if app_filter and app_filter not in cur_app.lower():
                continue
            stack = [app]
            while stack and visited < max_nodes:
                node = stack.pop()
                visited += 1
                try:
                    name = (node.get_name() or "").strip()
                    desc = (node.get_description() or "").strip()
                    if q in name.lower() or (desc and q in desc.lower()):
                        comp = node.get_component_iface()
                        if comp is not None:
                            rect = comp.get_extents(Atspi.CoordType.SCREEN)
                            if rect.width > 0 and rect.height > 0:
                                return (node, cur_app, name or desc, rect)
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

def _find(query, max_nodes=350, excluded_apps=None, app_filter=""):
    found = _find_node(query, max_nodes=max_nodes, excluded_apps=excluded_apps, app_filter=app_filter)
    if found is None:
        return None
    node, cur_app, label, rect = found
    return {
        "name": label,
        "role": node.get_role_name() or "control",
        "x": int(rect.x + rect.width // 2),
        "y": int(rect.y + rect.height // 2),
        "bbox": {
            "left": int(rect.x),
            "top": int(rect.y),
            "width": int(rect.width),
            "height": int(rect.height),
        },
        "app_name": cur_app,
        "backend": "at-spi2-bridge",
    }

def _activate(target, app_name="", excluded_apps=None, max_nodes=350):
    found = _find_node(target, max_nodes=max_nodes, excluded_apps=excluded_apps, app_filter=(app_name or "").strip().lower())
    if found is None:
        return False
    node, _cur_app, _label, _rect = found
    action_iface = node.get_action_iface()
    if action_iface is None or action_iface.get_n_actions() <= 0:
        return False
    return bool(action_iface.do_action(0))

def _insert_text(target, text, app_name="", excluded_apps=None, max_nodes=350):
    found = _find_node(target, max_nodes=max_nodes, excluded_apps=excluded_apps, app_filter=(app_name or "").strip().lower())
    if found is None:
        return False
    node, _cur_app, _label, _rect = found
    editable = node.get_editable_text_iface()
    if editable is None:
        return False
    comp = node.get_component_iface()
    if comp is not None:
        comp.grab_focus()
    return bool(editable.insert_text(0, text, len(text)))

sys.stdout.write(json.dumps({"ready": True, "desktops": int(Atspi.get_desktop_count())}) + "\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        cmd = req.get("cmd")
        excl = req.get("excluded_apps") or []
        if cmd == "ping":
            resp = {"ok": True, "desktops": int(Atspi.get_desktop_count())}
        elif cmd == "snapshot":
            resp = {"ok": True, "elements": _walk((req.get("app_name") or "").strip().lower(), int(req.get("max_nodes", 250)), excluded_apps=excl)}
        elif cmd == "find":
            resp = {"ok": True, "match": _find(req.get("target") or "", int(req.get("max_nodes", 350)), excluded_apps=excl, app_filter=(req.get("app_name") or "").strip().lower())}
        elif cmd == "activate":
            resp = {"ok": _activate(req.get("target") or "", app_name=req.get("app_name") or "", excluded_apps=excl, max_nodes=int(req.get("max_nodes", 350)))}
        elif cmd == "insert_text":
            resp = {"ok": _insert_text(req.get("target") or "", str(req.get("text") or ""), app_name=req.get("app_name") or "", excluded_apps=excl, max_nodes=int(req.get("max_nodes", 350)))}
        elif cmd == "quit":
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
            break
        else:
            resp = {"ok": False, "error": f"unknown cmd: {cmd}"}
    except Exception as exc:
        resp = {"ok": False, "error": str(exc)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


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


class _AtspiSubprocessBridge:
    """Persistent NDJSON bridge to system /usr/bin/python3 for AT-SPI2 when venv lacks gi."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._python_bin = self._locate_system_python()
        self._available_cache: bool | None = None
        atexit.register(self.close)

    @staticmethod
    def _locate_system_python() -> str | None:
        for candidate in ("/usr/bin/python3", shutil.which("python3")):
            if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return None

    def is_available(self) -> bool:
        if self._available_cache is not None:
            return self._available_cache
        if not self._python_bin:
            self._available_cache = False
            return False
        try:
            proc = subprocess.run(
                [
                    self._python_bin,
                    "-c",
                    "import gi; gi.require_version('Atspi','2.0'); from gi.repository import Atspi; print(Atspi.get_desktop_count())",
                ],
                text=True,
                capture_output=True,
                timeout=2.0,
            )
            self._available_cache = proc.returncode == 0
        except Exception:
            self._available_cache = False
        return self._available_cache

    def _ensure_proc(self) -> subprocess.Popen[str] | None:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self._python_bin or not self.is_available():
            return None
        try:
            proc = subprocess.Popen(
                [self._python_bin, "-u", "-c", _ATSPI_BRIDGE_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            assert proc.stdout is not None
            ready_line = proc.stdout.readline().strip()
            if not ready_line:
                proc.terminate()
                return None
            self._proc = proc
            return proc
        except Exception:
            return None

    def request(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock:
            proc = self._ensure_proc()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return None
            try:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                raw = proc.stdout.readline().strip()
                if not raw:
                    self.close()
                    return None
                return json.loads(raw)
            except Exception:
                self.close()
                return None

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class AccessibilityEngine:
    """Queries native OS Accessibility APIs (AT-SPI on Linux, UIA on Windows, AX on macOS)."""

    def __init__(self) -> None:
        self._system = platform.system().lower()
        self._atspi = self._load_atspi() if self._system == "linux" else None
        self._bridge = _AtspiSubprocessBridge() if (self._system == "linux" and self._atspi is None) else None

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
        if self._atspi is not None:
            return True
        return bool(self._bridge is not None and self._bridge.is_available())

    def backend_name(self) -> str:
        if self._atspi is not None:
            return "at-spi2"
        if self._bridge is not None and self._bridge.is_available():
            return "at-spi2-bridge"
        return f"unavailable ({self._system})"

    @staticmethod
    def _privacy_filters() -> tuple[list[str], bool]:
        try:
            from yoo_brain.config import config_manager

            s = config_manager.settings
            excl = [str(p).strip().lower() for p in (getattr(s, "excluded_apps", None) or []) if str(p).strip()]
            priv = bool(getattr(s, "private_mode", False))
            return excl, priv
        except Exception:
            return [], False

    @staticmethod
    def _is_app_excluded(app_name: str, excluded_apps: list[str]) -> bool:
        low = (app_name or "").strip().lower()
        if "yoo" in low:
            return True
        return any(pat in low for pat in excluded_apps if pat)

    def _effective_app_filter(self, requested_app: str, private_mode: bool) -> str:
        target = " ".join((requested_app or "").strip().lower().split())
        if target or not private_mode:
            return target
        try:
            from yoo_brain.screen import get_active_window_info

            title, wm_class = get_active_window_info()
            hint = (wm_class or title or "").strip().lower()
            if hint and hint != "desktop":
                return hint
        except Exception:
            pass
        return target

    def snapshot_elements(self, app_name: str = "", max_nodes: int = 250) -> list[dict[str, Any]]:
        """Return a flat list of accessible UI element dicts for ShadowGrounder."""
        excluded_apps, private_mode = self._privacy_filters()
        target_app = self._effective_app_filter(app_name, private_mode)
        if self._atspi is not None:
            Atspi = self._atspi
            out: list[dict[str, Any]] = []
            visited = 0
            som_id = 1
            try:
                desktop = Atspi.get_desktop(0)
                app_count = desktop.get_child_count()
                for idx in range(app_count):
                    app = desktop.get_child_at_index(idx)
                    if app is None:
                        continue
                    cur_app = (app.get_name() or "").strip()
                    if self._is_app_excluded(cur_app, excluded_apps):
                        continue
                    if target_app and target_app not in cur_app.lower():
                        continue
                    stack = [app]
                    while stack and visited < max_nodes:
                        node = stack.pop()
                        visited += 1
                        try:
                            role = (node.get_role_name() or "control").strip()
                            name = (node.get_name() or node.get_description() or "").strip()
                            if name or "password" in role.lower():
                                comp = node.get_component_iface()
                                if comp is not None:
                                    rect = comp.get_extents(Atspi.CoordType.SCREEN)
                                    if rect.width > 0 and rect.height > 0:
                                        out.append(
                                            {
                                                "som_id": som_id,
                                                "name": name,
                                                "role": role,
                                                "x": int(rect.x + rect.width // 2),
                                                "y": int(rect.y + rect.height // 2),
                                                "bbox": {
                                                    "left": int(rect.x),
                                                    "top": int(rect.y),
                                                    "width": int(rect.width),
                                                    "height": int(rect.height),
                                                },
                                                "is_password": "password" in role.lower(),
                                                "app_name": cur_app,
                                                "backend": "at-spi2",
                                            }
                                        )
                                        som_id += 1
                            child_count = node.get_child_count()
                            for c_idx in range(min(child_count, 32) - 1, -1, -1):
                                child = node.get_child_at_index(c_idx)
                                if child is not None:
                                    stack.append(child)
                        except Exception:
                            continue
            except Exception:
                return out
            return out

        if self._bridge is not None and self._bridge.is_available():
            resp = self._bridge.request(
                {
                    "cmd": "snapshot",
                    "app_name": target_app,
                    "max_nodes": max_nodes,
                    "excluded_apps": excluded_apps,
                }
            )
            if resp and resp.get("ok"):
                return [
                    el
                    for el in (resp.get("elements") or [])
                    if not self._is_app_excluded(str(el.get("app_name") or ""), excluded_apps)
                ]
        return []

    def find_element(self, target: str, max_nodes: int = 350) -> A11yMatch | None:
        """Search accessible tree for a control matching target text and return its bounds."""
        query = target.strip().lower()
        if not query:
            return None

        excluded_apps, private_mode = self._privacy_filters()
        target_app = self._effective_app_filter("", private_mode)

        if self._atspi is None:
            if self._bridge is not None and self._bridge.is_available():
                resp = self._bridge.request(
                    {
                        "cmd": "find",
                        "target": query,
                        "max_nodes": max_nodes,
                        "excluded_apps": excluded_apps,
                        "app_name": target_app,
                    }
                )
                match = (resp or {}).get("match") if resp and resp.get("ok") else None
                if isinstance(match, dict) and not self._is_app_excluded(str(match.get("app_name") or ""), excluded_apps):
                    return A11yMatch(
                        name=str(match.get("name") or ""),
                        role=str(match.get("role") or "control"),
                        x=int(match.get("x", 0)),
                        y=int(match.get("y", 0)),
                        bbox=dict(match.get("bbox") or {}),
                        app_name=str(match.get("app_name") or ""),
                        backend=str(match.get("backend") or "at-spi2-bridge"),
                        node=None,
                    )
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
                if self._is_app_excluded(app_name, excluded_apps):
                    continue
                if target_app and target_app not in app_name.lower():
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
            if self._bridge is not None and self._bridge.is_available():
                excluded_apps, _ = self._privacy_filters()
                resp = self._bridge.request(
                    {
                        "cmd": "activate",
                        "target": match.name,
                        "app_name": match.app_name,
                        "excluded_apps": excluded_apps,
                    }
                )
                return bool(resp and resp.get("ok"))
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
            if self._bridge is not None and self._bridge.is_available():
                excluded_apps, _ = self._privacy_filters()
                resp = self._bridge.request(
                    {
                        "cmd": "insert_text",
                        "target": match.name,
                        "text": text,
                        "app_name": match.app_name,
                        "excluded_apps": excluded_apps,
                    }
                )
                return bool(resp and resp.get("ok"))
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
