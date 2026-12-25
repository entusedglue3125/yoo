"""Display & single-window target registry enforcing locked CaptureRect screen captures."""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import Any

import mss

from yoo_brain.config import ConfigUpdateRequest, config_manager
from yoo_brain.dpi import CaptureRect, get_linux_monitor_scales, get_windows_monitor_scale


def list_displays() -> list[dict[str, Any]]:
    """Enumerate individual physical displays from mss.monitors[1:] (never virtual desktop [0])."""
    linux_scales = get_linux_monitor_scales() if sys.platform.startswith("linux") else {}
    displays: list[dict[str, Any]] = []

    with mss.MSS() as sct:
        raw_mons = sct.monitors[1:] if len(sct.monitors) > 1 else [sct.monitors[0]]
        for idx, m in enumerate(raw_mons, start=1):
            left = int(m.get("left", 0))
            top = int(m.get("top", 0))
            width = int(m.get("width", 1920))
            height = int(m.get("height", 1080))
            output = str(m.get("output") or "").strip()
            name_hint = str(m.get("name") or "").strip()
            is_primary = bool(m.get("is_primary", idx == 1))

            scale = 1.0
            if sys.platform == "win32":
                scale = get_windows_monitor_scale(left, top, width, height)
            elif linux_scales:
                meta = linux_scales.get(output)
                if meta is None:
                    for candidate in linux_scales.values():
                        if candidate.get("left") == left and candidate.get("top") == top:
                            meta = candidate
                            break
                if meta is not None:
                    scale = float(meta.get("scale", 1.0) or 1.0)
                    if not output and meta.get("output"):
                        output = str(meta["output"])
                    is_primary = bool(meta.get("primary", is_primary))

            tag = output or name_hint or f"{width}x{height}"
            label = f"Display {idx} ({tag})"
            displays.append(
                {
                    "id": f"display:{idx}",
                    "kind": "display",
                    "index": idx,
                    "name": label,
                    "output": output or f"display-{idx}",
                    "primary": is_primary,
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                    "scale": scale,
                }
            )
    return displays


def _scale_for_point(x: int, y: int, displays: list[dict[str, Any]]) -> float:
    for d in displays:
        if d["left"] <= x < d["left"] + d["width"] and d["top"] <= y < d["top"] + d["height"]:
            return float(d.get("scale", 1.0) or 1.0)
    return float(displays[0].get("scale", 1.0)) if displays else 1.0


def _list_windows_win32(displays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    try:
        import win32gui  # type: ignore[import-untyped]
        import win32process  # type: ignore[import-untyped]

        def _enum_cb(hwnd: int, _extra: Any) -> None:
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return
            lowered = title.lower()
            if "yoo — dynamic notch" in lowered or "yoo-notch-ui" in lowered:
                return
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            width, height = right - left, bottom - top
            if width < 80 or height < 80:
                return
            cls_name = ""
            try:
                cls_name = win32gui.GetClassName(hwnd) or ""
            except Exception:
                pass
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            scale = _scale_for_point(left + width // 2, top + height // 2, displays)
            windows.append(
                {
                    "id": f"window:{hex(hwnd)}",
                    "kind": "window",
                    "title": title[:80],
                    "app_name": (cls_name or f"pid:{pid}")[:48],
                    "left": int(left),
                    "top": int(top),
                    "width": int(width),
                    "height": int(height),
                    "scale": scale,
                }
            )

        win32gui.EnumWindows(_enum_cb, None)
        return windows
    except Exception:
        pass

    try:
        import pygetwindow as gw  # type: ignore[import-untyped]

        for idx, w in enumerate(gw.getAllWindows()):
            title = (getattr(w, "title", "") or "").strip()
            if not title or getattr(w, "isMinimized", False):
                continue
            width, height = int(getattr(w, "width", 0)), int(getattr(w, "height", 0))
            left, top = int(getattr(w, "left", 0)), int(getattr(w, "top", 0))
            if width < 80 or height < 80:
                continue
            if "yoo — dynamic notch" in title.lower():
                continue
            scale = _scale_for_point(left + width // 2, top + height // 2, displays)
            windows.append(
                {
                    "id": f"window:gw-{idx}",
                    "kind": "window",
                    "title": title[:80],
                    "app_name": title.split("-")[-1].strip()[:40],
                    "left": left,
                    "top": top,
                    "width": width,
                    "height": height,
                    "scale": scale,
                }
            )
    except Exception:
        pass
    return windows


def _list_windows_linux_xlib(displays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from Xlib import X, display as xdisplay  # type: ignore[import-untyped]

    d = xdisplay.Display()
    windows: list[dict[str, Any]] = []
    try:
        root = d.screen().root
        cl_atom = d.intern_atom("_NET_CLIENT_LIST")
        wm_name_atom = d.intern_atom("_NET_WM_NAME")
        wm_state_atom = d.intern_atom("_NET_WM_STATE")
        wm_type_atom = d.intern_atom("_NET_WM_WINDOW_TYPE")
        hidden_atom = d.intern_atom("_NET_WM_STATE_HIDDEN")
        desktop_atom = d.intern_atom("_NET_WM_WINDOW_TYPE_DESKTOP")
        dock_atom = d.intern_atom("_NET_WM_WINDOW_TYPE_DOCK")

        prop = root.get_full_property(cl_atom, X.AnyPropertyType)
        if not prop or not prop.value:
            return []

        for wid in prop.value:
            try:
                win = d.create_resource_object("window", wid)
                attrs = win.get_attributes()
                if attrs.map_state != X.IsViewable:
                    continue

                wt = win.get_full_property(wm_type_atom, X.AnyPropertyType)
                if wt and wt.value and any(a in (desktop_atom, dock_atom) for a in wt.value):
                    continue

                st = win.get_full_property(wm_state_atom, X.AnyPropertyType)
                if st and st.value and hidden_atom in list(st.value):
                    continue

                nm = win.get_full_property(wm_name_atom, 0)
                if nm and nm.value:
                    raw_nm = nm.value
                    title = raw_nm.decode("utf-8", errors="replace") if isinstance(raw_nm, bytes) else str(raw_nm)
                else:
                    title = win.get_wm_name() or ""
                title = title.strip()
                if not title:
                    continue

                cls_tuple = win.get_wm_class() or ("", "")
                app_name = str(cls_tuple[-1] or cls_tuple[0] or "window").strip()
                geom = win.get_geometry()
                width = int(geom.width)
                height = int(geom.height)

                haystack = f"{title.lower()} {app_name.lower()}"
                if "yoo-notch-ui" in haystack or "yoo — dynamic notch" in haystack or (title.lower() == "yoo" and height <= 60):
                    continue
                if width < 80 or height < 80:
                    continue

                tr = root.translate_coords(win, 0, 0)
                left = int(tr.x)
                top = int(tr.y)
                scale = _scale_for_point(left + width // 2, top + height // 2, displays)
                windows.append(
                    {
                        "id": f"window:{hex(wid)}",
                        "kind": "window",
                        "title": title[:80],
                        "app_name": app_name[:48],
                        "left": left,
                        "top": top,
                        "width": width,
                        "height": height,
                        "scale": scale,
                    }
                )
            except Exception:
                continue
    finally:
        d.close()
    return windows


def _list_windows_linux_cli(displays: list[dict[str, Any]]) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    if shutil.which("wmctrl"):
        try:
            proc = subprocess.run(["wmctrl", "-lGx"], text=True, capture_output=True, timeout=1.5)
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    parts = line.split(None, 8)
                    if len(parts) < 9:
                        continue
                    wid_hex, _desk, x_s, y_s, w_s, h_s, wm_cls, _host, title = parts
                    left, top, width, height = int(x_s), int(y_s), int(w_s), int(h_s)
                    if width < 80 or height < 80:
                        continue
                    if "yoo-notch-ui" in wm_cls.lower() or "yoo — dynamic notch" in title.lower():
                        continue
                    app_name = wm_cls.split(".")[-1]
                    scale = _scale_for_point(left + width // 2, top + height // 2, displays)
                    windows.append(
                        {
                            "id": f"window:{wid_hex}",
                            "kind": "window",
                            "title": title[:80],
                            "app_name": app_name[:48],
                            "left": left,
                            "top": top,
                            "width": width,
                            "height": height,
                            "scale": scale,
                        }
                    )
                return windows
        except Exception:
            pass
    return windows


def list_windows() -> list[dict[str, Any]]:
    """Enumerate visible desktop windows with global bounding rectangles."""
    displays = list_displays()
    if sys.platform == "win32":
        return _list_windows_win32(displays)
    if sys.platform.startswith("linux"):
        try:
            return _list_windows_linux_xlib(displays)
        except Exception:
            return _list_windows_linux_cli(displays)
    return []


class TargetManager:
    """Tracks the user-locked display or window target and resolves live CaptureRects."""

    def get_selected_target_id(self) -> str:
        return (config_manager.settings.vision_target or "display:1").strip() or "display:1"

    def list_targets(self) -> dict[str, Any]:
        displays = list_displays()
        windows = list_windows()
        selected_id = self.get_selected_target_id()
        rect = self.get_capture_rect(selected_id, displays=displays, windows=windows)
        return {
            "ok": True,
            "selected_target_id": rect.target_id,
            "active_rect": rect.to_dict(),
            "displays": displays,
            "windows": windows,
        }

    def select_target(self, target_id: str) -> CaptureRect:
        cleaned = target_id.strip()
        displays = list_displays()
        windows = list_windows()
        valid_ids = {d["id"] for d in displays} | {w["id"] for w in windows}
        if cleaned not in valid_ids:
            raise ValueError(f"Unknown vision target '{cleaned}'.")
        config_manager.update(ConfigUpdateRequest(vision_target=cleaned))
        return self.get_capture_rect(cleaned, displays=displays, windows=windows)

    def get_capture_rect(
        self,
        target_id: str | None = None,
        displays: list[dict[str, Any]] | None = None,
        windows: list[dict[str, Any]] | None = None,
    ) -> CaptureRect:
        """Resolve exact CaptureRect for a single display or window (never virtual desktop [0])."""
        tid = (target_id or self.get_selected_target_id()).strip()
        if displays is None:
            displays = list_displays()

        if tid.startswith("window:"):
            if windows is None:
                windows = list_windows()
            win = next((w for w in windows if w["id"] == tid), None)
            if win is not None:
                left = int(win["left"])
                top = int(win["top"])
                width = int(win["width"])
                height = int(win["height"])

                # Clip partially offscreen window rect to virtual screen bounds so mss.grab never fails
                if displays:
                    vmin_x = min(d["left"] for d in displays)
                    vmin_y = min(d["top"] for d in displays)
                    vmax_x = max(d["left"] + d["width"] for d in displays)
                    vmax_y = max(d["top"] + d["height"] for d in displays)
                    right = min(vmax_x, left + width)
                    bottom = min(vmax_y, top + height)
                    left = max(vmin_x, left)
                    top = max(vmin_y, top)
                    width = right - left
                    height = bottom - top

                if width >= 40 and height >= 40:
                    app = str(win.get("app_name") or "Window")
                    title = str(win.get("title") or tid)
                    win_scale = float(win.get("scale", 1.0) or 1.0)
                    return CaptureRect(
                        target_id=tid,
                        kind="window",
                        label=f"{app} — {title[:40]}",
                        left=left,
                        top=top,
                        width=width,
                        height=height,
                        scale_x=win_scale,
                        scale_y=win_scale,
                        dpi_scale=win_scale,
                    )

        chosen = next((d for d in displays if d["id"] == tid), None)
        if chosen is None:
            chosen = next((d for d in displays if d.get("primary")), None) or (displays[0] if displays else None)

        if chosen is None:
            return CaptureRect(
                target_id="display:1",
                kind="display",
                label="Display 1 (1920x1080)",
                left=0,
                top=0,
                width=1920,
                height=1080,
                scale_x=1.0,
                scale_y=1.0,
                dpi_scale=1.0,
            )

        chosen_scale = float(chosen.get("scale", 1.0) or 1.0)
        return CaptureRect(
            target_id=str(chosen["id"]),
            kind="display",
            label=str(chosen["name"]),
            left=int(chosen["left"]),
            top=int(chosen["top"]),
            width=int(chosen["width"]),
            height=int(chosen["height"]),
            scale_x=chosen_scale,
            scale_y=chosen_scale,
            dpi_scale=chosen_scale,
        )


target_manager = TargetManager()
