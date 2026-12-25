"""Per-monitor DPI awareness and global-to-local CaptureRect coordinate mapping."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Literal, Sequence

_DPI_INITIALIZED = False
_DPI_MODE = "uninitialized"

_XRANDR_CONN_RE = re.compile(
    r"^(\S+)\s+connected\s+(primary\s+)?(\d+)x(\d+)\+(-?\d+)\+(-?\d+)",
    re.MULTILINE,
)
_GNOME_LOGICAL_RE = re.compile(
    r"\((-?\d+),\s*(-?\d+),\s*([0-9.]+),\s*(?:uint32\s+)?\d+,\s*(true|false),\s*\[([^\]]+)\]"
)
_GNOME_CONNECTOR_RE = re.compile(r"'([A-Za-z0-9_-]+)'")


def enable_per_monitor_dpi_awareness() -> str:
    """Enable OS per-monitor DPI awareness before importing GUI/capture modules."""
    global _DPI_INITIALIZED, _DPI_MODE
    if _DPI_INITIALIZED:
        return _DPI_MODE

    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
            ok = user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            if ok:
                _DPI_MODE = "win32-per-monitor-v2"
                _DPI_INITIALIZED = True
                return _DPI_MODE
        except Exception:
            pass
        try:
            shcore = ctypes.windll.shcore  # type: ignore[attr-defined]
            # PROCESS_PER_MONITOR_DPI_AWARE = 2
            shcore.SetProcessDpiAwareness(2)
            _DPI_MODE = "win32-per-monitor-v1"
            _DPI_INITIALIZED = True
            return _DPI_MODE
        except Exception:
            pass
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
            _DPI_MODE = "win32-system-aware"
        except Exception:
            _DPI_MODE = "win32-fallback"
        _DPI_INITIALIZED = True
        return _DPI_MODE

    if sys.platform == "darwin":
        _DPI_MODE = "macos-native"
    else:
        session = os.environ.get("XDG_SESSION_TYPE", "x11").lower()
        _DPI_MODE = f"linux-{session}-per-monitor"
    _DPI_INITIALIZED = True
    return _DPI_MODE


def get_linux_monitor_scales() -> dict[str, dict[str, Any]]:
    """Query per-monitor logical offsets and scale factors on Linux (GNOME/X11)."""
    monitors: dict[str, dict[str, Any]] = {}

    # 1. Default Xft.dpi fallback scale
    xft_scale = 1.0
    if shutil.which("xrdb"):
        try:
            xr = subprocess.run(["xrdb", "-query"], text=True, capture_output=True, timeout=1.2)
            if xr.returncode == 0:
                m_dpi = re.search(r"Xft\.dpi:\s*([0-9.]+)", xr.stdout)
                if m_dpi:
                    xft_scale = max(1.0, round(float(m_dpi.group(1)) / 96.0, 3))
        except Exception:
            pass

    # 2. GNOME Mutter DisplayConfig (accurate per-monitor fractional/integer scale)
    if shutil.which("gdbus"):
        try:
            gd = subprocess.run(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    "org.gnome.Mutter.DisplayConfig",
                    "--object-path",
                    "/org/gnome/Mutter/DisplayConfig",
                    "--method",
                    "org.gnome.Mutter.DisplayConfig.GetCurrentState",
                ],
                text=True,
                capture_output=True,
                timeout=1.5,
            )
            if gd.returncode == 0:
                for lx_s, ly_s, scale_s, primary_s, conns_raw in _GNOME_LOGICAL_RE.findall(gd.stdout):
                    lx, ly = int(lx_s), int(ly_s)
                    scale = float(scale_s)
                    is_primary = primary_s == "true"
                    for conn in _GNOME_CONNECTOR_RE.findall(conns_raw):
                        # Filter out vendor codes when tuple entries are ('HDMI-1-0', 'GSM', 'LG ULTRAGEAR', ...)
                        if "-" in conn or conn.startswith(("eDP", "DP", "HDMI", "VGA", "DVI", "LVDS", "Virtual")):
                            monitors[conn] = {
                                "output": conn,
                                "left": lx,
                                "top": ly,
                                "scale": scale,
                                "primary": is_primary,
                            }
                            break
        except Exception:
            pass

    # 3. Supplement / fallback via xrandr --query
    if shutil.which("xrandr"):
        try:
            xr = subprocess.run(["xrandr", "--query"], text=True, capture_output=True, timeout=1.5)
            if xr.returncode == 0:
                for conn, prim, w_s, h_s, x_s, y_s in _XRANDR_CONN_RE.findall(xr.stdout):
                    entry = monitors.get(conn)
                    if entry is None:
                        monitors[conn] = {
                            "output": conn,
                            "left": int(x_s),
                            "top": int(y_s),
                            "width": int(w_s),
                            "height": int(h_s),
                            "scale": xft_scale,
                            "primary": bool(prim),
                        }
                    else:
                        entry.setdefault("width", int(w_s))
                        entry.setdefault("height", int(h_s))
        except Exception:
            pass

    return monitors


def get_windows_monitor_scale(left: int, top: int, width: int, height: int) -> float:
    """Query per-monitor DPI scale on Windows via MonitorFromPoint + GetDpiForMonitor."""
    if sys.platform != "win32":
        return 1.0
    try:
        class _POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        cx = int(left + max(1, width) // 2)
        cy = int(top + max(1, height) // 2)
        # MONITOR_DEFAULTTONEAREST = 2
        hmon = ctypes.windll.user32.MonitorFromPoint(_POINT(cx, cy), 2)  # type: ignore[attr-defined]
        dpi_x = ctypes.c_uint()
        dpi_y = ctypes.c_uint()
        # MDT_EFFECTIVE_DPI = 0
        hr = ctypes.windll.shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))  # type: ignore[attr-defined]
        if hr == 0 and dpi_x.value > 0:
            return round(dpi_x.value / 96.0, 3)
    except Exception:
        pass
    return 1.0


@dataclass(frozen=True)
class CaptureRect:
    """Exact global OS bounding rectangle and scale metadata for a locked capture target."""

    target_id: str
    kind: Literal["display", "window"]
    label: str
    left: int
    top: int
    width: int
    height: int
    scale_x: float = 1.0
    scale_y: float = 1.0
    dpi_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "kind": self.kind,
            "label": self.label,
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "dpi_scale": self.dpi_scale,
        }

    def center(self) -> tuple[int, int]:
        return (self.left + max(1, self.width) // 2, self.top + max(1, self.height) // 2)

    def corners(self) -> dict[str, tuple[int, int]]:
        """Return exact inclusive corner coordinates inside this CaptureRect."""
        max_x = self.left + max(1, self.width) - 1
        max_y = self.top + max(1, self.height) - 1
        return {
            "top_left": (self.left, self.top),
            "top_right": (max_x, self.top),
            "bottom_right": (max_x, max_y),
            "bottom_left": (self.left, max_y),
        }


def clamp_to_rect(x: int, y: int, rect: CaptureRect) -> tuple[int, int]:
    """Clamp signed global X11 physical pixel coordinates into `rect` bounds (supports negative origins)."""
    min_x = rect.left
    min_y = rect.top
    max_x = rect.left + max(1, rect.width) - 1
    max_y = rect.top + max(1, rect.height) - 1
    return max(min_x, min(max_x, int(x))), max(min_y, min(max_y, int(y)))


def logical_to_physical_xy(
    x: int | float,
    y: int | float,
    *,
    dpi_scale: float = 1.0,
    offset_x: int = 0,
    offset_y: int = 0,
) -> tuple[int, int]:
    """Convert logical coordinates into canonical signed X11 physical screen pixels."""
    scale = dpi_scale if dpi_scale and dpi_scale > 0 else 1.0
    return (
        int(offset_x) + int(round(float(x) * float(scale))),
        int(offset_y) + int(round(float(y) * float(scale))),
    )


def local_box_to_global(
    box_xyxy: Sequence[int | float],
    rect: CaptureRect,
    *,
    clamp: bool = True,
) -> tuple[int, int, dict[str, int]]:
    """Map local image [x1, y1, x2, y2] coordinates to canonical X11 physical screen pixels.

    Canonical contract:
      - ALL global coordinates inside `services/brain` and `services/actuation-rs` are signed
        X11 physical screen pixels (supporting negative-origin multi-monitor setups).
      - `rect.scale_x` / `rect.scale_y` represent `captured_image_px / physical_rect_px`
        (1.0 when captured at native 1:1 physical resolution; e.g. 0.5 for a 2x downscaled image
        or 2.0 for a HiDPI 2x logical-size rect). Dividing local image pixels by `scale_x`/`scale_y`
        maps them into physical screen pixels.
    """
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    sx = rect.scale_x if rect.scale_x > 0 else 1.0
    sy = rect.scale_y if rect.scale_y > 0 else 1.0

    global_x = rect.left + round(((x1 + x2) / 2.0) / sx)
    global_y = rect.top + round(((y1 + y2) / 2.0) / sy)

    g_left = rect.left + round(x1 / sx)
    g_top = rect.top + round(y1 / sy)
    g_right = rect.left + round(x2 / sx)
    g_bottom = rect.top + round(y2 / sy)

    if clamp:
        global_x, global_y = clamp_to_rect(global_x, global_y, rect)
        g_left, g_top = clamp_to_rect(g_left, g_top, rect)
        g_right, g_bottom = clamp_to_rect(g_right, g_bottom, rect)

    bbox = {
        "left": g_left,
        "top": g_top,
        "width": max(1, g_right - g_left),
        "height": max(1, g_bottom - g_top),
    }
    return global_x, global_y, bbox
