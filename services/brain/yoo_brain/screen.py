"""Changed-frame screen stream, private-mode window redaction, and HiDPI coordinate calibration."""

from __future__ import annotations

import base64
import io
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

import mss
from PIL import Image, ImageChops, ImageDraw

from yoo_brain.config import config_manager
from yoo_brain.dpi import CaptureRect
from yoo_brain.targets import target_manager

logger = logging.getLogger("yoo_brain.screen")

_REDACTION_STATUS: dict[str, object] = {"active": True, "warning": ""}

if TYPE_CHECKING:
    from yoo_brain.visual_history import VisualHistoryStore


@dataclass(frozen=True)
class MonitorInfo:
    left: int
    top: int
    width: int
    height: int
    scale_factor: float = 1.0


@dataclass
class ScreenFrame:
    jpeg_bytes: bytes
    width: int
    height: int
    scaled_width: int
    scaled_height: int
    monitor: MonitorInfo
    timestamp_ms: int
    changed: bool
    mad_score: float
    redacted_count: int = 0
    active_window: str = "Desktop"
    wm_class: str = ""
    capture_rect: CaptureRect | None = None
    png_bytes: bytes | None = None
    redaction_active: bool = True
    redaction_warning: str = ""

    def to_base64(self) -> str:
        return base64.b64encode(self.jpeg_bytes).decode("ascii")


def norm_to_physical(
    box_1000: Iterable[int | float],
    monitor: MonitorInfo,
    capture_rect: CaptureRect | None = None,
) -> tuple[int, int, dict[str, int]]:
    """Convert normalized [ymin, xmin, ymax, xmax] (0-1000) to global OS center (x, y) and bbox."""
    ymin, xmin, ymax, xmax = [max(0.0, min(1000.0, float(v))) for v in box_1000]
    if ymax < ymin:
        ymin, ymax = ymax, ymin
    if xmax < xmin:
        xmin, xmax = xmax, xmin

    origin_left = capture_rect.left if capture_rect is not None else monitor.left
    origin_top = capture_rect.top if capture_rect is not None else monitor.top
    width = capture_rect.width if capture_rect is not None else monitor.width
    height = capture_rect.height if capture_rect is not None else monitor.height
    sx = monitor.scale_factor if monitor.scale_factor > 0 else 1.0

    left = origin_left + round((xmin / 1000.0) * width * sx)
    top = origin_top + round((ymin / 1000.0) * height * sx)
    right = origin_left + round((xmax / 1000.0) * width * sx)
    bottom = origin_top + round((ymax / 1000.0) * height * sx)

    bbox = {
        "left": left,
        "top": top,
        "width": max(1, right - left),
        "height": max(1, bottom - top),
    }
    cx = left + bbox["width"] // 2
    cy = top + bbox["height"] // 2
    return cx, cy, bbox


def compute_thumbnail_mad(prev_thumb: Image.Image | None, curr_thumb: Image.Image) -> float:
    """Compute Mean Absolute Difference (0-255) between two small grayscale thumbnails."""
    if prev_thumb is None or prev_thumb.size != curr_thumb.size:
        return 255.0
    diff = ImageChops.difference(prev_thumb, curr_thumb)
    hist = diff.histogram()
    total_pixels = curr_thumb.width * curr_thumb.height
    if total_pixels == 0:
        return 0.0
    weighted_sum = sum(val * count for val, count in enumerate(hist))
    return weighted_sum / float(total_pixels)


def _is_yoo_or_desktop_window(title: str, wm_class: str) -> bool:
    t = (title or "").strip().lower()
    c = (wm_class or "").strip().lower()
    if not t or t == "desktop":
        return True
    hay = f"{t} {c}"
    if any(tok in hay for tok in ("yoo — dynamic notch", "yoo-notch", "yoo notch", "notch-ui")):
        return True
    if t == "yoo" or c == "yoo":
        return True
    return False


def _read_x11_window_meta(win: object, net_wm_name: int) -> tuple[str, str]:
    title = ""
    wm_name = win.get_full_property(net_wm_name, 0)  # type: ignore[attr-defined]
    if wm_name and wm_name.value:
        raw = wm_name.value
        title = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    if not title:
        title = win.get_wm_name() or ""  # type: ignore[attr-defined]
    cls_tuple = win.get_wm_class() or ("", "")  # type: ignore[attr-defined]
    wm_class = str(cls_tuple[-1] or cls_tuple[0] or "").strip()
    return title.strip(), wm_class


def get_active_window_info() -> tuple[str, str]:
    """Return (active_window_title, wm_class) from X11, skipping Yoo's own notch overlay."""
    d = None
    try:
        from Xlib import X, display as xdisplay  # type: ignore[import-untyped]

        d = xdisplay.Display()
        root = d.screen().root
        net_active = d.intern_atom("_NET_ACTIVE_WINDOW")
        net_wm_name = d.intern_atom("_NET_WM_NAME")

        # 1. Prefer _NET_ACTIVE_WINDOW if it isn't empty, Desktop, or Yoo's own notch.
        prop = root.get_full_property(net_active, X.AnyPropertyType)
        active_id = prop.value[0] if prop and len(prop.value) and prop.value[0] else None
        if active_id:
            try:
                win = d.create_resource_object("window", active_id)
                title, wm_class = _read_x11_window_meta(win, net_wm_name)
                if not _is_yoo_or_desktop_window(title, wm_class):
                    return title[:80], wm_class[:64]
            except Exception:
                pass

        # 2. Fallback: walk _NET_CLIENT_LIST_STACKING in reverse (topmost normal user window).
        net_stacking = d.intern_atom("_NET_CLIENT_LIST_STACKING")
        wm_type_atom = d.intern_atom("_NET_WM_WINDOW_TYPE")
        wm_state_atom = d.intern_atom("_NET_WM_STATE")
        hidden_atom = d.intern_atom("_NET_WM_STATE_HIDDEN")
        desktop_atom = d.intern_atom("_NET_WM_WINDOW_TYPE_DESKTOP")
        dock_atom = d.intern_atom("_NET_WM_WINDOW_TYPE_DOCK")

        stack_prop = root.get_full_property(net_stacking, X.AnyPropertyType)
        if stack_prop and stack_prop.value:
            for wid in reversed(list(stack_prop.value)):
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
                    geom = win.get_geometry()
                    if int(geom.width) < 80 or int(geom.height) < 80:
                        continue
                    title, wm_class = _read_x11_window_meta(win, net_wm_name)
                    if not _is_yoo_or_desktop_window(title, wm_class):
                        return title[:80], wm_class[:64]
                except Exception:
                    continue

        return "Desktop", ""
    except Exception:
        return "Desktop", ""
    finally:
        if d is not None:
            try:
                d.close()
            except Exception:
                pass


def get_active_window_name() -> str:
    """Return the active X11 window title or 'Desktop' if unavailable."""
    title, _ = get_active_window_info()
    return title


def get_redaction_status() -> dict[str, object]:
    """Return current screen redaction status and any backend warning."""
    return dict(_REDACTION_STATUS)


def _find_excluded_window_rects(
    excluded_apps: list[str],
    private_mode: bool,
) -> list[tuple[int, int, int, int]]:
    """Inspect visible X11 windows and return (x1, y1, x2, y2) boxes to redact."""
    if not excluded_apps and not private_mode:
        _REDACTION_STATUS["active"] = True
        _REDACTION_STATUS["warning"] = ""
        return []
    d = None
    try:
        from Xlib import X, display as xdisplay  # type: ignore[import-untyped]

        d = xdisplay.Display()
        root = d.screen().root
        net_client_list = d.intern_atom("_NET_CLIENT_LIST")
        net_active_window = d.intern_atom("_NET_ACTIVE_WINDOW")
        net_wm_name = d.intern_atom("_NET_WM_NAME")

        active_prop = root.get_full_property(net_active_window, X.AnyPropertyType)
        active_id = active_prop.value[0] if active_prop and len(active_prop.value) else None

        # If Yoo's notch or Desktop owns focus, resolve the real topmost user window
        if active_id is not None:
            try:
                awin = d.create_resource_object("window", active_id)
                atitle, acls = _read_x11_window_meta(awin, net_wm_name)
                if _is_yoo_or_desktop_window(atitle, acls):
                    active_id = None
            except Exception:
                active_id = None
        if active_id is None and private_mode:
            net_stacking = d.intern_atom("_NET_CLIENT_LIST_STACKING")
            wm_type_atom = d.intern_atom("_NET_WM_WINDOW_TYPE")
            wm_state_atom = d.intern_atom("_NET_WM_STATE")
            hidden_atom = d.intern_atom("_NET_WM_STATE_HIDDEN")
            desktop_atom = d.intern_atom("_NET_WM_WINDOW_TYPE_DESKTOP")
            dock_atom = d.intern_atom("_NET_WM_WINDOW_TYPE_DOCK")
            stack_prop = root.get_full_property(net_stacking, X.AnyPropertyType)
            if stack_prop and stack_prop.value:
                for wid in reversed(list(stack_prop.value)):
                    try:
                        swin = d.create_resource_object("window", wid)
                        if swin.get_attributes().map_state != X.IsViewable:
                            continue
                        wt = swin.get_full_property(wm_type_atom, X.AnyPropertyType)
                        if wt and wt.value and any(a in (desktop_atom, dock_atom) for a in wt.value):
                            continue
                        st = swin.get_full_property(wm_state_atom, X.AnyPropertyType)
                        if st and st.value and hidden_atom in list(st.value):
                            continue
                        stitle, scls = _read_x11_window_meta(swin, net_wm_name)
                        if not _is_yoo_or_desktop_window(stitle, scls):
                            active_id = wid
                            break
                    except Exception:
                        continue

        clients_prop = root.get_full_property(net_client_list, X.AnyPropertyType)
        if not clients_prop:
            _REDACTION_STATUS["active"] = True
            _REDACTION_STATUS["warning"] = ""
            return []

        lowered_patterns = [p.lower() for p in excluded_apps if p.strip()]
        rects: list[tuple[int, int, int, int]] = []

        for win_id in clients_prop.value:
            try:
                win = d.create_resource_object("window", win_id)
                attrs = win.get_attributes()
                if attrs.map_state != X.IsViewable:
                    continue

                title, wm_class = _read_x11_window_meta(win, net_wm_name)
                haystack = f"{title.lower()} {wm_class.lower()}"

                # Never redact Yoo's own notch overlay or Desktop
                if _is_yoo_or_desktop_window(title, wm_class):
                    continue

                is_excluded = any(pat in haystack for pat in lowered_patterns)
                is_non_active_in_private = private_mode and active_id is not None and win_id != active_id
                if not (is_excluded or is_non_active_in_private):
                    continue

                geom = win.get_geometry()
                coords = root.translate_coords(win, 0, 0)
                x1, y1 = int(coords.x), int(coords.y)
                x2, y2 = x1 + int(geom.width), y1 + int(geom.height)
                if x2 > x1 and y2 > y1:
                    rects.append((x1, y1, x2, y2))
            except Exception:
                continue

        _REDACTION_STATUS["active"] = True
        _REDACTION_STATUS["warning"] = ""
        return rects
    except Exception as exc:
        msg = f"Window redaction unavailable on this backend ({type(exc).__name__}: {exc}). Excluded apps/private mode may not be masked."
        logger.warning("%s", msg)
        _REDACTION_STATUS["active"] = False
        _REDACTION_STATUS["warning"] = msg
        return []
    finally:
        if d is not None:
            try:
                d.close()
            except Exception:
                pass


class ScreenStream:
    """Captures monitor frames, redacts private/excluded windows, and tracks changed frames."""

    def __init__(
        self,
        change_threshold: float = 1.8,
        visual_history: VisualHistoryStore | None = None,
    ) -> None:
        self.change_threshold = change_threshold
        self.visual_history = visual_history
        self._prev_thumb: Image.Image | None = None
        self._last_frame: ScreenFrame | None = None

    @property
    def last_frame(self) -> ScreenFrame | None:
        return self._last_frame

    def capture(
        self,
        max_width: int = 1280,
        quality: int = 72,
        force_changed: bool = False,
        target_id: str | None = None,
        native_resolution: bool = False,
    ) -> ScreenFrame:
        """Grab strictly the locked CaptureRect (single display or window), apply redaction, and compute delta."""
        rect = target_manager.get_capture_rect(target_id)
        grab_box = {
            "left": rect.left,
            "top": rect.top,
            "width": max(1, rect.width),
            "height": max(1, rect.height),
        }
        with mss.MSS() as sct:
            raw = sct.grab(grab_box)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

        actual_scale_x = img.width / float(max(1, rect.width))
        actual_scale_y = img.height / float(max(1, rect.height))
        resolved_rect = CaptureRect(
            target_id=rect.target_id,
            kind=rect.kind,
            label=rect.label,
            left=rect.left,
            top=rect.top,
            width=rect.width,
            height=rect.height,
            scale_x=actual_scale_x,
            scale_y=actual_scale_y,
            dpi_scale=rect.dpi_scale,
        )
        monitor = MonitorInfo(
            left=resolved_rect.left,
            top=resolved_rect.top,
            width=resolved_rect.width,
            height=resolved_rect.height,
            scale_factor=1.0,
        )

        settings = config_manager.settings
        redacted_count = 0
        rects = _find_excluded_window_rects(settings.excluded_apps, settings.private_mode)
        if rects:
            draw = ImageDraw.Draw(img)
            for x1, y1, x2, y2 in rects:
                rx1 = max(0, round((x1 - monitor.left) * actual_scale_x))
                ry1 = max(0, round((y1 - monitor.top) * actual_scale_y))
                rx2 = min(img.width, round((x2 - monitor.left) * actual_scale_x))
                ry2 = min(img.height, round((y2 - monitor.top) * actual_scale_y))
                if rx2 > rx1 and ry2 > ry1:
                    draw.rectangle([rx1, ry1, rx2, ry2], fill=(0, 0, 0))
                    redacted_count += 1

        orig_w, orig_h = img.size
        if not native_resolution and orig_w > max_width:
            ratio = max_width / float(orig_w)
            new_h = max(1, int(orig_h * ratio))
            scaled_img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)
        else:
            scaled_img = img

        curr_thumb = scaled_img.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
        mad = compute_thumbnail_mad(self._prev_thumb, curr_thumb)
        changed = force_changed or self._prev_thumb is None or mad >= self.change_threshold
        if changed:
            self._prev_thumb = curr_thumb

        buf = io.BytesIO()
        scaled_img.save(buf, format="JPEG", quality=92 if native_resolution else quality, optimize=True)
        png_bytes: bytes | None = None
        if native_resolution:
            png_buf = io.BytesIO()
            img.save(png_buf, format="PNG")
            png_bytes = png_buf.getvalue()

        active_win, active_wm_class = get_active_window_info()
        if resolved_rect.kind == "window":
            active_win = resolved_rect.label
            if not active_wm_class and " — " in resolved_rect.label:
                active_wm_class = resolved_rect.label.split(" — ", 1)[0].strip()
        frame = ScreenFrame(
            jpeg_bytes=buf.getvalue(),
            width=orig_w,
            height=orig_h,
            scaled_width=scaled_img.width,
            scaled_height=scaled_img.height,
            monitor=monitor,
            timestamp_ms=int(time.time() * 1000),
            changed=changed,
            mad_score=round(mad, 3),
            redacted_count=redacted_count,
            active_window=active_win,
            wm_class=active_wm_class,
            capture_rect=resolved_rect,
            png_bytes=png_bytes,
            redaction_active=bool(_REDACTION_STATUS["active"]),
            redaction_warning=str(_REDACTION_STATUS["warning"] or ""),
        )
        self._last_frame = frame
        if self.visual_history is not None and frame.changed:
            self.visual_history.save_frame(
                frame.jpeg_bytes,
                width=frame.scaled_width,
                height=frame.scaled_height,
                label="screen",
                ts=frame.timestamp_ms / 1000.0,
            )
        return frame


screen_stream = ScreenStream()
