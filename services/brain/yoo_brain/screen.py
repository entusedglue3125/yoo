"""Changed-frame screen stream, private-mode window redaction, and HiDPI coordinate calibration."""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from typing import Iterable

import mss
from PIL import Image, ImageChops, ImageDraw

from yoo_brain.config import config_manager
from yoo_brain.dpi import CaptureRect
from yoo_brain.targets import target_manager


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


def get_active_window_info() -> tuple[str, str]:
    """Return (active_window_title, wm_class) from X11, falling back to ('Desktop', '')."""
    try:
        from Xlib import X, display as xdisplay  # type: ignore[import-untyped]

        d = xdisplay.Display()
        root = d.screen().root
        net_active = d.intern_atom("_NET_ACTIVE_WINDOW")
        net_wm_name = d.intern_atom("_NET_WM_NAME")
        prop = root.get_full_property(net_active, X.AnyPropertyType)
        if not prop or not len(prop.value) or not prop.value[0]:
            d.close()
            return "Desktop", ""
        win = d.create_resource_object("window", prop.value[0])
        title = ""
        wm_name = win.get_full_property(net_wm_name, 0)
        if wm_name and wm_name.value:
            raw = wm_name.value
            title = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        if not title:
            title = win.get_wm_name() or ""
        cls_tuple = win.get_wm_class() or ("", "")
        wm_class = str(cls_tuple[-1] or cls_tuple[0] or "").strip()
        d.close()
        title = title.strip()
        if not title or "yoo — dynamic notch" in title.lower():
            return "Desktop", ""
        return title[:80], wm_class[:64]
    except Exception:
        return "Desktop", ""


def get_active_window_name() -> str:
    """Return the active X11 window title or 'Desktop' if unavailable."""
    title, _ = get_active_window_info()
    return title


def _find_excluded_window_rects(
    excluded_apps: list[str],
    private_mode: bool,
) -> list[tuple[int, int, int, int]]:
    """Inspect visible X11 windows and return (x1, y1, x2, y2) boxes to redact."""
    if not excluded_apps and not private_mode:
        return []
    try:
        from Xlib import X, display as xdisplay  # type: ignore[import-untyped]

        d = xdisplay.Display()
        root = d.screen().root
        net_client_list = d.intern_atom("_NET_CLIENT_LIST")
        net_active_window = d.intern_atom("_NET_ACTIVE_WINDOW")
        net_wm_name = d.intern_atom("_NET_WM_NAME")

        active_prop = root.get_full_property(net_active_window, X.AnyPropertyType)
        active_id = active_prop.value[0] if active_prop and len(active_prop.value) else None

        clients_prop = root.get_full_property(net_client_list, X.AnyPropertyType)
        if not clients_prop:
            d.close()
            return []

        lowered_patterns = [p.lower() for p in excluded_apps if p.strip()]
        rects: list[tuple[int, int, int, int]] = []

        for win_id in clients_prop.value:
            try:
                win = d.create_resource_object("window", win_id)
                attrs = win.get_attributes()
                if attrs.map_state != X.IsViewable:
                    continue

                title = ""
                wm_name = win.get_full_property(net_wm_name, 0)
                if wm_name and wm_name.value:
                    raw_val = wm_name.value
                    title = raw_val.decode("utf-8", errors="replace") if isinstance(raw_val, bytes) else str(raw_val)
                if not title:
                    title = win.get_wm_name() or ""
                wm_class = " ".join(win.get_wm_class() or ()).lower()
                haystack = f"{title.lower()} {wm_class}"

                # Never redact Yoo's own notch overlay
                if "yoo — dynamic notch" in haystack or "yoo-notch-ui" in haystack:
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

        d.close()
        return rects
    except Exception:
        return []


class ScreenStream:
    """Captures monitor frames, redacts private/excluded windows, and tracks changed frames."""

    def __init__(self, change_threshold: float = 1.8) -> None:
        self.change_threshold = change_threshold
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
        )
        self._last_frame = frame
        return frame


screen_stream = ScreenStream()
