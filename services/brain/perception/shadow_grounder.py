"""Phase 2: Background Shadow Grounder.

Moves UI grounding completely off the model-to-click critical path:
1. Diff-gated capture loop (5-10 FPS, 160x90 grayscale L1 diff).
   Uses mss on X11/Windows and a PipeWire DMA-BUF adapter hook on Wayland
   with graceful fallback, preserving dual-monitor offsets and DPI scaling.
2. Accessibility-first hybrid targeting:
   - AT-SPI2 on Linux GNOME (via yoo_brain.a11y when available)
   - UI Automation (UIA) hook on Windows
   - FP16/TensorRT OmniParser v2 (via vision.omniparser or injected callback)
     STRICTLY on dirty frames inside opaque apps, guarded by a VRAM lock/throttle
     targeting < 8 GB GPU memory so it never competes uncontrolled with Ollama.
3. Thread-safe Set-of-Mark (SoM) ring buffer with O(1) lookup by som_id or
   normalized label, optional SoM overlay rendering, and snapshot delta diff.
"""

from __future__ import annotations

import asyncio
import difflib
import io
import logging
import os
import platform
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

logger = logging.getLogger("yoo.perception.shadow_grounder")

# ---------------------------------------------------------------------------
# Optional fast-path & existing repo helper imports (all graceful)
# ---------------------------------------------------------------------------

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:
    _np = None

try:
    from PIL import Image as _PILImage  # type: ignore[import-not-found]
    from PIL import ImageDraw as _PILImageDraw  # type: ignore[import-not-found]
except Exception:
    _PILImage = None
    _PILImageDraw = None

try:
    import mss as _mss  # type: ignore[import-not-found]
except Exception:
    _mss = None

try:
    from yoo_brain import telemetry as _telemetry  # type: ignore[import-not-found]
except Exception:
    _telemetry = None

try:
    from yoo_brain.dpi import CaptureRect as _CaptureRect  # type: ignore[import-not-found]
    from yoo_brain.dpi import local_box_to_global as _local_box_to_global  # type: ignore[import-not-found]
except Exception:
    _CaptureRect = None
    _local_box_to_global = None

try:
    from yoo_brain.targets import target_manager as _target_manager  # type: ignore[import-not-found]
except Exception:
    _target_manager = None

try:
    from yoo_brain.screen import get_active_window_info as _get_active_window_info  # type: ignore[import-not-found]
except Exception:
    _get_active_window_info = None

try:
    from yoo_brain.a11y import a11y_engine as _a11y_engine  # type: ignore[import-not-found]
except Exception:
    _a11y_engine = None

try:
    from vision.omniparser import omniparser_v2 as _omniparser_v2  # type: ignore[import-not-found]
except Exception:
    _omniparser_v2 = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DIFF_WIDTH = 160
DEFAULT_DIFF_HEIGHT = 90
DEFAULT_DIFF_THRESHOLD = 2.0  # Mean L1 pixel diff (0..255 scale)
DEFAULT_VRAM_CEILING_MB = 7900  # Keep OmniParser + Ollama under 8 GB budget

OPAQUE_APP_TOKENS: tuple[str, ...] = (
    "chrome",
    "chromium",
    "google-chrome",
    "brave",
    "firefox",
    "edge",
    "msedge",
    "opera",
    "vivaldi",
    "arc",
    "electron",
    "code",
    "vscode",
    "cursor",
    "windsurf",
    "discord",
    "slack",
    "spotify",
    "notion",
    "obsidian",
    "figma",
    "blender",
    "gimp",
    "inkscape",
    "canvas",
    "webgl",
    "unity",
    "godot",
    "unreal",
    "steam",
)


def _record_telemetry(stage: str, duration_ms: float, meta: dict[str, Any] | None = None) -> None:
    """Record a stage timing in yoo_brain.telemetry if available."""
    if _telemetry is None:
        return
    try:
        fn = getattr(_telemetry, "record_stage", None)
        if callable(fn):
            fn(stage, duration_ms, meta)
    except Exception:
        pass


def _normalize_label(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaptureRectLike:
    """Minimal capture rectangle compatible with yoo_brain.dpi.CaptureRect."""

    target_id: str = "display:1"
    kind: str = "display"
    label: str = "Display 1"
    left: int = 0
    top: int = 0
    width: int = 1920
    height: int = 1080
    scale_x: float = 1.0
    scale_y: float = 1.0
    dpi_scale: float = 1.0


@dataclass(frozen=True)
class SoMElement:
    """Single Set-of-Mark UI element with global OS coordinates."""

    som_id: int
    x: int
    y: int
    bbox: dict[str, int]
    role: str
    label: str
    is_password: bool = False
    source: str = "a11y"

    def to_dict(self) -> dict[str, Any]:
        return {
            "som_id": self.som_id,
            "x": self.x,
            "y": self.y,
            "bbox": dict(self.bbox),
            "role": self.role,
            "label": self.label,
            "is_password": self.is_password,
            "source": self.source,
        }


@dataclass(frozen=True)
class SoMSnapshot:
    """Immutable point-in-time snapshot of grounded UI elements."""

    frame_id: int
    timestamp_ms: int
    elements: tuple[SoMElement, ...]
    window_title: str = ""
    app_name: str = ""
    width: int = 0
    height: int = 0
    dpi_scale: float = 1.0
    offset_x: int = 0
    offset_y: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "timestamp_ms": self.timestamp_ms,
            "window_title": self.window_title,
            "app_name": self.app_name,
            "width": self.width,
            "height": self.height,
            "dpi_scale": self.dpi_scale,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "elements": [e.to_dict() for e in self.elements],
        }


@dataclass
class CapturedFrame:
    """Single captured frame with DPI metadata and L1 diff result."""

    frame_id: int
    timestamp_ms: int
    width: int
    height: int
    offset_x: int
    offset_y: int
    dpi_scale: float
    scale_x: float
    scale_y: float
    window_title: str
    app_name: str
    diff_score: float
    is_dirty: bool
    image_bytes: bytes | None = None
    raw_gray_thumb: Any = None
    capture_rect: Any = None


# ---------------------------------------------------------------------------
# Coordinate / DPI Transform Helpers
# ---------------------------------------------------------------------------


def local_to_global_coords(
    local_x: float,
    local_y: float,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
    dpi_scale: float = 1.0,
    scale_x: float | None = None,
    scale_y: float | None = None,
) -> tuple[int, int]:
    """Map local image pixel coordinates to global OS coordinates with DPI/offset."""
    sx = (scale_x if scale_x is not None else dpi_scale) or 1.0
    sy = (scale_y if scale_y is not None else dpi_scale) or 1.0
    gx = int(offset_x) + round(float(local_x) / sx)
    gy = int(offset_y) + round(float(local_y) / sy)
    return gx, gy


def global_to_local_coords(
    global_x: float,
    global_y: float,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
    dpi_scale: float = 1.0,
    scale_x: float | None = None,
    scale_y: float | None = None,
) -> tuple[int, int]:
    """Inverse transform from global OS coordinates back to local capture image pixels."""
    sx = (scale_x if scale_x is not None else dpi_scale) or 1.0
    sy = (scale_y if scale_y is not None else dpi_scale) or 1.0
    lx = round((float(global_x) - int(offset_x)) * sx)
    ly = round((float(global_y) - int(offset_y)) * sy)
    return lx, ly


def _resolve_capture_rect(target_id: str | None = None) -> Any:
    """Resolve current CaptureRect using yoo_brain.targets when available."""
    if _target_manager is not None:
        try:
            return _target_manager.get_capture_rect(target_id)
        except Exception:
            pass
    return CaptureRectLike(target_id=target_id or "display:1")


def _rect_fields(rect: Any) -> tuple[int, int, int, int, float, float, float, str]:
    left = int(getattr(rect, "left", 0))
    top = int(getattr(rect, "top", 0))
    width = max(1, int(getattr(rect, "width", 1920)))
    height = max(1, int(getattr(rect, "height", 1080)))
    scale_x = float(getattr(rect, "scale_x", 1.0) or 1.0)
    scale_y = float(getattr(rect, "scale_y", 1.0) or 1.0)
    dpi_scale = float(getattr(rect, "dpi_scale", 1.0) or 1.0)
    label = str(getattr(rect, "label", "") or "")
    return left, top, width, height, scale_x, scale_y, dpi_scale, label


def _bbox_from_local_xyxy(
    box_xyxy: Sequence[float],
    rect: Any,
) -> tuple[int, int, dict[str, int]]:
    if _local_box_to_global is not None and _CaptureRect is not None and isinstance(rect, _CaptureRect):
        return _local_box_to_global(box_xyxy, rect)
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    left, top, _, _, sx, sy, dpi, _ = _rect_fields(rect)
    use_sx = sx if sx > 0 else dpi
    use_sy = sy if sy > 0 else dpi
    gx, gy = local_to_global_coords((x1 + x2) / 2.0, (y1 + y2) / 2.0, offset_x=left, offset_y=top, scale_x=use_sx, scale_y=use_sy)
    gl, gt = local_to_global_coords(x1, y1, offset_x=left, offset_y=top, scale_x=use_sx, scale_y=use_sy)
    gr, gb = local_to_global_coords(x2, y2, offset_x=left, offset_y=top, scale_x=use_sx, scale_y=use_sy)
    return gx, gy, {
        "left": gl,
        "top": gt,
        "width": max(1, gr - gl),
        "height": max(1, gb - gt),
    }


# ---------------------------------------------------------------------------
# Diff-Gating (160x90 Grayscale L1 Pixel Diff)
# ---------------------------------------------------------------------------


def downsample_grayscale_160x90(
    frame: Any,
    width: int = DEFAULT_DIFF_WIDTH,
    height: int = DEFAULT_DIFF_HEIGHT,
) -> Any:
    """Downsample a frame to 160x90 grayscale (numpy uint8 array or list/bytes).

    Accepts:
    - numpy ndarray (H, W) or (H, W, C)
    - PIL Image
    - encoded image bytes (PNG/JPEG)
    - raw 2D Python list of ints
    """
    if _np is not None:
        if isinstance(frame, _np.ndarray):
            arr = frame
            h, w = arr.shape[:2]
            if h != height or w != width:
                # Sample the spatial grid BEFORE luminance conversion for ~10x faster 1-2ms diff gating
                ys = _np.linspace(0, max(0, h - 1), height).astype(_np.intp)
                xs = _np.linspace(0, max(0, w - 1), width).astype(_np.intp)
                small = arr[ys][:, xs]
            else:
                small = arr
            if small.ndim == 3:
                return (
                    (
                        77 * small[..., 0].astype(_np.uint16)
                        + 150 * small[..., 1].astype(_np.uint16)
                        + 29 * small[..., 2].astype(_np.uint16)
                    )
                    >> 8
                ).astype(_np.uint8)
            return small.astype(_np.uint8, copy=False)

        if _PILImage is not None and isinstance(frame, _PILImage.Image):
            small = frame.convert("L").resize((width, height), _PILImage.Resampling.BILINEAR)
            return _np.asarray(small, dtype=_np.uint8)

        if isinstance(frame, (bytes, bytearray)) and _PILImage is not None:
            img = _PILImage.open(io.BytesIO(frame)).convert("L").resize((width, height), _PILImage.Resampling.BILINEAR)
            return _np.asarray(img, dtype=_np.uint8)

        # Fallback: try converting sequence to numpy array
        arr = _np.asarray(frame)
        if arr.ndim >= 2:
            return downsample_grayscale_160x90(arr, width=width, height=height)

    # Pure PIL fallback (no numpy)
    if _PILImage is not None:
        if isinstance(frame, _PILImage.Image):
            return frame.convert("L").resize((width, height), _PILImage.Resampling.BILINEAR).tobytes()
        if isinstance(frame, (bytes, bytearray)):
            img = _PILImage.open(io.BytesIO(frame)).convert("L").resize((width, height), _PILImage.Resampling.BILINEAR)
            return img.tobytes()

    # Pure Python fallback for 2D lists / flat byte sequences
    if isinstance(frame, (bytes, bytearray)):
        return bytes(frame[: width * height])
    if isinstance(frame, Sequence) and frame and isinstance(frame[0], Sequence):
        h = len(frame)
        w = len(frame[0])
        out = bytearray(width * height)
        for ty in range(height):
            sy = min(h - 1, int(ty * h / height))
            row = frame[sy]
            base = ty * width
            for tx in range(width):
                sx = min(w - 1, int(tx * w / width))
                px = row[sx]
                if isinstance(px, Sequence):
                    lum = int(0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2])
                else:
                    lum = int(px)
                out[base + tx] = max(0, min(255, lum))
        return bytes(out)

    raise TypeError(f"Unsupported frame type for downsampling: {type(frame)!r}")


def compute_frame_l1_diff(prev_thumb: Any | None, curr_thumb: Any) -> float:
    """Compute mean L1 pixel difference (0.0..255.0) between two 160x90 grayscale thumbs."""
    if prev_thumb is None:
        return 255.0
    if _np is not None and isinstance(prev_thumb, _np.ndarray) and isinstance(curr_thumb, _np.ndarray):
        if prev_thumb.shape != curr_thumb.shape:
            return 255.0
        return float(_np.mean(_np.abs(curr_thumb.astype(_np.int16) - prev_thumb.astype(_np.int16))))
    if isinstance(prev_thumb, (bytes, bytearray)) and isinstance(curr_thumb, (bytes, bytearray)):
        if len(prev_thumb) != len(curr_thumb) or not curr_thumb:
            return 255.0
        return sum(abs(a - b) for a, b in zip(prev_thumb, curr_thumb)) / float(len(curr_thumb))
    return 255.0


# ---------------------------------------------------------------------------
# Opaque-App Detection & VRAM Throttle
# ---------------------------------------------------------------------------


def is_opaque_app(
    app_name: str = "",
    window_title: str = "",
    extra_tokens: Sequence[str] = (),
) -> bool:
    """Return True when the app is likely opaque to OS accessibility trees (browsers, Electron, canvas)."""
    haystack = f"{app_name} {window_title}".lower()
    if not haystack.strip():
        return False
    tokens = OPAQUE_APP_TOKENS if not extra_tokens else (*OPAQUE_APP_TOKENS, *[t.lower() for t in extra_tokens])
    return any(tok in haystack for tok in tokens)


def query_gpu_vram_used_mb() -> int | None:
    """Query current GPU VRAM usage in MB via nvidia-smi if present; return None if unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            capture_output=True,
            timeout=1.0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0].strip()
        return int(float(first_line))
    except Exception:
        return None


def query_gpu_vram_total_mb() -> int | None:
    """Query total GPU VRAM in MB via nvidia-smi if present; return None if unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            capture_output=True,
            timeout=1.0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0].strip()
        return int(float(first_line))
    except Exception:
        return None


def _resolve_default_vram_ceiling_mb(total_probe_fn: Callable[[], int | None] | None = None) -> int:
    """Cap default VRAM ceiling to min(DEFAULT_VRAM_CEILING_MB, total_mb - 512) when GPU total is known."""
    probe = total_probe_fn or query_gpu_vram_total_mb
    total_mb = probe()
    if total_mb is None or total_mb <= 0:
        return DEFAULT_VRAM_CEILING_MB
    return min(DEFAULT_VRAM_CEILING_MB, max(0, int(total_mb) - 512))


class VRAMThrottle:
    """Locks and throttles OmniParser v2 calls so VRAM stays under budget alongside Ollama."""

    def __init__(
        self,
        cooldown_s: float = 0.8,
        vram_ceiling_mb: int | None = None,
        vram_probe_fn: Callable[[], int | None] | None = None,
        vram_total_probe_fn: Callable[[], int | None] | None = None,
    ) -> None:
        self.cooldown_s = max(0.0, float(cooldown_s))
        if vram_ceiling_mb is None:
            self.vram_ceiling_mb = _resolve_default_vram_ceiling_mb(vram_total_probe_fn)
        else:
            self.vram_ceiling_mb = int(vram_ceiling_mb)
        self._vram_probe_fn = vram_probe_fn or query_gpu_vram_used_mb
        self._vram_total_probe_fn = vram_total_probe_fn or query_gpu_vram_total_mb
        self._evict_callbacks: list[Callable[[], Any]] = []
        self._lock = threading.Lock()
        self._last_run_monotonic = 0.0
        self.total_allowed = 0
        self.total_throttled = 0
        self.total_evictions = 0

    def register_evict_callback(self, cb: Callable[[], Any]) -> None:
        """Register a callback invoked to free VRAM (e.g. unload OmniParser) when budget is tight."""
        if cb not in self._evict_callbacks:
            self._evict_callbacks.append(cb)

    def unregister_evict_callback(self, cb: Callable[[], Any]) -> None:
        try:
            self._evict_callbacks.remove(cb)
        except ValueError:
            pass

    def evict_if_needed(self, required_mb: int = 0) -> bool:
        """Evict registered GPU occupants if current used + required_mb reaches the VRAM ceiling."""
        used_mb = self._vram_probe_fn()
        if used_mb is None:
            return False
        if used_mb + max(0, int(required_mb)) < self.vram_ceiling_mb:
            return False
        evicted_any = False
        for cb in list(self._evict_callbacks):
            try:
                cb()
                evicted_any = True
            except Exception as exc:
                logger.debug("VRAM evict callback failed: %s", exc)
        if evicted_any:
            self.total_evictions += 1
        return evicted_any

    def recommended_ollama_model(
        self,
        preferred: str = "qwen3.5:9b",
        fallback: str = "gemma4:e4b",
        preferred_mb: int = 5200,
    ) -> str:
        """Return preferred Ollama model if VRAM headroom allows, else evict or fall back to gemma4:e4b."""
        used_mb = self._vram_probe_fn()
        if used_mb is None:
            # Without GPU probe data, check total ceiling conservatively
            return preferred if self.vram_ceiling_mb >= preferred_mb else fallback
        headroom_mb = self.vram_ceiling_mb - used_mb
        if headroom_mb >= preferred_mb:
            return preferred
        # Try freeing OmniParser/idle GPU memory before downsizing the model
        if self.evict_if_needed(preferred_mb):
            re_used_mb = self._vram_probe_fn()
            if re_used_mb is not None and (self.vram_ceiling_mb - re_used_mb) >= preferred_mb:
                return preferred
        return fallback

    def try_acquire(self, *, force: bool = False) -> tuple[bool, str]:
        """Attempt to acquire the VRAM gate. Returns (allowed, reason)."""
        if not self._lock.acquire(blocking=False):
            self.total_throttled += 1
            return False, "vram_lock_busy"
        now = time.monotonic()
        if not force and self._last_run_monotonic > 0.0 and (now - self._last_run_monotonic) < self.cooldown_s:
            self._lock.release()
            self.total_throttled += 1
            return False, "cooldown_active"
        used_mb = self._vram_probe_fn()
        if used_mb is not None and used_mb >= self.vram_ceiling_mb:
            self._lock.release()
            self.total_throttled += 1
            return False, f"vram_ceiling_exceeded:{used_mb}mb>={self.vram_ceiling_mb}mb"
        self._last_run_monotonic = now
        self.total_allowed += 1
        return True, "ok"

    def release(self) -> None:
        try:
            self._lock.release()
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# Capture Backends (mss on X11/Windows + PipeWire DMA-BUF hook on Wayland)
# ---------------------------------------------------------------------------


class PipeWireCaptureAdapter:
    """Adapter/hook for Wayland PipeWire DMA-BUF frame capture with clean fallback."""

    def __init__(self, frame_hook: Callable[[Any], tuple[Any, bytes | None]] | None = None) -> None:
        self._frame_hook = frame_hook

    @staticmethod
    def is_wayland() -> bool:
        session = os.environ.get("XDG_SESSION_TYPE", "").lower()
        return session == "wayland" or bool(os.environ.get("WAYLAND_DISPLAY"))

    def is_available(self) -> bool:
        return self._frame_hook is not None

    def grab(self, rect: Any) -> tuple[Any, bytes | None]:
        if self._frame_hook is None:
            raise RuntimeError("PipeWire DMA-BUF hook not configured")
        return self._frame_hook(rect)


def _grab_with_mss(rect: Any) -> tuple[Any, bytes | None]:
    """Grab scoped CaptureRect with mss and return (raw_image, jpeg_bytes)."""
    if _mss is None:
        raise RuntimeError("mss is not installed")
    left, top, width, height, _, _, _, _ = _rect_fields(rect)
    grab_box = {"left": left, "top": top, "width": width, "height": height}
    with _mss.MSS() as sct:
        raw = sct.grab(grab_box)
    if _np is not None:
        # mss returns BGRA bytes
        arr = _np.frombuffer(raw.bgra, dtype=_np.uint8).reshape((raw.height, raw.width, 4))
        rgb = arr[..., [2, 1, 0]]
        jpeg_bytes: bytes | None = None
        if _PILImage is not None:
            buf = io.BytesIO()
            _PILImage.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=75)
            jpeg_bytes = buf.getvalue()
        return rgb, jpeg_bytes
    if _PILImage is not None:
        img = _PILImage.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return img, buf.getvalue()
    return raw.bgra, None


# ---------------------------------------------------------------------------
# Thread-Safe Set-of-Mark (SoM) Ring Buffer
# ---------------------------------------------------------------------------


class SoMRingBuffer:
    """Bounded, thread-safe ring buffer of SoMSnapshots with O(1) lookup."""

    def __init__(self, maxlen: int = 32) -> None:
        self._maxlen = max(1, int(maxlen))
        self._lock = threading.RLock()
        self._ring: deque[SoMSnapshot] = deque(maxlen=self._maxlen)
        self._by_frame_id: dict[int, SoMSnapshot] = {}
        self._latest: SoMSnapshot | None = None
        self._latest_by_id: dict[int, SoMElement] = {}
        self._latest_by_label: dict[str, SoMElement] = {}
        self._next_frame_id = 1

    def push_snapshot(
        self,
        elements: Sequence[SoMElement],
        *,
        frame_id: int | None = None,
        timestamp_ms: int | None = None,
        window_title: str = "",
        app_name: str = "",
        width: int = 0,
        height: int = 0,
        dpi_scale: float = 1.0,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> SoMSnapshot:
        with self._lock:
            fid = int(frame_id) if frame_id is not None else self._next_frame_id
            if fid >= self._next_frame_id:
                self._next_frame_id = fid + 1
            ts = int(timestamp_ms) if timestamp_ms is not None else int(time.time() * 1000)
            snap = SoMSnapshot(
                frame_id=fid,
                timestamp_ms=ts,
                elements=tuple(elements),
                window_title=window_title,
                app_name=app_name,
                width=int(width),
                height=int(height),
                dpi_scale=float(dpi_scale or 1.0),
                offset_x=int(offset_x),
                offset_y=int(offset_y),
            )
            if len(self._ring) == self._maxlen:
                evicted = self._ring.popleft()
                self._by_frame_id.pop(evicted.frame_id, None)
            self._ring.append(snap)
            self._by_frame_id[snap.frame_id] = snap
            self._latest = snap

            by_id: dict[int, SoMElement] = {}
            by_label: dict[str, SoMElement] = {}
            for el in snap.elements:
                by_id[el.som_id] = el
                norm = _normalize_label(el.label)
                if norm and norm not in by_label:
                    by_label[norm] = el
            self._latest_by_id = by_id
            self._latest_by_label = by_label
            return snap

    def lookup(self, query: int | str) -> SoMElement | None:
        """O(1) lookup by som_id (int or numeric string) or normalized label, with fuzzy fallback."""
        with self._lock:
            if self._latest is None:
                return None
            # 1. Exact int som_id -> O(1)
            if isinstance(query, int) and not isinstance(query, bool):
                return self._latest_by_id.get(query)
            q_raw = str(query).strip()
            if not q_raw:
                return None
            if q_raw.isdigit():
                hit = self._latest_by_id.get(int(q_raw))
                if hit is not None:
                    return hit
            # 2. Exact normalized label -> O(1)
            q_norm = _normalize_label(q_raw)
            exact = self._latest_by_label.get(q_norm)
            if exact is not None:
                return exact
            # 3. Lightweight substring / fuzzy fallback
            for norm_label, el in self._latest_by_label.items():
                if q_norm in norm_label:
                    return el
            if self._latest_by_label:
                matches = difflib.get_close_matches(q_norm, list(self._latest_by_label.keys()), n=1, cutoff=0.6)
                if matches:
                    return self._latest_by_label[matches[0]]
            return None

    def get_snapshot(self, frame_id: int | None = None) -> SoMSnapshot | None:
        with self._lock:
            if frame_id is None:
                return self._latest
            return self._by_frame_id.get(int(frame_id))

    def get_recent_snapshots(self, n: int = 2) -> list[SoMSnapshot]:
        with self._lock:
            if n <= 0:
                return []
            return list(self._ring)[-n:]

    def clear(self) -> None:
        with self._lock:
            self._ring.clear()
            self._by_frame_id.clear()
            self._latest = None
            self._latest_by_id.clear()
            self._latest_by_label.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._ring)


# ---------------------------------------------------------------------------
# Overlay Rendering & Snapshot Delta Diff
# ---------------------------------------------------------------------------


def render_som_overlay(image_bytes: bytes, snapshot: SoMSnapshot | None = None) -> bytes:
    """Draw compact Set-of-Mark numeric badges onto image_bytes (graceful fallback if PIL missing)."""
    if not image_bytes or snapshot is None or not snapshot.elements or _PILImage is None or _PILImageDraw is None:
        return image_bytes
    try:
        img = _PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
        draw = _PILImageDraw.Draw(img)
        sx = (img.width / float(max(1, snapshot.width))) if snapshot.width > 0 else 1.0
        sy = (img.height / float(max(1, snapshot.height))) if snapshot.height > 0 else 1.0
        for el in snapshot.elements[:60]:
            b = el.bbox
            lx = round((b.get("left", el.x) - snapshot.offset_x) * sx)
            ly = round((b.get("top", el.y) - snapshot.offset_y) * sy)
            bw = max(8, round(b.get("width", 16) * sx))
            bh = max(8, round(b.get("height", 16) * sy))
            lx = max(0, min(img.width - 1, lx))
            ly = max(0, min(img.height - 1, ly))
            rx = max(lx + 1, min(img.width - 1, lx + bw))
            ry = max(ly + 1, min(img.height - 1, ly + bh))
            color = (220, 60, 60) if el.is_password else (255, 255, 255)
            draw.rectangle([lx, ly, rx, ry], outline=color, width=1)
            tag = str(el.som_id)
            tw = 6 * len(tag) + 6
            th = 13
            ty1 = max(0, ly - th)
            draw.rectangle([lx, ty1, min(img.width - 1, lx + tw), ty1 + th], fill=(16, 16, 18))
            draw.text((lx + 3, ty1 + 1), tag, fill=color)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=78)
        return out.getvalue()
    except Exception:
        return image_bytes


def diff_snapshots(prev: SoMSnapshot | None, curr: SoMSnapshot | None) -> str:
    """Return a compact text delta summarizing added/removed/changed SoM elements."""
    if curr is None:
        return ""
    if prev is None:
        lines = [f'+ [{el.som_id}] {el.role} "{el.label}"' for el in curr.elements[:40]]
        return "\n".join(lines)

    prev_map = {el.som_id: el for el in prev.elements}
    curr_map = {el.som_id: el for el in curr.elements}
    lines: list[str] = []

    for el in curr.elements:
        old = prev_map.get(el.som_id)
        if old is None:
            lines.append(f'+ [{el.som_id}] {el.role} "{el.label}"')
        elif old.label != el.label or old.role != el.role:
            lines.append(f'~ [{el.som_id}] {el.role} "{old.label}" -> "{el.label}"')

    for old in prev.elements:
        if old.som_id not in curr_map:
            lines.append(f'- [{old.som_id}] {old.role} "{old.label}"')

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Accessibility & OmniParser Hooks
# ---------------------------------------------------------------------------


def _default_a11y_query(app_name: str, window_title: str, max_nodes: int = 250) -> list[SoMElement]:
    """Query AT-SPI2 on Linux GNOME (in-process or system-python bridge) or Windows UIA hook."""
    sys_name = platform.system().lower()
    if sys_name == "linux" and _a11y_engine is not None and _a11y_engine.is_available():
        snap_fn = getattr(_a11y_engine, "snapshot_elements", None)
        if callable(snap_fn):
            try:
                raw_items = snap_fn(app_name, max_nodes=max_nodes) or []
                return [
                    SoMElement(
                        som_id=int(item.get("som_id", idx + 1)),
                        x=int(item.get("x", 0)),
                        y=int(item.get("y", 0)),
                        bbox=dict(item.get("bbox") or {}),
                        role=str(item.get("role") or "control"),
                        label=str(item.get("name") or item.get("label") or ""),
                        is_password=bool(item.get("is_password", False)),
                        source=str(item.get("backend") or "at-spi2"),
                    )
                    for idx, item in enumerate(raw_items)
                ]
            except Exception:
                return []
        atspi = getattr(_a11y_engine, "_atspi", None)
        if atspi is None:
            return []
        elements: list[SoMElement] = []
        som_id = 1
        try:
            desktop = atspi.get_desktop(0)
            app_count = desktop.get_child_count()
            visited = 0
            target_app = _normalize_label(app_name)
            for idx in range(app_count):
                app = desktop.get_child_at_index(idx)
                if app is None:
                    continue
                cur_app = (app.get_name() or "").strip()
                if "yoo" in cur_app.lower():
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
                                rect = comp.get_extents(atspi.CoordType.SCREEN)
                                if rect.width > 0 and rect.height > 0:
                                    is_pw = "password" in role.lower()
                                    elements.append(
                                        SoMElement(
                                            som_id=som_id,
                                            x=int(rect.x + rect.width // 2),
                                            y=int(rect.y + rect.height // 2),
                                            bbox={
                                                "left": int(rect.x),
                                                "top": int(rect.y),
                                                "width": int(rect.width),
                                                "height": int(rect.height),
                                            },
                                            role=role,
                                            label=name,
                                            is_password=is_pw,
                                            source="at-spi2",
                                        )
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
            return elements
        return elements

    if sys_name == "windows":
        # Hook for Windows UI Automation (UIA) via uiautomation/comtypes if installed.
        try:
            import uiautomation as auto  # type: ignore[import-not-found]

            win = auto.GetForegroundControl()
            if win is None:
                return []
            elements = []
            som_id = 1
            for ctrl, _depth in auto.WalkControl(win, maxDepth=4):
                if som_id > max_nodes:
                    break
                r = ctrl.BoundingRectangle
                if r.width() <= 0 or r.height() <= 0:
                    continue
                name = (ctrl.Name or "").strip()
                role = (ctrl.ControlTypeName or "control").strip()
                is_pw = bool(getattr(ctrl, "IsPassword", False))
                if not name and not is_pw:
                    continue
                elements.append(
                    SoMElement(
                        som_id=som_id,
                        x=int((r.left + r.right) // 2),
                        y=int((r.top + r.bottom) // 2),
                        bbox={
                            "left": int(r.left),
                            "top": int(r.top),
                            "width": int(r.width()),
                            "height": int(r.height()),
                        },
                        role=role,
                        label=name,
                        is_password=is_pw,
                        source="uia",
                    )
                )
                som_id += 1
            return elements
        except Exception:
            return []

    return []


class ParserCallback(Protocol):
    def __call__(self, image_bytes: bytes, rect: Any) -> list[SoMElement]: ...


# ---------------------------------------------------------------------------
# Background Shadow Grounder
# ---------------------------------------------------------------------------


class ShadowGrounder:
    """Diff-gated background capture & accessibility-first SoM grounding engine."""

    def __init__(
        self,
        *,
        target_fps: float = 6.0,
        diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
        ring_size: int = 32,
        vram_throttle: VRAMThrottle | None = None,
        a11y_fn: Callable[[str, str], list[SoMElement]] | None = None,
        omniparser_fn: Callable[[bytes, Any], list[SoMElement]] | None = None,
        capture_fn: Callable[[Any], tuple[Any, bytes | None]] | None = None,
        pipewire_adapter: PipeWireCaptureAdapter | None = None,
        on_dirty_frame: Callable[[CapturedFrame], None] | None = None,
        som_overlay_enabled: bool = False,
        extra_opaque_tokens: Sequence[str] = (),
    ) -> None:
        self.target_fps = max(1.0, min(15.0, float(target_fps)))
        self.diff_threshold = max(0.0, float(diff_threshold))
        self.ring = SoMRingBuffer(maxlen=ring_size)
        self.vram_throttle = vram_throttle or VRAMThrottle()
        self._a11y_fn = a11y_fn or (lambda app, title: _default_a11y_query(app, title))
        self._omniparser_fn = omniparser_fn
        self._capture_fn = capture_fn
        self._pipewire = pipewire_adapter or PipeWireCaptureAdapter()
        self._on_dirty_frame = on_dirty_frame
        self.som_overlay_enabled = bool(som_overlay_enabled)
        self._extra_opaque_tokens = tuple(extra_opaque_tokens)

        self._prev_thumb: Any = None
        self._frame_seq = 0
        self._settle_event = threading.Event()
        self._settle_lock = threading.Lock()
        self._latest_dirty_frame_id = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_encoder_push_monotonic = 0.0

        # Counters for observability / verification
        self.frames_seen = 0
        self.frames_dirty = 0
        self.frames_dropped = 0
        self.a11y_calls = 0
        self.omniparser_calls = 0
        self.omniparser_skipped_native = 0
        self.omniparser_skipped_clean = 0
        self.omniparser_skipped_vram = 0

    # --- Public SoM Ring Buffer API ---

    def lookup(self, query: int | str) -> SoMElement | None:
        return self.ring.lookup(query)

    def get_snapshot(self, frame_id: int | None = None) -> SoMSnapshot | None:
        return self.ring.get_snapshot(frame_id)

    def get_recent_snapshots(self, n: int = 2) -> list[SoMSnapshot]:
        return self.ring.get_recent_snapshots(n)

    def push_snapshot(
        self,
        elements: Sequence[SoMElement],
        **kwargs: Any,
    ) -> SoMSnapshot:
        return self.ring.push_snapshot(elements, **kwargs)

    # --- Frame Processing & Diff Gating ---

    def process_frame(
        self,
        raw_frame: Any,
        *,
        image_bytes: bytes | None = None,
        window_title: str = "",
        app_name: str = "",
        rect: Any = None,
        force_dirty: bool = False,
        run_grounding: bool = True,
    ) -> CapturedFrame:
        """Downsample frame to 160x90 grayscale, L1 diff-gate, and optionally ground dirty frames."""
        t0 = time.perf_counter()
        thumb = downsample_grayscale_160x90(raw_frame)
        diff_score = compute_frame_l1_diff(self._prev_thumb, thumb)
        is_dirty = force_dirty or self._prev_thumb is None or diff_score >= self.diff_threshold
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _record_telemetry("capture_diff_ms", elapsed_ms, {"dirty": is_dirty, "diff": round(diff_score, 3)})

        self._frame_seq += 1
        self.frames_seen += 1

        resolved_rect = rect if rect is not None else CaptureRectLike()
        left, top, width, height, sx, sy, dpi_scale, _ = _rect_fields(resolved_rect)

        if is_dirty:
            self._prev_thumb = thumb
            self.frames_dirty += 1
            with self._settle_lock:
                self._latest_dirty_frame_id = self._frame_seq
                self._settle_event.set()
        else:
            self.frames_dropped += 1

        captured = CapturedFrame(
            frame_id=self._frame_seq,
            timestamp_ms=int(time.time() * 1000),
            width=width,
            height=height,
            offset_x=left,
            offset_y=top,
            dpi_scale=dpi_scale,
            scale_x=sx,
            scale_y=sy,
            window_title=window_title,
            app_name=app_name,
            diff_score=round(diff_score, 4),
            is_dirty=is_dirty,
            image_bytes=image_bytes if is_dirty else None,
            raw_gray_thumb=thumb,
            capture_rect=resolved_rect,
        )

        if not is_dirty:
            if run_grounding:
                self.omniparser_skipped_clean += 1
            return captured

        if run_grounding:
            self._ground_dirty_frame(captured)

        if self._on_dirty_frame is not None:
            now_mono = time.monotonic()
            # Cap outbound video encoder push at <= 1 FPS
            if self._last_encoder_push_monotonic == 0.0 or (now_mono - self._last_encoder_push_monotonic) >= 1.0:
                self._last_encoder_push_monotonic = now_mono
                if self.som_overlay_enabled and captured.image_bytes:
                    snap = self.ring.get_snapshot()
                    captured.image_bytes = render_som_overlay(captured.image_bytes, snap)
                try:
                    self._on_dirty_frame(captured)
                except Exception as exc:
                    logger.debug("on_dirty_frame callback failed: %s", exc)

        return captured

    def _run_omniparser(self, image_bytes: bytes, rect: Any) -> list[SoMElement]:
        """Run injected OmniParser callback or existing vision.omniparser singleton."""
        if self._omniparser_fn is not None:
            raw = self._omniparser_fn(image_bytes, rect)
            if asyncio.iscoroutine(raw):
                raw.close()
                logger.debug("Skipped coroutine returned by sync omniparser_fn inside _run_omniparser")
                return []
            return list(raw)
        if _omniparser_v2 is None or not _omniparser_v2.is_ready():
            return []
        coro = None
        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None and loop.is_running():
                # Avoid blocking a running event loop from a sync call (don't even instantiate coro)
                return []
            coro = _omniparser_v2.parse_image_bytes(image_bytes, rect)
            res = asyncio.run(coro)
            coro = None
            out: list[SoMElement] = []
            for el in res.elements_map.values():
                gx, gy, gbbox = _bbox_from_local_xyxy(el.bbox, rect)
                out.append(
                    SoMElement(
                        som_id=int(el.id),
                        x=gx,
                        y=gy,
                        bbox=gbbox,
                        role=str(el.type or "icon"),
                        label=str(el.ocr_text or el.icon_description or el.label or ""),
                        is_password=False,
                        source="omniparser_v2",
                    )
                )
            return out
        except Exception as exc:
            if coro is not None:
                coro.close()
            logger.debug("OmniParser invocation failed: %s", exc)
            return []

    def _ground_dirty_frame(self, frame: CapturedFrame) -> SoMSnapshot:
        """Accessibility-first grounding; trigger OmniParser STRICTLY on dirty opaque apps."""
        elements: list[SoMElement] = []

        # 1. Native Accessibility tree first (<10 ms, 0 VRAM)
        self.a11y_calls += 1
        try:
            a11y_els = self._a11y_fn(frame.app_name, frame.window_title) or []
            elements.extend(a11y_els)
        except Exception as exc:
            logger.debug("a11y query failed: %s", exc)

        # 2. OmniParser v2 ONLY for opaque apps on dirty frames under VRAM lock/throttle
        opaque = is_opaque_app(frame.app_name, frame.window_title, self._extra_opaque_tokens)
        if not opaque:
            self.omniparser_skipped_native += 1
        elif frame.image_bytes is not None:
            allowed, reason = self.vram_throttle.try_acquire()
            if not allowed:
                self.omniparser_skipped_vram += 1
                logger.debug("OmniParser skipped (%s)", reason)
            else:
                try:
                    self.omniparser_calls += 1
                    omni_els = self._run_omniparser(frame.image_bytes, frame.capture_rect)
                    next_id = (max((e.som_id for e in elements), default=0)) + 1
                    for el in omni_els:
                        if el.som_id in {e.som_id for e in elements}:
                            elements.append(
                                SoMElement(
                                    som_id=next_id,
                                    x=el.x,
                                    y=el.y,
                                    bbox=el.bbox,
                                    role=el.role,
                                    label=el.label,
                                    is_password=el.is_password,
                                    source=el.source,
                                )
                            )
                            next_id += 1
                        else:
                            elements.append(el)
                finally:
                    self.vram_throttle.release()

        return self.ring.push_snapshot(
            elements,
            frame_id=frame.frame_id,
            timestamp_ms=frame.timestamp_ms,
            window_title=frame.window_title,
            app_name=frame.app_name,
            width=frame.width,
            height=frame.height,
            dpi_scale=frame.dpi_scale,
            offset_x=frame.offset_x,
            offset_y=frame.offset_y,
        )

    # --- Live Capture Loop ---

    def _capture_once(self, target_id: str | None = None) -> tuple[Any, bytes | None, Any, str, str]:
        rect = _resolve_capture_rect(target_id)
        if self._capture_fn is not None:
            raw_frame, img_bytes = self._capture_fn(rect)
        elif self._pipewire.is_wayland() and self._pipewire.is_available():
            raw_frame, img_bytes = self._pipewire.grab(rect)
        else:
            raw_frame, img_bytes = _grab_with_mss(rect)

        win_title = ""
        app_name = ""
        if _get_active_window_info is not None:
            try:
                win_title, app_name = _get_active_window_info()
            except Exception:
                pass
        return raw_frame, img_bytes, rect, win_title, app_name

    def step_once(self, target_id: str | None = None) -> CapturedFrame:
        """Capture one frame and run diff-gating + hybrid grounding."""
        raw_frame, img_bytes, rect, win_title, app_name = self._capture_once(target_id)
        return self.process_frame(
            raw_frame,
            image_bytes=img_bytes,
            window_title=win_title,
            app_name=app_name,
            rect=rect,
        )

    def start(self, target_id: str | None = None) -> None:
        """Start the background 5-10 FPS capture & shadow grounding thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        interval_s = 1.0 / self.target_fps

        def _loop() -> None:
            consecutive_errors = 0
            last_warn_monotonic = 0.0
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                try:
                    self.step_once(target_id)
                    consecutive_errors = 0
                except Exception as exc:
                    consecutive_errors += 1
                    now = time.monotonic()
                    if consecutive_errors == 1 or consecutive_errors % 10 == 0 or (now - last_warn_monotonic) >= 30.0:
                        logger.warning(
                            "ShadowGrounder capture error (count=%d): %s",
                            consecutive_errors,
                            exc,
                        )
                        last_warn_monotonic = now
                    else:
                        logger.debug("ShadowGrounder capture error: %s", exc)
                elapsed = time.monotonic() - t0
                sleep_s = max(0.01, interval_s - elapsed)
                self._stop_event.wait(sleep_s)

        self._thread = threading.Thread(target=_loop, name="yoo-shadow-grounder", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background capture loop cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def latest_dirty_frame_id(self) -> int:
        with self._settle_lock:
            return self._latest_dirty_frame_id

    def wait_for_settle(
        self,
        prev_frame_id: int | None = None,
        timeout_ms: float = 150.0,
        poll_ms: float = 10.0,
    ) -> bool:
        """Wait until a new dirty frame arrives or timeout_ms elapses.

        Returns True when a pixel delta arrived before timeout, False otherwise.
        """
        with self._settle_lock:
            baseline = self._latest_dirty_frame_id if prev_frame_id is None else int(prev_frame_id)
            if self._latest_dirty_frame_id > baseline:
                return True
            self._settle_event.clear()

        deadline = time.monotonic() + max(0.0, float(timeout_ms)) / 1000.0
        step_s = max(0.001, float(poll_ms) / 1000.0)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            self._settle_event.wait(timeout=min(step_s, remaining))
            with self._settle_lock:
                if self._latest_dirty_frame_id > baseline:
                    return True
                self._settle_event.clear()

    async def async_wait_for_settle(
        self,
        prev_frame_id: int | None = None,
        timeout_ms: float = 150.0,
        poll_ms: float = 10.0,
    ) -> bool:
        """Non-blocking asyncio wrapper around wait_for_settle()."""
        return await asyncio.to_thread(self.wait_for_settle, prev_frame_id, timeout_ms, poll_ms)

    def stats(self) -> dict[str, Any]:
        return {
            "frames_seen": self.frames_seen,
            "frames_dirty": self.frames_dirty,
            "frames_dropped": self.frames_dropped,
            "a11y_calls": self.a11y_calls,
            "omniparser_calls": self.omniparser_calls,
            "omniparser_skipped_native": self.omniparser_skipped_native,
            "omniparser_skipped_clean": self.omniparser_skipped_clean,
            "omniparser_skipped_vram": self.omniparser_skipped_vram,
            "vram_allowed": self.vram_throttle.total_allowed,
            "vram_throttled": self.vram_throttle.total_throttled,
            "ring_len": len(self.ring),
        }


shadow_grounder = ShadowGrounder()
if _omniparser_v2 is not None and hasattr(_omniparser_v2, "evict"):
    shadow_grounder.vram_throttle.register_evict_callback(_omniparser_v2.evict)
