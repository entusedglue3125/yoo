"""Native Rust X11 GUI actuation (enigo + xcap) with persistent stdin/stdout worker and PyAutoGUI/mss fallback."""

from __future__ import annotations

import asyncio
import atexit
from collections import deque
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from yoo_brain.line_parser import (
    DEFAULT_SCROLL_NOTCHES,
    MAX_SCROLL_NOTCHES,
    clamp_scroll_notches,
    parse_scroll_amount,
)
from yoo_brain.safety import safety_controller

logger = logging.getLogger(__name__)

_SCROLL_DIR_VECTORS = {"down": (0, -1), "up": (0, 1), "left": (-1, 0), "right": (1, 0)}


def normalize_scroll_payload(payload: dict[str, Any], *, viewport_height: int | None = None) -> dict[str, Any]:
    """Normalize scroll payload to clamped wheel notches (default 3, hard max 10)."""
    out = dict(payload)
    amount_spec = out.get("amount_spec")
    direction = str(out.get("direction") or "").strip().lower()
    raw_dx = int(out.get("dx") or 0)
    raw_dy = int(out.get("dy") or 0)

    if amount_spec is not None and str(amount_spec).strip():
        vh = viewport_height
        if vh is None:
            raw_vh = out.get("viewport_height")
            if raw_vh is not None:
                try:
                    vh = int(raw_vh)
                except (TypeError, ValueError):
                    vh = None
        notches = parse_scroll_amount(str(amount_spec), viewport_height=vh)
        if direction in _SCROLL_DIR_VECTORS:
            ux, uy = _SCROLL_DIR_VECTORS[direction]
            out["dx"] = clamp_scroll_notches(ux * notches)
            out["dy"] = clamp_scroll_notches(uy * notches)
        else:
            out["dx"] = clamp_scroll_notches((1 if raw_dx > 0 else -1) * notches) if raw_dx != 0 else 0
            out["dy"] = clamp_scroll_notches((1 if raw_dy > 0 else -1) * notches) if raw_dy != 0 else 0
    elif raw_dx == 0 and raw_dy == 0 and direction in _SCROLL_DIR_VECTORS:
        ux, uy = _SCROLL_DIR_VECTORS[direction]
        out["dx"] = ux * DEFAULT_SCROLL_NOTCHES
        out["dy"] = uy * DEFAULT_SCROLL_NOTCHES
    else:
        out["dx"] = clamp_scroll_notches(raw_dx, MAX_SCROLL_NOTCHES)
        out["dy"] = clamp_scroll_notches(raw_dy, MAX_SCROLL_NOTCHES)

    out["unit"] = "notches"
    return out

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RUST_RELEASE_BIN = _REPO_ROOT / "services" / "actuation-rs" / "target" / "release" / "yo-actuate"

# Lightweight persistent Python NDJSON worker used when yo-actuate lacks a daemon loop mode.
# Keeps GUI backend imported once across actions, eliminating per-action subprocess startup latency.
_PERSISTENT_WORKER_SCRIPT = r"""
import json, sys, time

_pg = None
def _get_pg():
    global _pg
    if _pg is None:
        import pyautogui
        pyautogui.FAILSAFE = True
        _pg = pyautogui
    return _pg

def _paste_unicode_text(pg, text):
    import shutil, subprocess
    copied = False
    if shutil.which("wl-copy"):
        try:
            subprocess.run(["wl-copy"], input=text.encode("utf-8"), check=True, timeout=2.0)
            copied = True
        except Exception:
            copied = False
    if not copied and shutil.which("xclip"):
        try:
            subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode("utf-8"), check=True, timeout=2.0)
            copied = True
        except Exception:
            copied = False
    if copied:
        pg.hotkey("ctrl", "v")
        return True
    pg.write(text, interval=0.01)
    return False

def _handle_act(payload):
    action = str(payload.get("action", "")).lower()
    dry_run = bool(payload.get("dry_run", False))
    x, y = payload.get("x"), payload.get("y")
    if dry_run:
        return {
            "ok": True,
            "backend": "persistent-pipe-dry-run",
            "action": action,
            "dry_run": True,
            "injected": False,
        }
    pg = _get_pg()
    pos = pg.position()
    if action in ("move", "hover") and x is not None and y is not None:
        pg.moveTo(int(x), int(y), duration=0.06)
        if action == "hover":
            dwell = max(0, min(150, int(payload.get("dwell_ms") or 100)))
            if dwell > 0:
                time.sleep(dwell / 1000.0)
    elif action == "click":
        pg.click(x=x, y=y, button=payload.get("button", "left"))
    elif action == "double_click":
        pg.doubleClick(x=x, y=y, button=payload.get("button", "left"))
    elif action == "right_click":
        pg.rightClick(x=x, y=y)
    elif action == "drag" and x is not None and y is not None:
        pg.moveTo(int(x), int(y), duration=0.05)
        pg.dragTo(int(payload["end_x"]), int(payload["end_y"]), duration=0.14)
    elif action == "scroll":
        if x is not None and y is not None:
            pg.moveTo(int(x), int(y), duration=0.04)
        dy = max(-10, min(10, int(payload.get("dy") or 0)))
        dx = max(-10, min(10, int(payload.get("dx") or 0)))
        if dy:
            pg.scroll(dy)
        if dx and hasattr(pg, "hscroll"):
            pg.hscroll(dx)
    elif action == "type_text":
        txt = str(payload.get("text", ""))
        if not txt.isascii():
            _paste_unicode_text(pg, txt)
        else:
            pg.write(txt, interval=0.01)
    elif action == "hotkey":
        keys = payload.get("keys") or []
        if len(keys) == 1:
            pg.press(keys[0])
        elif keys:
            pg.hotkey(*keys)
    after = pg.position()
    return {
        "ok": True,
        "backend": "persistent-pipe-pyautogui",
        "action": action,
        "dry_run": False,
        "cursor_before": [pos.x, pos.y],
        "cursor_after": [after.x, after.y],
    }

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        cmd = req.get("cmd", "act")
        if cmd == "quit":
            print(json.dumps({"ok": True, "quit": True}), flush=True)
            break
        if cmd == "ping":
            print(json.dumps({"ok": True, "pong": True}), flush=True)
            continue
        if cmd == "cursor":
            pg = _get_pg()
            pos = pg.position()
            print(json.dumps({"ok": True, "backend": "persistent-pipe-pyautogui", "x": pos.x, "y": pos.y}), flush=True)
            continue
        resp = _handle_act(req.get("payload") or {})
        print(json.dumps(resp), flush=True)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
"""


def _record_actuate_telemetry(elapsed_ms: float, meta: dict[str, Any] | None = None) -> None:
    try:
        from yoo_brain import telemetry  # type: ignore[import-not-found]

        if hasattr(telemetry, "record_stage"):
            telemetry.record_stage("actuate_ms", elapsed_ms, meta=meta)
    except Exception:
        pass


def _wait_for_settle_sync(timeout_ms: float = 150.0) -> bool:
    """Use ShadowGrounder pixel-delta settle event when available; otherwise return immediately."""
    try:
        from perception.shadow_grounder import shadow_grounder  # type: ignore[import-not-found]

        wait_fn = getattr(shadow_grounder, "wait_for_settle", None)
        if wait_fn is not None and getattr(shadow_grounder, "is_running", False):
            return bool(wait_fn(timeout_ms=timeout_ms))
    except Exception:
        pass
    return False


def find_actuate_binary() -> Path | None:
    if _RUST_RELEASE_BIN.is_file() and os.access(_RUST_RELEASE_BIN, os.X_OK):
        return _RUST_RELEASE_BIN
    which_bin = shutil.which("yo-actuate")
    if which_bin:
        return Path(which_bin)
    return None


def _run_rust_actuate(args: list[str], stdin_json: str | None = None, timeout: float = 12.0) -> dict[str, Any]:
    bin_path = find_actuate_binary()
    if bin_path is None:
        raise FileNotFoundError("yo-actuate Rust binary not built")
    proc = subprocess.run(
        [str(bin_path), *args],
        input=stdin_json,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    out = (proc.stdout or "").strip().splitlines()
    last_line = out[-1] if out else ""
    try:
        parsed = json.loads(last_line)
    except json.JSONDecodeError:
        parsed = {"ok": proc.returncode == 0, "stdout": proc.stdout, "stderr": proc.stderr}
    if proc.returncode != 0 and parsed.get("ok") is not False:
        parsed["ok"] = False
    return parsed


class _PersistentActuator:
    """Persistent stdin/stdout NDJSON worker avoiding per-action subprocess spawns.

    Connects to the native Rust `yo-actuate daemon` subcommand when supported,
    falling back to a persistent Python PyAutoGUI helper pipe when unavailable.
    Captures stderr into a bounded ring buffer and enforces a readline timeout
    with clean kill+respawn recovery.
    """

    def __init__(self, read_timeout: float = 15.0) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._backend_kind: str = "none"
        self._rust_daemon_supported: bool | None = None
        self._read_timeout: float = float(read_timeout)
        self._stderr_buf: deque[str] = deque(maxlen=64)
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    def _start_reader_threads(self, proc: subprocess.Popen[str]) -> None:
        q: queue.Queue[str | None] = queue.Queue()
        self._stdout_queue = q

        def _read_stdout() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    q.put(line)
            except Exception:
                pass
            finally:
                q.put(None)

        def _read_stderr() -> None:
            try:
                assert proc.stderr is not None
                for line in proc.stderr:
                    cleaned = line.rstrip("\r\n")
                    if cleaned:
                        self._stderr_buf.append(cleaned)
                        logger.debug("actuator stderr [%s]: %s", self._backend_kind, cleaned)
            except Exception:
                pass

        self._stdout_thread = threading.Thread(target=_read_stdout, name="yoo-actuate-stdout", daemon=True)
        self._stderr_thread = threading.Thread(target=_read_stderr, name="yoo-actuate-stderr", daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def get_stderr_tail(self) -> list[str]:
        return list(self._stderr_buf)

    def _probe_rust_daemon(self, bin_path: Path) -> bool:
        if self._rust_daemon_supported is not None:
            return self._rust_daemon_supported
        try:
            proc = subprocess.run(
                [str(bin_path), "daemon", "--help"],
                text=True,
                capture_output=True,
                timeout=1.5,
            )
            combined = f"{proc.stdout or ''} {proc.stderr or ''}".lower()
            supported = proc.returncode == 0 and "usage: yo-actuate <cursor|capture|act>" not in combined
        except Exception:
            supported = False
        self._rust_daemon_supported = supported
        return supported

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        bin_path = find_actuate_binary()
        if bin_path is not None and self._probe_rust_daemon(bin_path):
            self._proc = subprocess.Popen(
                [str(bin_path), "daemon"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            self._backend_kind = "rust-daemon"
            self._start_reader_threads(self._proc)
            return self._proc

        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-c", _PERSISTENT_WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._backend_kind = "python-pipe"
        self._start_reader_threads(self._proc)
        return self._proc

    @property
    def backend_kind(self) -> str:
        with self._lock:
            return self._backend_kind

    @property
    def is_alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def send(self, req: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        eff_timeout = self._read_timeout if timeout is None else float(timeout)
        with self._lock:
            proc = self._ensure_started_locked()
            assert proc.stdin is not None
            try:
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                try:
                    line = self._stdout_queue.get(timeout=eff_timeout)
                except queue.Empty as exc:
                    stderr_tail = self.get_stderr_tail()
                    logger.warning(
                        "Persistent actuator (%s) timed out after %.2fs; stderr tail=%s",
                        self._backend_kind,
                        eff_timeout,
                        stderr_tail[-5:],
                    )
                    raise TimeoutError(
                        f"Persistent actuator ({self._backend_kind}) timed out after {eff_timeout:.1f}s"
                    ) from exc
                if not line:
                    stderr_tail = self.get_stderr_tail()
                    raise BrokenPipeError(
                        f"Persistent actuator worker closed stdout (stderr={stderr_tail[-3:]})"
                    )
                return json.loads(line)
            except Exception:
                self._close_locked()
                raise

    def _close_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None and proc.poll() is None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._close_locked()


persistent_actuator = _PersistentActuator()
atexit.register(persistent_actuator.close)


async def capture_x11_screen(
    output_path: str | Path,
    monitor_idx: int | None = None,
    include_base64: bool = False,
) -> dict[str, Any]:
    """Capture active X11 display via Rust xcap (primary) or mss fallback."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if find_actuate_binary() is not None:
        args = ["capture", "--output", str(out_p)]
        if monitor_idx is not None:
            args.extend(["--monitor", str(monitor_idx)])
        if include_base64:
            args.append("--base64")
        try:
            res = await asyncio.to_thread(_run_rust_actuate, args, None, 10.0)
            if res.get("ok"):
                return res
        except Exception:
            pass

    # Fallback: mss
    import mss
    from PIL import Image

    def _mss_cap() -> dict[str, Any]:
        with mss.MSS() as sct:
            idx = 1 if monitor_idx is None and len(sct.monitors) > 1 else (monitor_idx or 0)
            mon = sct.monitors[idx]
            raw = sct.grab(mon)
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            img.save(out_p)
            return {
                "ok": True,
                "backend": "mss-fallback",
                "monitor": "primary",
                "x": int(mon.get("left", 0)),
                "y": int(mon.get("top", 0)),
                "width": img.width,
                "height": img.height,
                "scale_factor": 1.0,
                "output": str(out_p),
            }

    return await asyncio.to_thread(_mss_cap)


async def get_cursor_position(*, use_cache: bool = True) -> dict[str, Any]:
    """Query current pointer position, reusing cached _last_pointer to avoid subprocess spawns."""
    if use_cache and safety_controller._last_pointer is not None:
        cx, cy = safety_controller._last_pointer
        return {"ok": True, "backend": "cached", "x": int(cx), "y": int(cy)}

    try:
        res = await asyncio.to_thread(persistent_actuator.send, {"cmd": "cursor"})
        if res.get("ok") and "x" in res and "y" in res:
            safety_controller.record_pointer(int(res["x"]), int(res["y"]))
            return res
    except Exception:
        pass

    if find_actuate_binary() is not None:
        try:
            res = await asyncio.to_thread(_run_rust_actuate, ["cursor"], None, 5.0)
            if res.get("ok") and "x" in res and "y" in res:
                safety_controller.record_pointer(int(res["x"]), int(res["y"]))
            return res
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
    return {"ok": False, "error": "yo-actuate binary not found"}


def _pyautogui_fallback(payload: dict[str, Any]) -> dict[str, Any]:
    action = str(payload.get("action", "")).lower()
    dry_run = bool(payload.get("dry_run", False))
    if dry_run:
        return {
            "ok": True,
            "backend": "pyautogui-dry-run",
            "action": action,
            "dry_run": True,
            "injected": False,
        }

    import pyautogui

    pyautogui.FAILSAFE = True
    x, y = payload.get("x"), payload.get("y")
    pos = pyautogui.position()
    if action in {"move", "hover"} and x is not None and y is not None:
        pyautogui.moveTo(int(x), int(y), duration=0.06)
        if action == "hover":
            dwell = max(0, min(150, int(payload.get("dwell_ms") or 100)))
            if dwell > 0 and not _wait_for_settle_sync(timeout_ms=float(dwell)):
                time.sleep(dwell / 1000.0)
    elif action == "click":
        pyautogui.click(x=x, y=y, button=payload.get("button", "left"))
    elif action == "double_click":
        pyautogui.doubleClick(x=x, y=y, button=payload.get("button", "left"))
    elif action == "right_click":
        pyautogui.rightClick(x=x, y=y)
    elif action == "drag" and x is not None and y is not None:
        pyautogui.moveTo(int(x), int(y), duration=0.05)
        pyautogui.dragTo(int(payload["end_x"]), int(payload["end_y"]), duration=0.14)
    elif action == "scroll":
        if x is not None and y is not None:
            pyautogui.moveTo(int(x), int(y), duration=0.04)
        dy = clamp_scroll_notches(int(payload.get("dy") or 0))
        dx = clamp_scroll_notches(int(payload.get("dx") or 0))
        if dy:
            pyautogui.scroll(dy)
        if dx and hasattr(pyautogui, "hscroll"):
            pyautogui.hscroll(dx)
    elif action == "type_text":
        txt = str(payload.get("text", ""))
        if not txt.isascii():
            copied = False
            if shutil.which("wl-copy"):
                try:
                    subprocess.run(["wl-copy"], input=txt.encode("utf-8"), check=True, timeout=2.0)
                    copied = True
                except Exception:
                    copied = False
            if not copied and shutil.which("xclip"):
                try:
                    subprocess.run(["xclip", "-selection", "clipboard"], input=txt.encode("utf-8"), check=True, timeout=2.0)
                    copied = True
                except Exception:
                    copied = False
            if copied:
                pyautogui.hotkey("ctrl", "v")
            else:
                pyautogui.write(txt, interval=0.01)
        else:
            pyautogui.write(txt, interval=0.01)
    elif action == "hotkey":
        keys = payload.get("keys") or []
        if len(keys) == 1:
            pyautogui.press(keys[0])
        elif keys:
            pyautogui.hotkey(*keys)
    after = pyautogui.position()
    return {
        "ok": True,
        "backend": "pyautogui-fallback",
        "action": action,
        "dry_run": False,
        "cursor_before": [pos.x, pos.y],
        "cursor_after": [after.x, after.y],
    }


def _set_drive_session_active(active: bool) -> None:
    setter = getattr(safety_controller, "set_drive_session_active", None)
    if callable(setter):
        try:
            setter(bool(active))
        except Exception:
            logger.exception("Failed to set drive_session_active=%s", active)


async def execute_gui_action(payload: dict[str, Any], *, clearance: Any | None = None) -> dict[str, Any]:
    """Execute structured GUI action via persistent worker pipe (or Rust one-shot / PyAutoGUI fallback).

    Non-dry-run calls require a valid `clearance` object with `allowed == True`.
    """
    t0 = time.perf_counter()
    if safety_controller.is_killed:
        return {"ok": False, "injected": False, "error": "Aborted by global kill switch."}
    if safety_controller.human_takeover and not payload.get("dry_run"):
        return {"ok": False, "injected": False, "error": "Aborted due to human mouse takeover."}

    normalized = dict(payload)
    action_lower = str(normalized.get("action", "")).lower()
    is_dry_run = bool(normalized.get("dry_run", False))
    if action_lower == "hotkey" and not normalized.get("keys") and normalized.get("text"):
        normalized["keys"] = [k.strip() for k in re.split(r"[\s+]+", str(normalized["text"])) if k.strip()]
    if action_lower == "scroll":
        normalized = normalize_scroll_payload(normalized)

    # Strict zero-injection fast path for dry_run (no OS pointer/keyboard calls, no subprocess spawn).
    if is_dry_run:
        res = {
            "ok": True,
            "backend": "dry-run-noop",
            "action": action_lower,
            "dry_run": True,
            "injected": False,
            "planned_action": normalized,
        }
        _record_actuate_telemetry(
            (time.perf_counter() - t0) * 1000.0,
            {"action": action_lower, "dry_run": True, "backend": "dry-run-noop"},
        )
        return res

    # Fail fast when a live actuation is attempted without an approved SafetyClearance.
    if clearance is None or not getattr(clearance, "allowed", False):
        return {
            "ok": False,
            "injected": False,
            "error": "SafetyClearance required for non-dry-run execute_gui_action",
        }

    tx = normalized.get("end_x") if normalized.get("end_x") is not None else normalized.get("x")
    ty = normalized.get("end_y") if normalized.get("end_y") is not None else normalized.get("y")
    track_cursor = (
        tx is not None
        and ty is not None
        and action_lower in {"move", "hover", "click", "double_click", "right_click", "drag", "scroll"}
    )
    if track_cursor:
        start_pos = safety_controller._last_pointer
        if start_pos is None:
            try:
                cur = await get_cursor_position(use_cache=True)
                if cur.get("ok") and "x" in cur and "y" in cur:
                    start_pos = (int(cur["x"]), int(cur["y"]))
            except Exception:
                pass
        waypoints = None
        if action_lower == "drag" and normalized.get("x") is not None and normalized.get("y") is not None:
            sx, sy = int(normalized["x"]), int(normalized["y"])
            waypoints = [start_pos or (sx, sy), (sx, sy), (int(tx), int(ty))]
        safety_controller.set_drive_cursor_expectation(
            True, (int(tx), int(ty)), start_pos=start_pos, waypoints=waypoints
        )

    res: dict[str, Any]
    _set_drive_session_active(True)
    try:
        try:
            res = await asyncio.to_thread(persistent_actuator.send, {"cmd": "act", "payload": normalized})
        except Exception:
            if find_actuate_binary() is not None:
                raw_json = json.dumps(normalized)
                res = await asyncio.to_thread(_run_rust_actuate, ["act", "--stdin"], raw_json, 15.0)
            else:
                res = await asyncio.to_thread(_pyautogui_fallback, normalized)

        if res.get("ok") and isinstance(res.get("cursor_after"), list) and len(res["cursor_after"]) == 2:
            safety_controller.record_pointer(int(res["cursor_after"][0]), int(res["cursor_after"][1]))
        elif res.get("ok") and tx is not None and ty is not None and action_lower in {"move", "hover", "click", "double_click", "right_click", "drag"}:
            safety_controller.record_pointer(int(tx), int(ty))

        _record_actuate_telemetry(
            (time.perf_counter() - t0) * 1000.0,
            {"action": action_lower, "dry_run": False, "backend": res.get("backend", "unknown")},
        )
        return res
    except Exception as exc:
        _record_actuate_telemetry(
            (time.perf_counter() - t0) * 1000.0,
            {"action": action_lower, "dry_run": False, "error": str(exc)},
        )
        return {"ok": False, "error": str(exc)}
    finally:
        _set_drive_session_active(False)
        if track_cursor:
            safety_controller.set_drive_cursor_expectation(False, None)
