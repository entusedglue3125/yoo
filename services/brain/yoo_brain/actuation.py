"""Native Rust X11 GUI actuation (enigo + xcap) with PyAutoGUI/mss fallback."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from yoo_brain.safety import safety_controller

_REPO_ROOT = Path(__file__).resolve().parents[3]
_RUST_RELEASE_BIN = _REPO_ROOT / "services" / "actuation-rs" / "target" / "release" / "yo-actuate"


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


async def get_cursor_position() -> dict[str, Any]:
    """Query current X11 pointer position via Rust enigo."""
    if find_actuate_binary() is not None:
        try:
            return await asyncio.to_thread(_run_rust_actuate, ["cursor"], None, 5.0)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
    return {"ok": False, "error": "yo-actuate binary not found"}


def _pyautogui_fallback(payload: dict[str, Any]) -> dict[str, Any]:
    import pyautogui

    pyautogui.FAILSAFE = True
    action = str(payload.get("action", "")).lower()
    dry_run = bool(payload.get("dry_run", False))
    x, y = payload.get("x"), payload.get("y")
    pos = pyautogui.position()
    if dry_run:
        if action in {"move", "hover"} and x is not None and y is not None:
            pyautogui.moveTo(int(x), int(y), duration=0.12)
        after = pyautogui.position()
        return {
            "ok": True,
            "backend": "pyautogui-fallback",
            "action": action,
            "dry_run": True,
            "cursor_before": [pos.x, pos.y],
            "cursor_after": [after.x, after.y],
        }
    if action in {"move", "hover"} and x is not None and y is not None:
        pyautogui.moveTo(int(x), int(y), duration=0.12)
        if action == "hover":
            import time

            dwell = max(0, min(3000, int(payload.get("dwell_ms") or 220)))
            if dwell > 0:
                time.sleep(dwell / 1000.0)
    elif action == "click":
        pyautogui.click(x=x, y=y, button=payload.get("button", "left"))
    elif action == "double_click":
        pyautogui.doubleClick(x=x, y=y, button=payload.get("button", "left"))
    elif action == "right_click":
        pyautogui.rightClick(x=x, y=y)
    elif action == "drag" and x is not None and y is not None:
        pyautogui.moveTo(int(x), int(y), duration=0.08)
        pyautogui.dragTo(int(payload["end_x"]), int(payload["end_y"]), duration=0.2)
    elif action == "scroll":
        if x is not None and y is not None:
            pyautogui.moveTo(int(x), int(y), duration=0.08)
        if payload.get("dy"):
            pyautogui.scroll(int(payload["dy"]))
        if payload.get("dx") and hasattr(pyautogui, "hscroll"):
            pyautogui.hscroll(int(payload["dx"]))
    elif action == "type_text":
        pyautogui.write(str(payload.get("text", "")), interval=0.015)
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


async def execute_gui_action(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute structured GUI action via Rust enigo on X11 (or PyAutoGUI fallback)."""
    if safety_controller.is_killed:
        return {"ok": False, "error": "Aborted by global kill switch."}
    if safety_controller.human_takeover and not payload.get("dry_run"):
        return {"ok": False, "error": "Aborted due to human mouse takeover."}

    normalized = dict(payload)
    action_lower = str(normalized.get("action", "")).lower()
    if action_lower == "hotkey" and not normalized.get("keys") and normalized.get("text"):
        normalized["keys"] = [k.strip() for k in re.split(r"[\s+]+", str(normalized["text"])) if k.strip()]

    tx = normalized.get("end_x") if normalized.get("end_x") is not None else normalized.get("x")
    ty = normalized.get("end_y") if normalized.get("end_y") is not None else normalized.get("y")
    track_cursor = (
        not normalized.get("dry_run")
        and tx is not None
        and ty is not None
        and action_lower in {"move", "hover", "click", "double_click", "right_click", "drag", "scroll"}
    )
    if track_cursor:
        start_pos = safety_controller._last_pointer
        if start_pos is None:
            try:
                cur = await get_cursor_position()
                if cur.get("ok"):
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

    try:
        if find_actuate_binary() is not None:
            raw_json = json.dumps(normalized)
            res = await asyncio.to_thread(_run_rust_actuate, ["act", "--stdin"], raw_json, 15.0)
        else:
            res = await asyncio.to_thread(_pyautogui_fallback, normalized)
        if res.get("ok") and isinstance(res.get("cursor_after"), list) and len(res["cursor_after"]) == 2:
            safety_controller.record_pointer(int(res["cursor_after"][0]), int(res["cursor_after"][1]))
        return res
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        if track_cursor:
            safety_controller.set_drive_cursor_expectation(False, None)
