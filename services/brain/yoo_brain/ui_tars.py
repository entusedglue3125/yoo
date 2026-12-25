"""UI-TARS-1.5-7B grounding & action parser (quantized 7B fallback for 8GB VRAM)."""

from __future__ import annotations

import ast
import re
from typing import Any

import httpx

from yoo_brain.config import config_manager
from yoo_brain.screen import ScreenFrame

_POINT_RE = re.compile(r"<point>(\d+)\s+(\d+)</point>")
_BOX_COORDS_RE = re.compile(r"\(?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)(?:\s*,\s*\d+(?:\.\d+)?\s*,\s*\d+(?:\.\d+)?)?\s*\)?")


def _parse_call_kwargs(action_str: str) -> tuple[str | None, dict[str, Any]]:
    try:
        node = ast.parse(action_str.strip(), mode="eval")
        if not isinstance(node, ast.Expression) or not isinstance(node.body, ast.Call):
            return None, {}
        call = node.body
        fn_name = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", None)
        kwargs: dict[str, Any] = {}
        for kw in call.keywords:
            if kw.arg and isinstance(kw.value, ast.Constant):
                kwargs[kw.arg] = kw.value.value
        return fn_name, kwargs
    except Exception:
        return None, {}


def _scale_box_to_xy(box_str: str, screen_width: int, screen_height: int) -> tuple[int, int] | None:
    cleaned = _POINT_RE.sub(lambda m: f"({m.group(1)},{m.group(2)})", str(box_str))
    m = _BOX_COORDS_RE.search(cleaned)
    if not m:
        return None
    raw_x = m.group(1)
    raw_y = m.group(2)
    nx = float(raw_x)
    ny = float(raw_y)
    # Only treat coordinates as [0.0, 1.0] normalized floats when BOTH raw tokens
    # explicitly contain decimal points (so integer `(1, 1)` stays in 0..1000 space).
    is_explicit_float = ("." in raw_x) and ("." in raw_y)
    if is_explicit_float and 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
        px = int(round(nx * screen_width))
        py = int(round(ny * screen_height))
    else:
        px = int(round((nx / 1000.0) * screen_width))
        py = int(round((ny / 1000.0) * screen_height))
    return max(0, min(screen_width - 1, px)), max(0, min(screen_height - 1, py))


def parse_ui_tars_action(text: str, screen_width: int = 1920, screen_height: int = 1080) -> dict[str, Any]:
    """Parse UI-TARS Thought/Action output into structured Yo GUI action payload."""
    thought = ""
    action_line = text.strip()
    m_thought = re.search(r"Thought:\s*(.+?)(?:\nAction:|$)", text, re.DOTALL | re.IGNORECASE)
    if m_thought:
        thought = m_thought.group(1).strip()
    m_action = re.search(r"Action:\s*(.+)$", text, re.DOTALL | re.IGNORECASE)
    if m_action:
        action_line = m_action.group(1).strip().splitlines()[0].strip()

    fn_name, kwargs = _parse_call_kwargs(action_line)
    if not fn_name:
        return {"ok": False, "thought": thought, "raw": action_line, "error": "Could not parse UI-TARS action."}

    fn_lower = fn_name.lower()
    if fn_lower in {"click", "left_single", "left_double", "double_click", "right_single", "right_click"}:
        coords = _scale_box_to_xy(str(kwargs.get("start_box", "")), screen_width, screen_height)
        if coords is None:
            return {"ok": False, "thought": thought, "error": "Missing coordinates in start_box."}
        op = "double_click" if "double" in fn_lower else "right_click" if "right" in fn_lower else "click"
        return {"ok": True, "thought": thought, "action": op, "x": coords[0], "y": coords[1]}

    if fn_lower == "drag":
        start = _scale_box_to_xy(str(kwargs.get("start_box", "")), screen_width, screen_height)
        end = _scale_box_to_xy(str(kwargs.get("end_box", "")), screen_width, screen_height)
        if start is None or end is None:
            return {"ok": False, "thought": thought, "error": "Missing start_box or end_box for drag."}
        return {
            "ok": True,
            "thought": thought,
            "action": "drag",
            "x": start[0],
            "y": start[1],
            "end_x": end[0],
            "end_y": end[1],
        }

    if fn_lower == "type":
        return {"ok": True, "thought": thought, "action": "type_text", "text": str(kwargs.get("content", ""))}

    if fn_lower == "hotkey":
        raw_keys = str(kwargs.get("key", ""))
        keys = [k.strip() for k in re.split(r"[\s+]+", raw_keys) if k.strip()]
        return {"ok": True, "thought": thought, "action": "hotkey", "keys": keys}

    if fn_lower == "scroll":
        coords = _scale_box_to_xy(str(kwargs.get("start_box", "(500,500)")), screen_width, screen_height) or (
            screen_width // 2,
            screen_height // 2,
        )
        direction = str(kwargs.get("direction", "down")).lower()
        dy = -4 if direction == "down" else 4 if direction == "up" else 0
        dx = -4 if direction == "left" else 4 if direction == "right" else 0
        return {"ok": True, "thought": thought, "action": "scroll", "x": coords[0], "y": coords[1], "dx": dx, "dy": dy}

    return {"ok": True, "thought": thought, "action": fn_lower, "args": kwargs}


async def query_ui_tars_grounding(target_or_instruction: str, frame: ScreenFrame) -> dict[str, Any]:
    """Query local UI-TARS-1.5-7B (or qwen3-vl:8b fallback) via Ollama for direct coordinate grounding."""
    s = config_manager.settings
    base = s.ollama_base_url.rstrip("/")
    model_name = s.ui_tars_model

    # Check if ui-tars model is present in Ollama; fallback to installed VLM if not pulled yet
    try:
        async with httpx.AsyncClient(timeout=4.0) as http:
            tags_resp = await http.get(f"{base}/api/tags")
            if tags_resp.status_code == 200:
                names = [m.get("name", "") for m in tags_resp.json().get("models", [])]
                if model_name not in names:
                    for candidate in ("qwen3-vl:8b", s.ollama_model, "llava:7b"):
                        if candidate in names:
                            model_name = candidate
                            break
    except Exception:
        pass

    prompt = (
        "You are a GUI grounding agent. Output ONLY:\n"
        "Thought: <short reasoning>\n"
        "Action: click(start_box='(x,y)')\n"
        "where x and y are normalized 0-1000 coordinates.\n"
        f"Target: {target_or_instruction}"
    )

    async with httpx.AsyncClient(timeout=45.0) as http:
        resp = await http.post(
            f"{base}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "images": [frame.to_base64()],
                "stream": False,
            },
        )
        resp.raise_for_status()
        raw_text = resp.json().get("response", "")

    parsed = parse_ui_tars_action(raw_text, screen_width=frame.width, screen_height=frame.height)
    parsed["model"] = model_name
    parsed["raw_response"] = raw_text
    return parsed
