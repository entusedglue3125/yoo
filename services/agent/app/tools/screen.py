"""Screen capture and multimodal VLM GUI grounding."""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass
from typing import Any

import httpx
import mss
from google.genai import types
from PIL import Image

from app.config import config_manager


@dataclass
class ScreenFrame:
    jpeg_bytes: bytes
    width: int
    height: int
    scaled_width: int
    scaled_height: int

    def to_base64(self) -> str:
        return base64.b64encode(self.jpeg_bytes).decode("ascii")


def capture_screen(max_width: int = 1280, quality: int = 72) -> ScreenFrame:
    """Capture the primary monitor and return resized JPEG bytes plus original dimensions."""
    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        raw = sct.grab(monitor)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        orig_w, orig_h = img.size

        if orig_w > max_width:
            ratio = max_width / float(orig_w)
            new_h = max(1, int(orig_h * ratio))
            img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return ScreenFrame(
            jpeg_bytes=buf.getvalue(),
            width=orig_w,
            height=orig_h,
            scaled_width=img.width,
            scaled_height=img.height,
        )


def _extract_json_object(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Model did not return JSON: {text[:200]}")
    return json.loads(match.group(0))


async def locate_ui_element(description: str) -> dict[str, Any]:
    """Use the configured VLM planner (Gemini or Ollama) to find screen coordinates for a UI element."""
    frame = capture_screen(max_width=1280, quality=80)
    prompt = (
        f"Locate the UI element matching: '{description}'. "
        f"The full screen resolution is {frame.width}x{frame.height}. "
        "Return ONLY valid JSON with keys: "
        '{"found": true/false, "x": <int pixel x in full screen>, "y": <int pixel y in full screen>, '
        '"confidence": <float 0..1>, "label": "<short element description>"}.'
    )

    planner = config_manager.settings.planner_model
    if planner == "ollama":
        b64 = frame.to_base64()
        async with httpx.AsyncClient(timeout=30.0) as http:
            resp = await http.post(
                f"{config_manager.settings.ollama_base_url.rstrip('/')}/api/generate",
                json={
                    "model": config_manager.settings.ollama_model,
                    "prompt": prompt,
                    "images": [b64],
                    "stream": False,
                },
            )
            resp.raise_for_status()
            raw_text = resp.json().get("response", "")
            result = _extract_json_object(raw_text)
    else:
        client = config_manager.get_client()
        response = await client.aio.models.generate_content(
            model=planner,
            contents=[
                types.Part.from_bytes(data=frame.jpeg_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        result = _extract_json_object(response.text or "{}")

    result["screen_width"] = frame.width
    result["screen_height"] = frame.height
    return result
