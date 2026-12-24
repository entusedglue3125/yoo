"""Screen perception module (`observe_screen`) backed by CaptureRect mss + OmniParser v2."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

from vision.omniparser import omniparser_v2
from yoo_brain.actuation import get_cursor_position
from yoo_brain.config import YOO_DIR, config_manager
from yoo_brain.screen import screen_stream

logger = logging.getLogger("yoo_brain.perception")

_LAST_OBSERVATION: dict[str, Any] | None = None
_LAST_OBSERVED_AT: float = 0.0
_SOM_ID_RE = re.compile(r"^[\[#]?\s*(\d+)\s*\]?$")


def omniparser_available() -> bool:
    return omniparser_v2.is_ready()


def get_last_observation(max_age_seconds: float | None = None) -> dict[str, Any] | None:
    if _LAST_OBSERVATION is None:
        return None
    if max_age_seconds is not None and (time.monotonic() - _LAST_OBSERVED_AT) > max_age_seconds:
        return None
    return _LAST_OBSERVATION


def format_elements_for_prompt(observation: dict[str, Any] | None, limit: int = 120) -> str:
    """Format detected Set-of-Mark UI elements as a compact table for planner/grounder prompts."""
    if not observation or not observation.get("elements"):
        return ""
    all_els = observation["elements"]
    if len(all_els) > limit:
        prioritized = [
            el for el in all_els if str(el.get("label") or "") != "icon" or (el.get("center") or {}).get("y", 0) > 60
        ]
        chosen = prioritized[:limit] if len(prioritized) >= limit // 2 else all_els[:limit]
    else:
        chosen = all_els
    lines: list[str] = []
    for el in chosen:
        c = el.get("center") or {}
        ocr_t = str(el.get("ocr_text") or "").strip()
        icon_d = str(el.get("icon_description") or "").strip()
        desc = (ocr_t or icon_d or str(el.get("label") or "")).replace("\n", " ").strip()[:64]
        lines.append(f"[{el.get('id')}] {el.get('type')} ({c.get('x')},{c.get('y')}) {desc!r}")
    return "\n".join(lines)


def match_element_from_observation(query: str, observation: dict[str, Any] | None) -> dict[str, Any] | None:
    """Match an element by Set-of-Mark ID ('[0]', '#0', '0') or semantic text/caption substring."""
    if not observation:
        return None
    elements: list[dict[str, Any]] = observation.get("elements") or []
    elements_map: dict[str, Any] = observation.get("elements_map") or {}
    if not elements and not elements_map:
        return None

    cleaned = query.strip()
    m_id = _SOM_ID_RE.match(cleaned)
    if m_id:
        target_id = int(m_id.group(1))
        if str(target_id) in elements_map:
            return elements_map[str(target_id)]
        if target_id in elements_map:  # type: ignore[operator]
            return elements_map[target_id]  # type: ignore[index]
        for el in elements:
            if int(el.get("id", -1)) == target_id:
                return el

    q_lower = cleaned.lower()
    if not q_lower:
        return None

    best: tuple[float, dict[str, Any]] | None = None
    tokens = [t for t in q_lower.split() if len(t) >= 2]
    for el in elements:
        label = str(el.get("label") or el.get("ocr_text") or el.get("icon_description") or "").lower()
        if not label:
            continue
        score = 0.0
        if q_lower == label:
            score = 10.0
        elif q_lower in label:
            score = 6.0 + float(el.get("confidence", 0.5))
        elif tokens:
            hits = sum(1 for t in tokens if t in label)
            if hits > 0:
                score = (hits / float(len(tokens))) * 4.0 + float(el.get("confidence", 0.3))
        if score > 0 and (best is None or score > best[0]):
            best = (score, el)

    return best[1] if best else None


def set_last_observation(obs: dict[str, Any] | None) -> None:
    """Update cached latest Set-of-Mark observation."""
    global _LAST_OBSERVATION, _LAST_OBSERVED_AT
    _LAST_OBSERVATION = obs
    _LAST_OBSERVED_AT = time.monotonic() if obs is not None else 0.0


def build_observation_from_parsed(
    frame: Any,
    parsed_res: Any,
    cursor_xy: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build and cache a standard observation dictionary from a ScreenFrame and OmniParserResult."""
    rect = frame.capture_rect
    rect_dict = rect.to_dict() if rect is not None else None
    elements_map_str = {str(eid): el.to_dict() for eid, el in parsed_res.elements_map.items()}
    monitor_meta = {
        "x": rect.left if rect else frame.monitor.left,
        "y": rect.top if rect else frame.monitor.top,
        "width": rect.width if rect else frame.width,
        "height": rect.height if rect else frame.height,
        "scale_factor": rect.dpi_scale if rect else frame.monitor.scale_factor,
    }
    obs = {
        "ok": True,
        "active_window": frame.active_window,
        "capture": {
            "ok": True,
            "backend": "mss-capture-rect",
            **(rect_dict or {}),
            "redacted_count": frame.redacted_count,
        },
        "capture_rect": rect_dict,
        "cursor": cursor_xy,
        "monitor": monitor_meta,
        "parser_backend": "omniparser-v2",
        "detector_version": parsed_res.detector_version,
        "device": parsed_res.device,
        "latency_ms": parsed_res.latency_ms,
        "width": frame.width,
        "height": frame.height,
        "element_count": len(parsed_res.elements),
        "elements": parsed_res.elements,
        "elements_map": elements_map_str,
        "annotated_path": parsed_res.annotated_path,
        "annotated_image_base64": parsed_res.annotated_image_base64,
    }
    set_last_observation(obs)
    return obs


async def observe_screen(
    max_captions: int = 14,
    save_annotated: bool = True,
    use_omniparser: bool = True,
    target_id: str | None = None,
    frame: Any | None = None,
) -> dict[str, Any]:
    """Capture locked CaptureRect display/window at native resolution and run OmniParser v2."""
    global _LAST_OBSERVATION, _LAST_OBSERVED_AT

    t0 = time.perf_counter()
    raw_path = YOO_DIR / "last_capture.png"
    ann_path = YOO_DIR / "last_som_annotated.jpg"

    if frame is None:
        frame, cur_info = await asyncio.gather(
            asyncio.to_thread(screen_stream.capture, 1920, 92, True, target_id, True),
            get_cursor_position(),
        )
    else:
        cur_info = await get_cursor_position()
    rect = frame.capture_rect
    assert rect is not None

    raw_bytes = frame.png_bytes or frame.jpeg_bytes
    if save_annotated:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(raw_bytes)

    cursor_xy = (
        {"x": int(cur_info["x"]), "y": int(cur_info["y"])}
        if cur_info.get("ok") and "x" in cur_info and "y" in cur_info
        else None
    )
    rect_dict = rect.to_dict()
    cap_info: dict[str, Any] = {
        "ok": True,
        "backend": "mss-capture-rect",
        **rect_dict,
        "output": str(raw_path),
        "redacted_count": frame.redacted_count,
    }
    monitor_meta = {
        "x": rect.left,
        "y": rect.top,
        "width": rect.width,
        "height": rect.height,
        "scale_factor": rect.dpi_scale,
    }

    if not use_omniparser or not omniparser_available():
        obs = {
            "ok": True,
            "active_window": frame.active_window,
            "capture": cap_info,
            "capture_rect": rect_dict,
            "cursor": cursor_xy,
            "monitor": monitor_meta,
            "parser_backend": "none",
            "detector_version": "none",
            "width": frame.width,
            "height": frame.height,
            "element_count": 0,
            "elements": [],
            "elements_map": {},
        }
        set_last_observation(obs)
        return obs

    parsed_res = await omniparser_v2.parse_image_bytes(
        raw_bytes,
        capture_rect=rect,
        max_captions=max_captions,
        save_annotated_path=ann_path if save_annotated else None,
    )
    obs = build_observation_from_parsed(frame, parsed_res, cursor_xy=cursor_xy)
    obs["capture"] = cap_info
    logger.info(
        "observe_screen: target=%s rect=(%s,%s %sx%s) elements=%s det=%s device=%s total_ms=%s",
        rect.target_id,
        rect.left,
        rect.top,
        rect.width,
        rect.height,
        obs["element_count"],
        parsed_res.detector_version,
        parsed_res.device,
        int((time.perf_counter() - t0) * 1000),
    )
    return obs
