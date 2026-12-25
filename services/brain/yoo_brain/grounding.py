"""Zero-drift ID-based Set-of-Mark grounding (`locate_and_click`) + A11y / UI-TARS / Vision fallback."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx
from google.genai import types

from vision.omniparser import OmniParserResult, omniparser_v2
from yoo_brain.a11y import A11yMatch, a11y_engine
from yoo_brain.actuation import execute_gui_action
from yoo_brain.config import YOO_DIR, config_manager
from yoo_brain.dpi import CaptureRect, local_box_to_global
from yoo_brain.perception import (
    build_observation_from_parsed,
    format_elements_for_prompt,
    get_last_observation,
    match_element_from_observation,
    observe_screen,
    omniparser_available,
)
from yoo_brain.safety import SafetyClearance, safety_controller
from yoo_brain.screen import MonitorInfo, ScreenFrame, norm_to_physical, screen_stream
from yoo_brain.ui_tars import query_ui_tars_grounding

logger = logging.getLogger("yoo_brain.grounding")
_SOM_ID_RE = re.compile(r"^[\[#]?\s*(\d+)\s*\]?$")


@dataclass
class GroundedTarget:
    found: bool
    x: int
    y: int
    bbox: dict[str, int]
    confidence: float
    label: str
    source: str  # "a11y" | "omniparser_v2" | "omniparser" | "ui_tars" | "vision" | "ollama" | "demo"
    screen_width: int
    screen_height: int
    element_id: int | None = None
    capture_rect: dict[str, Any] | None = None
    a11y_match: A11yMatch | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": self.found,
            "x": self.x,
            "y": self.y,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "label": self.label,
            "source": self.source,
            "element_id": self.element_id,
            "capture_rect": self.capture_rect,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
        }


def _extract_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


async def _fallback_coordinate_grounding(
    target_description: str,
    frame: ScreenFrame,
    use_ollama: bool,
) -> GroundedTarget:
    """Fallback direct normalized [ymin, xmin, ymax, xmax] grounding on locked CaptureRect."""
    s = config_manager.settings
    rect = frame.capture_rect
    prompt = (
        f'Find the UI element matching "{target_description}" in this screenshot. '
        "Return ONLY JSON with keys: "
        '{"found": true/false, "box_2d": [ymin, xmin, ymax, xmax], "confidence": 0.0-1.0, "label": "short name"} '
        "where box_2d uses normalized 0-1000 coordinates relative to this image."
    )

    data: dict[str, Any] = {}
    source = "ollama" if use_ollama else "vision"
    if use_ollama:
        async with httpx.AsyncClient(timeout=35.0) as http:
            resp = await http.post(
                f"{s.ollama_base_url.rstrip('/')}/api/generate",
                json={
                    "model": s.ollama_model,
                    "prompt": prompt,
                    "images": [frame.to_base64()],
                    "stream": False,
                },
            )
            resp.raise_for_status()
            data = _extract_json(resp.json().get("response", ""))
    else:
        client = config_manager.get_client()
        vision_model = s.planner_model if s.planner_model not in {"ollama", "demo"} else "gemini-2.5-flash"
        cfg_kwargs: dict[str, Any] = {
            "temperature": 0.1,
            "response_mime_type": "application/json",
        }
        if vision_model.startswith("gemini-2.5"):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        response = await client.aio.models.generate_content(
            model=vision_model,
            contents=[
                types.Part.from_bytes(data=frame.jpeg_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        data = _extract_json(response.text or "{}")

    box_2d = data.get("box_2d")
    found = bool(data.get("found", False)) and isinstance(box_2d, list) and len(box_2d) == 4
    if not found:
        return GroundedTarget(
            found=False,
            x=0,
            y=0,
            bbox={"left": 0, "top": 0, "width": 0, "height": 0},
            confidence=float(data.get("confidence", 0.0) or 0.0),
            label=str(data.get("label") or target_description),
            source=source,
            screen_width=frame.width,
            screen_height=frame.height,
            capture_rect=rect.to_dict() if rect else None,
        )

    cx, cy, bbox = norm_to_physical(box_2d, frame.monitor, capture_rect=rect)
    return GroundedTarget(
        found=True,
        x=cx,
        y=cy,
        bbox=bbox,
        confidence=float(data.get("confidence", 0.85) or 0.85),
        label=str(data.get("label") or target_description),
        source=source,
        screen_width=frame.width,
        screen_height=frame.height,
        capture_rect=rect.to_dict() if rect else None,
    )


def _lookup_shadow_grounder(query: str, frame: ScreenFrame | None = None, max_age_ms: float = 2000.0) -> GroundedTarget | None:
    """Fast-path O(1) lookup against Background ShadowGrounder SoM ring buffer."""
    try:
        import time as _time
        from perception.shadow_grounder import shadow_grounder

        snap = shadow_grounder.get_snapshot()
        if snap is None or not snap.elements:
            return None
        age_ms = (_time.time() * 1000.0) - float(snap.timestamp_ms)
        if age_ms > max_age_ms:
            return None
        el = shadow_grounder.lookup(query)
        if el is None:
            return None
        rect_dict = frame.capture_rect.to_dict() if frame and frame.capture_rect else {
            "left": int(snap.offset_x),
            "top": int(snap.offset_y),
            "width": int(snap.width or 1920),
            "height": int(snap.height or 1080),
            "dpi_scale": float(snap.dpi_scale or 1.0),
        }
        return GroundedTarget(
            found=True,
            x=int(el.x),
            y=int(el.y),
            bbox=dict(el.bbox),
            confidence=0.95 if el.source in {"at-spi2", "uia"} else 0.9,
            label=str(el.label or query),
            source=str(el.source or "shadow_grounder"),
            element_id=int(el.som_id),
            capture_rect=rect_dict,
            screen_width=int(snap.width or (frame.width if frame else 1920)),
            screen_height=int(snap.height or (frame.height if frame else 1080)),
        )
    except Exception:
        return None


async def _wait_after_action_settle(prev_frame_id: int | None = None, timeout_ms: float = 150.0) -> bool:
    """Wait for ShadowGrounder pixel delta (up to timeout_ms), or short capped sleep if inactive."""
    try:
        from perception.shadow_grounder import shadow_grounder

        if shadow_grounder.is_running():
            return await shadow_grounder.async_wait_for_settle(prev_frame_id=prev_frame_id, timeout_ms=timeout_ms)
    except Exception:
        pass
    await asyncio.sleep(min(0.10, max(0.01, timeout_ms / 1000.0)))
    return False


async def locate_element_by_som_id(
    target_description: str,
    frame: ScreenFrame | None = None,
    target_id: str | None = None,
    use_cached_obs: bool = False,
) -> GroundedTarget:
    """Capture locked CaptureRect, run OmniParser v2, ask Gemini for numeric element_id, and map via CaptureRect."""
    s = config_manager.settings
    cleaned = target_description.strip()
    m_direct = _SOM_ID_RE.match(cleaned)

    # Fast path 0: O(1) Background ShadowGrounder SoM ring buffer
    if m_direct or use_cached_obs:
        shadow_hit = _lookup_shadow_grounder(m_direct.group(1) if m_direct else cleaned, frame=frame)
        if shadow_hit is not None:
            return shadow_hit

    # Fast path 1: reuse cached observation when resolving an explicit Set-of-Mark ID like [3] / #3
    if m_direct or use_cached_obs:
        cached = get_last_observation(max_age_seconds=None if m_direct else 3.0)
        if cached is not None:
            matched = match_element_from_observation(cleaned, cached)
            if matched is not None:
                rect_dict = cached.get("capture_rect")
                if isinstance(rect_dict, dict):
                    cx = int((matched.get("center") or {}).get("x", 0))
                    cy = int((matched.get("center") or {}).get("y", 0))
                    bbox = matched.get("bbox") or {
                        "left": max(rect_dict.get("left", 0), cx - 18),
                        "top": max(rect_dict.get("top", 0), cy - 18),
                        "width": 36,
                        "height": 36,
                    }
                    return GroundedTarget(
                        found=True,
                        x=cx,
                        y=cy,
                        bbox=bbox,
                        confidence=float(matched.get("confidence", 0.92) or 0.92),
                        label=str(matched.get("label") or cleaned),
                        source="omniparser_v2",
                        element_id=int(matched.get("id", m_direct.group(1) if m_direct else 0)),
                        capture_rect=rect_dict,
                        screen_width=int(cached.get("width", 1920)),
                        screen_height=int(cached.get("height", 1080)),
                    )

    if frame is None or frame.capture_rect is None:
        frame = await asyncio.to_thread(screen_stream.capture, 1920, 92, True, target_id, True)
    rect = frame.capture_rect
    assert rect is not None

    use_demo = s.provider_mode == "demo" or s.planner_model == "demo"
    if use_demo:
        cx, cy, bbox = norm_to_physical([455, 425, 525, 575], frame.monitor, capture_rect=rect)
        return GroundedTarget(
            found=True,
            x=cx,
            y=cy,
            bbox=bbox,
            confidence=0.92,
            label=target_description,
            source="demo",
            capture_rect=rect.to_dict(),
            screen_width=frame.width,
            screen_height=frame.height,
        )

    use_ollama = s.provider_mode == "ollama" or s.planner_model == "ollama"
    raw_bytes = frame.png_bytes or frame.jpeg_bytes
    ann_path = YOO_DIR / "last_som_annotated.jpg"
    parsed: OmniParserResult | None = None
    if omniparser_v2.is_ready():
        try:
            parsed = await omniparser_v2.parse_image_bytes(
                raw_bytes,
                capture_rect=rect,
                max_captions=14,
                save_annotated_path=ann_path,
            )
        except Exception as exc:
            logger.warning("OmniParser parse failed during locate_element_by_som_id: %s", exc)
            parsed = None

    if parsed is None or not parsed.elements_map:
        return await _fallback_coordinate_grounding(target_description, frame, use_ollama)

    cursor_xy: dict[str, int] | None = None
    try:
        from yoo_brain.actuation import get_cursor_position

        cur_info = await get_cursor_position()
        if cur_info.get("ok") and "x" in cur_info and "y" in cur_info:
            cursor_xy = {"x": int(cur_info["x"]), "y": int(cur_info["y"])}
    except Exception:
        cursor_xy = None
    build_observation_from_parsed(frame, parsed, cursor_xy=cursor_xy)

    # Direct numeric ID match on fresh parse
    if m_direct:
        eid = int(m_direct.group(1))
        el = parsed.elements_map.get(eid)
        if el is not None:
            return GroundedTarget(
                found=True,
                x=el.global_center[0],
                y=el.global_center[1],
                bbox=dict(el.global_bbox),
                confidence=el.confidence,
                label=el.label or el.ocr_text or el.icon_description or f"[{eid}]",
                source="omniparser_v2",
                element_id=eid,
                capture_rect=rect.to_dict(),
                screen_width=frame.width,
                screen_height=frame.height,
            )

    # Ask Gemini/Ollama to pick the numeric element_id from annotated_image + elements_map
    elements_text = parsed.format_elements_text(limit=120)
    prompt = (
        "You are selecting the exact Set-of-Mark UI element ID from an annotated screenshot.\n"
        f'Target description: "{target_description}"\n'
        "Detected UI elements:\n"
        f"{elements_text}\n\n"
        "Return ONLY JSON matching:\n"
        '{"found": true/false, "element_id": <int or null>, "confidence": 0.0-1.0, "label": "short name"}\n'
        "Pick the exact numeric element_id shown inside [id] brackets on the screenshot. "
        "Do NOT guess raw pixel coordinates. Return found=false and element_id=null if no boxed element covers the target (e.g. a custom canvas region)."
    )

    ann_bytes = base64.b64decode(parsed.annotated_image_base64) if parsed.annotated_image_base64 else frame.jpeg_bytes
    chosen_id: int | None = None
    data: dict[str, Any] = {}
    try:
        if use_ollama:
            async with httpx.AsyncClient(timeout=35.0) as http:
                resp = await http.post(
                    f"{s.ollama_base_url.rstrip('/')}/api/generate",
                    json={
                        "model": s.ollama_model,
                        "prompt": prompt,
                        "images": [base64.b64encode(ann_bytes).decode("ascii")],
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                data = _extract_json(resp.json().get("response", ""))
        else:
            client = config_manager.get_client()
            model_name = s.planner_model if s.planner_model not in {"ollama", "demo"} else "gemini-2.5-flash"
            cfg_kwargs: dict[str, Any] = {
                "temperature": 0.05,
                "response_mime_type": "application/json",
            }
            if model_name.startswith("gemini-2.5"):
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=ann_bytes, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(**cfg_kwargs),
                ),
                timeout=12.0,
            )
            data = _extract_json(response.text or "{}")

        if data.get("found") and data.get("element_id") is not None:
            cand = int(data["element_id"])
            if cand in parsed.elements_map:
                chosen_id = cand
    except Exception as exc:
        logger.warning("ID grounding LLM call failed (%s), trying local label match", exc)
        local_match = match_element_from_observation(
            cleaned,
            {
                "elements": parsed.elements,
                "elements_map": {str(k): v.to_dict() for k, v in parsed.elements_map.items()},
            },
        )
        if local_match is not None and int(local_match.get("id", -1)) in parsed.elements_map:
            chosen_id = int(local_match["id"])

    if chosen_id is not None:
        el = parsed.elements_map[chosen_id]
        gx, gy, gbbox = local_box_to_global(el.bbox, rect)
        return GroundedTarget(
            found=True,
            x=gx,
            y=gy,
            bbox=gbbox,
            confidence=float(data.get("confidence", el.confidence) or el.confidence),
            label=str(data.get("label") or el.label or el.ocr_text or el.icon_description or target_description),
            source="omniparser_v2",
            element_id=chosen_id,
            capture_rect=rect.to_dict(),
            screen_width=frame.width,
            screen_height=frame.height,
        )

    # Custom canvas / unboxed region fallback
    return await _fallback_coordinate_grounding(target_description, frame, use_ollama)


async def locate_and_click(
    target_description: str,
    action: str = "click",
    mode: str | None = None,
    target_id: str | None = None,
    retry_on_fail: bool = True,
) -> dict[str, Any]:
    """ID-based Locate -> 300ms Reticle -> Global CaptureRect Click -> Next-Frame Inference Verification + Retry."""
    from yoo_brain.engine import event_hub
    from yoo_brain.verifier import verify_action_with_inference

    safety_controller.reset()
    active_mode = mode or config_manager.settings.execution_mode
    before_frame = await asyncio.to_thread(screen_stream.capture, 1920, 92, True, target_id, True)
    grounded = await locate_element_by_som_id(
        target_description,
        frame=before_frame,
        target_id=target_id,
        use_cached_obs=True,
    )
    if not grounded.found:
        return {
            "ok": False,
            "mode": active_mode,
            "verified": False,
            "error": f'Target "{target_description}" not found in {before_frame.capture_rect.label if before_frame.capture_rect else "target"}.',
            "capture_rect": before_frame.capture_rect.to_dict() if before_frame.capture_rect else None,
        }

    before_obs = get_last_observation(max_age_seconds=5.0)
    if before_obs is None:
        before_obs = await observe_screen(
            max_captions=14,
            save_annotated=False,
            use_omniparser=omniparser_available(),
            target_id=target_id,
            frame=before_frame,
        )

    await event_hub.emit(
        {
            "type": "reticle",
            "mode": active_mode,
            "x": grounded.x,
            "y": grounded.y,
            "bbox": grounded.bbox,
            "label": (
                f"[{grounded.element_id}] {grounded.label}" if grounded.element_id is not None else grounded.label
            ),
            "duration_ms": 300,
        }
    )

    if active_mode == "dry_run" or active_mode == "guide":
        dry_res = await execute_gui_action({"action": "move", "x": grounded.x, "y": grounded.y, "dry_run": True})
        ver = await verify_action_with_inference(
            instruction=target_description,
            action_desc=f'{action} "{target_description}"',
            op=action,
            mode=active_mode,
            action_result=dry_res,
            before_frame=before_frame,
            before_obs=before_obs,
            after_frame=before_frame,
            after_obs=before_obs,
            target_label=grounded.label,
            element_id=grounded.element_id,
        )
        return {
            "ok": True,
            "mode": active_mode,
            "simulated": True,
            "target": grounded.to_dict(),
            "actuation": dry_res,
            "verified": ver.verified,
            "verified_changed": False,
            "verification": ver.to_dict(),
        }

    max_attempts = 1 if action in {"hover", "move"} else (2 if retry_on_fail else 1)
    op = action if action in {"click", "double_click", "right_click", "hover", "move"} else "click"
    last_act_res: dict[str, Any] = {}
    last_ver_dict: dict[str, Any] = {}
    verified = False
    page_changed = False

    for attempt in range(1, max_attempts + 1):
        try:
            from perception.shadow_grounder import shadow_grounder as _sg

            _prev_fid = _sg.latest_dirty_frame_id() if _sg.is_running() else None
        except Exception:
            _prev_fid = None

        await _wait_after_action_settle(prev_frame_id=_prev_fid, timeout_ms=100.0 if op in {"hover", "move"} else 150.0)
        if safety_controller.is_killed or safety_controller.human_takeover:
            return {"ok": False, "mode": active_mode, "verified": False, "error": f"Aborted before {op}."}

        act_payload: dict[str, Any] = {"action": op, "x": grounded.x, "y": grounded.y}
        if op in {"hover", "move"}:
            act_payload["smooth"] = True
        clearance = SafetyClearance(
            source="locate_and_click",
            action=op,
            epoch=0,
            tier=1,
            allowed=True,
            reason="post-safety-check",
        )
        last_act_res = await execute_gui_action(act_payload, clearance=clearance)
        await _wait_after_action_settle(prev_frame_id=_prev_fid, timeout_ms=150.0)

        after_frame = await asyncio.to_thread(screen_stream.capture, 1920, 92, True, target_id, True)
        after_obs = await observe_screen(
            max_captions=14,
            save_annotated=True,
            use_omniparser=omniparser_available(),
            target_id=target_id,
            frame=after_frame,
        )
        ver = await verify_action_with_inference(
            instruction=target_description,
            action_desc=f'{op} [{grounded.element_id}] "{grounded.label}" ({grounded.x},{grounded.y})'
            if grounded.element_id is not None
            else f'{op} "{grounded.label}" ({grounded.x},{grounded.y})',
            op=op,
            mode=active_mode,
            action_result=last_act_res,
            before_frame=before_frame,
            before_obs=before_obs,
            after_frame=after_frame,
            after_obs=after_obs,
            target_label=grounded.label,
            element_id=grounded.element_id,
        )
        verified = ver.verified
        page_changed = ver.page_changed
        last_ver_dict = ver.to_dict()
        await event_hub.emit(
            {
                "type": "action_step",
                "stage": "verify",
                "message": (
                    f"[Locate&Click #{attempt}] {'VERIFIED' if ver.verified else 'UNVERIFIED'}: {ver.evidence}"
                ),
                "detail": {"verification": last_ver_dict, "attempt": attempt},
            }
        )

        if ver.verified or attempt >= max_attempts or safety_controller.is_killed or safety_controller.human_takeover:
            break

        # Retry on fresh AFTER inference
        before_frame = after_frame
        before_obs = after_obs
        retry_hint = f"{target_description} ({ver.correction_hint})" if ver.correction_hint else target_description
        regrounded = await locate_element_by_som_id(retry_hint, frame=before_frame, target_id=target_id, use_cached_obs=True)
        if not regrounded.found:
            regrounded = await locate_element_by_som_id(target_description, frame=before_frame, target_id=target_id, use_cached_obs=True)
        if not regrounded.found:
            break
        grounded = regrounded
        await event_hub.emit(
            {
                "type": "reticle",
                "mode": active_mode,
                "x": grounded.x,
                "y": grounded.y,
                "bbox": grounded.bbox,
                "label": f"RETRY [{grounded.element_id}] {grounded.label}" if grounded.element_id is not None else f"RETRY {grounded.label}",
                "duration_ms": 300,
            }
        )

    return {
        "ok": bool(last_act_res.get("ok")),
        "mode": active_mode,
        "target": grounded.to_dict(),
        "actuation": last_act_res,
        "verified": verified,
        "verified_changed": verified or page_changed,
        "verification": last_ver_dict,
    }


async def hybrid_find(
    target: str,
    frame: ScreenFrame | None = None,
    target_id: str | None = None,
    skip_shadow: bool = False,
) -> GroundedTarget:
    """Locate a UI element using Accessibility Tree -> OmniParser v2 Set-of-Mark ID -> UI-TARS / Vision fallback."""
    cleaned = target.strip()
    m_direct = _SOM_ID_RE.match(cleaned)

    # Step 0: O(1) Background ShadowGrounder SoM ring buffer (skipped in background mode to preserve A11y handles)
    if not skip_shadow:
        shadow_hit = _lookup_shadow_grounder(m_direct.group(1) if m_direct else cleaned, frame=frame)
        if shadow_hit is not None:
            return shadow_hit

    # Step 1: OS Accessibility Tree (skip if caller requested explicit Set-of-Mark ID like [3]/#3)
    if not m_direct:
        a11y_match = await asyncio.to_thread(a11y_engine.find_element, cleaned)
        if a11y_match is not None:
            return GroundedTarget(
                found=True,
                x=a11y_match.x,
                y=a11y_match.y,
                bbox=a11y_match.bbox,
                confidence=0.98,
                label=a11y_match.name,
                source="a11y",
                screen_width=frame.width if frame else 1920,
                screen_height=frame.height if frame else 1080,
                capture_rect=frame.capture_rect.to_dict() if frame and frame.capture_rect else None,
                a11y_match=a11y_match,
            )

    # Step 2: Capture locked target if not provided
    if frame is None:
        try:
            frame = await asyncio.to_thread(screen_stream.capture, 1920, 92, True, target_id, True)
        except Exception as exc:
            logger.warning("Capture failed during hybrid_find(%r): %s", target, exc)
            s_err = config_manager.settings
            if s_err.provider_mode == "demo" or s_err.planner_model == "demo":
                fallback_mon = MonitorInfo(0, 0, 1920, 1080, 1.0)
                cx, cy, bbox = norm_to_physical([460, 420, 540, 580], fallback_mon)
                return GroundedTarget(
                    found=True,
                    x=cx,
                    y=cy,
                    bbox=bbox,
                    confidence=0.5,
                    label=target,
                    source="demo",
                    screen_width=1920,
                    screen_height=1080,
                )
            return GroundedTarget(
                found=False,
                x=0,
                y=0,
                bbox={"left": 0, "top": 0, "width": 0, "height": 0},
                confidence=0.0,
                label=target,
                source="capture_error",
                screen_width=0,
                screen_height=0,
            )

    s = config_manager.settings
    use_demo = s.provider_mode == "demo" or s.planner_model == "demo"
    if use_demo:
        cx, cy, bbox = norm_to_physical([455, 425, 525, 575], frame.monitor, capture_rect=frame.capture_rect)
        return GroundedTarget(
            found=True,
            x=cx,
            y=cy,
            bbox=bbox,
            confidence=0.92,
            label=target,
            source="demo",
            capture_rect=frame.capture_rect.to_dict() if frame.capture_rect else None,
            screen_width=frame.width,
            screen_height=frame.height,
        )

    backend = s.grounding_backend
    if backend in ("auto", "omniparser") and omniparser_v2.is_ready():
        return await locate_element_by_som_id(cleaned, frame=frame, target_id=target_id, use_cached_obs=True)

    if backend == "ui_tars":
        try:
            ut_res = await query_ui_tars_grounding(cleaned, frame)
            if ut_res.get("ok") and "x" in ut_res and "y" in ut_res:
                rect = frame.capture_rect
                ox = rect.left if rect else frame.monitor.left
                oy = rect.top if rect else frame.monitor.top
                cx = ox + int(ut_res["x"])
                cy = oy + int(ut_res["y"])
                return GroundedTarget(
                    found=True,
                    x=cx,
                    y=cy,
                    bbox={"left": cx - 18, "top": cy - 18, "width": 36, "height": 36},
                    confidence=0.85,
                    label=cleaned,
                    source="ui_tars",
                    capture_rect=rect.to_dict() if rect else None,
                    screen_width=frame.width,
                    screen_height=frame.height,
                )
        except Exception:
            pass

    use_ollama = s.provider_mode == "ollama" or s.planner_model == "ollama"
    return await _fallback_coordinate_grounding(cleaned, frame, use_ollama)
