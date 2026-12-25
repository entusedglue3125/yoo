"""Step-by-step Before-vs-After screen inference comparator for Yoo's feedback loop."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx
from google.genai import types
from PIL import Image, ImageDraw

from yoo_brain.config import config_manager
from yoo_brain.perception import format_elements_for_prompt
from yoo_brain.screen import ScreenFrame, compute_thumbnail_mad

logger = logging.getLogger("yoo_brain.verifier")

_NON_VISUAL_SUCCESS_OPS = {"wait", "say", "guide", "find", "done", "note", "fetch"}
_CLIPBOARD_ONLY_KEYS = {"c", "x", "insert"}
_BROWSER_SUFFIX_RE = re.compile(r"\s*[-|—]\s*(?:brave|google chrome|chrome|chromium|firefox|edge|safari|arc|vivaldi|opera).*$", re.IGNORECASE)


def check_destination_mismatch(instruction: str, active_window: str) -> str | None:
    """Detect when a navigation/destination goal lands only on a generic site home page."""
    instr_low = (instruction or "").strip().lower()
    win_raw = (active_window or "").strip()
    if not instr_low or not win_raw:
        return None
    win_core = _BROWSER_SUFFIX_RE.sub("", win_raw).strip().lower()

    checks: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...] = (
        ("repositories", ("repositor", "repos", "repo"), "github", ("repositor", "your repositories", "/")),
        ("playlist", ("playlist",), "youtube", ("playlist",)),
        ("search results", ("search", "latest video", "play the", "results"), "youtube", ("youtube",)),
        ("profile", ("profile",), "github", ("profile", "overview", "/")),
        ("settings", ("settings",), "github", ("settings",)),
        ("notifications", ("notifications",), "github", ("notifications",)),
    )
    for label, instr_tokens, site, required_win_tokens in checks:
        if site in win_core and any(tok in instr_low for tok in instr_tokens):
            # Only flag generic root titles like "GitHub" or "YouTube" (no subpath/destination token)
            is_generic_root = win_core == site
            if label == "search results":
                if is_generic_root and any(t in instr_low for t in ("search", "latest video", "play the", "results")):
                    return (
                        f"Destination mismatch: requested {label}, but active window is still generic "
                        f"'{win_raw}' instead of results/video page."
                    )
                continue
            if is_generic_root and not any(rt in win_core for rt in required_win_tokens):
                return (
                    f"Destination mismatch: requested {label}, but active window is still generic "
                    f"'{win_raw}'."
                )
    return None


def _is_retryable_model_error(exc: Exception) -> bool:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return True
    msg = str(exc).upper()
    return "503" in msg or "UNAVAILABLE" in msg or "DEADLINE" in msg or "TIMEOUT" in msg


def _verifier_model_candidates(primary: str) -> list[str]:
    candidates: list[str] = []
    for m in (primary, "gemini-2.5-flash", "gemini-3.5-flash-lite"):
        if m and m not in {"ollama", "demo"} and m not in candidates:
            candidates.append(m)
    return candidates or ["gemini-2.5-flash"]


@dataclass
class StepVerification:
    """Result of comparing exact pre-action inference against next-frame post-action inference."""

    verified: bool
    confidence: float
    method: str
    evidence: str
    page_changed: bool = False
    should_retry: bool = False
    correction_hint: str = ""
    before_summary: dict[str, Any] = field(default_factory=dict)
    after_summary: dict[str, Any] = field(default_factory=dict)
    diff: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "confidence": round(float(self.confidence), 3),
            "method": self.method,
            "evidence": self.evidence,
            "page_changed": self.page_changed,
            "should_retry": self.should_retry,
            "correction_hint": self.correction_hint,
            "before_summary": self.before_summary,
            "after_summary": self.after_summary,
            "diff": self.diff,
        }


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                pass
    return {}


def _detect_image_mime(data: bytes) -> str:
    """Detect PNG/WebP/JPEG MIME type from image magic bytes."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _element_text_key(el: dict[str, Any]) -> str:
    ocr_t = str(el.get("ocr_text") or "").strip()
    icon_d = str(el.get("icon_description") or "").strip()
    lbl = str(el.get("label") or "").strip()
    text = (ocr_t or icon_d or lbl).lower()
    return re.sub(r"\s+", " ", text)[:48]


def _element_signature(el: dict[str, Any]) -> tuple[str, int, int]:
    """Build a coarse spatial+text signature so slight pixel jitter matches cleanly."""
    text = _element_text_key(el)
    c = el.get("center") or {}
    # Bucket into 24px grid cells to tolerate minor caret/hover shifts
    bx = int(c.get("x", 0)) // 24
    by = int(c.get("y", 0)) // 24
    return (text, bx, by)


def _compute_local_mad(
    before_bytes: bytes,
    after_bytes: bytes,
    *,
    bbox: dict[str, Any] | None = None,
    coords: tuple[int, int] | None = None,
    capture_rect: dict[str, Any] | None = None,
    pad: int = 64,
) -> float | None:
    """Compute Mean Absolute Difference localized around a target bbox/coordinate."""
    if not bbox and not coords:
        return None
    try:
        b_im = Image.open(io.BytesIO(before_bytes)).convert("L")
        a_im = Image.open(io.BytesIO(after_bytes)).convert("L")
        if b_im.size != a_im.size:
            a_im = a_im.resize(b_im.size, Image.Resampling.BILINEAR)
        w, h = b_im.size
        ox = int((capture_rect or {}).get("left", 0) or 0)
        oy = int((capture_rect or {}).get("top", 0) or 0)
        rw = float((capture_rect or {}).get("width", w) or w)
        rh = float((capture_rect or {}).get("height", h) or h)
        sx = w / max(1.0, rw)
        sy = h / max(1.0, rh)
        if isinstance(bbox, dict) and bbox.get("width") and bbox.get("height"):
            x1 = int((float(bbox.get("left", 0)) - ox) * sx) - pad
            y1 = int((float(bbox.get("top", 0)) - oy) * sy) - pad
            x2 = int((float(bbox.get("left", 0)) + float(bbox.get("width", 0)) - ox) * sx) + pad
            y2 = int((float(bbox.get("top", 0)) + float(bbox.get("height", 0)) - oy) * sy) + pad
        elif coords is not None:
            cx = int((float(coords[0]) - ox) * sx)
            cy = int((float(coords[1]) - oy) * sy)
            x1, y1, x2, y2 = cx - pad, cy - pad, cx + pad, cy + pad
        else:
            return None
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        b_crop = b_im.crop((x1, y1, x2, y2)).resize((48, 48), Image.Resampling.BOX)
        a_crop = a_im.crop((x1, y1, x2, y2)).resize((48, 48), Image.Resampling.BOX)
        return float(compute_thumbnail_mad(b_crop, a_crop))
    except Exception:
        return None


def _format_diff_item(el: dict[str, Any]) -> str:
    ocr_t = str(el.get("ocr_text") or "").strip()
    icon_d = str(el.get("icon_description") or "").strip()
    desc = (ocr_t or icon_d or str(el.get("label") or "")).replace("\n", " ").strip()[:48]
    c = el.get("center") or {}
    return f"[{el.get('id')}] {desc!r} @ ({c.get('x')},{c.get('y')})"


def summarize_page_inference(
    frame: ScreenFrame | None,
    observation: dict[str, Any] | None,
    target_label: str | None = None,
    element_id: int | None = None,
) -> dict[str, Any]:
    """Summarize exact current-page inference considered before or observed after an action."""
    obs = observation or {}
    win = str(obs.get("active_window") or (frame.active_window if frame else "") or "desktop")
    rect = obs.get("capture_rect") or (frame.capture_rect.to_dict() if frame and frame.capture_rect else None)
    elements = obs.get("elements") or []
    summary: dict[str, Any] = {
        "active_window": win,
        "element_count": int(obs.get("element_count", len(elements)) or 0),
        "capture_rect": rect,
        "cursor": obs.get("cursor"),
        "detector_version": obs.get("detector_version") or "none",
    }
    if target_label or element_id is not None:
        summary["target_considered"] = {
            "element_id": element_id,
            "label": target_label or (f"[{element_id}]" if element_id is not None else ""),
        }
    return summary


def _mask_hud_regions(thumb: Image.Image) -> Image.Image:
    """Zero out top clock/panel strip, top-center notch HUD, and bottom floating-bar regions."""
    w, h = thumb.size
    masked = thumb.copy()
    draw = ImageDraw.Draw(masked)
    # Row 0: top clock/panel strip
    draw.rectangle((0, 0, w - 1, 0), fill=0)
    # Top-center notch region: [0:3, int(64*0.28):int(64*0.72)]
    draw.rectangle((int(w * 0.28), 0, int(w * 0.72) - 1, min(h - 1, 2)), fill=0)
    # Bottom floating-bar region: [int(36*0.76):, int(64*0.22):int(64*0.78)]
    draw.rectangle((int(w * 0.22), int(h * 0.76), int(w * 0.78) - 1, h - 1), fill=0)
    return masked


def annotate_pointer_marker(image_bytes: bytes, x_norm: float, y_norm: float) -> bytes:
    """Draw a small white-outlined red crosshair at normalized (x_norm, y_norm) on a copy of image_bytes."""
    with Image.open(io.BytesIO(image_bytes)) as raw_im:
        fmt = (raw_im.format or "JPEG").upper()
        im = raw_im.convert("RGB").copy()
        w, h = im.size
        cx = int(round(max(0.0, min(1.0, float(x_norm))) * max(1, w - 1)))
        cy = int(round(max(0.0, min(1.0, float(y_norm))) * max(1, h - 1)))
        draw = ImageDraw.Draw(im)
        rad = max(6, min(14, min(w, h) // 48))
        arm = rad + 6
        # White outline for contrast on dark backgrounds
        draw.ellipse((cx - rad - 1, cy - rad - 1, cx + rad + 1, cy + rad + 1), outline=(255, 255, 255), width=2)
        draw.line((cx - arm - 1, cy, cx + arm + 1, cy), fill=(255, 255, 255), width=4)
        draw.line((cx, cy - arm - 1, cx, cy + arm + 1), fill=(255, 255, 255), width=4)
        # Red crosshair
        draw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), outline=(255, 32, 32), width=2)
        draw.line((cx - arm, cy, cx + arm, cy), fill=(255, 32, 32), width=2)
        draw.line((cx, cy - arm, cx, cy + arm), fill=(255, 32, 32), width=2)
        draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(255, 32, 32))
        buf = io.BytesIO()
        if fmt == "PNG":
            im.save(buf, format="PNG")
        else:
            im.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def _extract_click_norm_coords(
    op: str,
    action_result: dict[str, Any],
    before_frame: ScreenFrame | None,
    before_obs: dict[str, Any] | None,
) -> tuple[float, float] | None:
    if op not in {"click", "double_click", "right_click"}:
        return None
    target_meta = action_result.get("target") if isinstance(action_result.get("target"), dict) else None
    raw_x = target_meta.get("x") if target_meta and "x" in target_meta else action_result.get("x")
    raw_y = target_meta.get("y") if target_meta and "y" in target_meta else action_result.get("y")
    if raw_x is None or raw_y is None:
        return None
    try:
        x = float(raw_x)
        y = float(raw_y)
    except (TypeError, ValueError):
        return None
    rect = (before_obs or {}).get("capture_rect") or (
        before_frame.capture_rect.to_dict() if before_frame and before_frame.capture_rect else None
    )
    if isinstance(rect, dict) and rect.get("width") and rect.get("height"):
        ox = float(rect.get("left", 0))
        oy = float(rect.get("top", 0))
        w = float(rect["width"])
        h = float(rect["height"])
        return (max(0.0, min(1.0, (x - ox) / w)), max(0.0, min(1.0, (y - oy) / h)))
    sw = float((target_meta or {}).get("screen_width") or (before_frame.width if before_frame else 0) or 0)
    sh = float((target_meta or {}).get("screen_height") or (before_frame.height if before_frame else 0) or 0)
    if sw > 0 and sh > 0:
        return (max(0.0, min(1.0, x / sw)), max(0.0, min(1.0, y / sh)))
    return None


def compute_inference_diff(
    before_frame: ScreenFrame | None,
    before_obs: dict[str, Any] | None,
    after_frame: ScreenFrame | None,
    after_obs: dict[str, Any] | None,
    target_label: str | None = None,
    element_id: int | None = None,
    target_bbox: dict[str, Any] | None = None,
    target_coords: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compute structural UI-element and visual MAD diff between two consecutive inferences."""
    b_obs = before_obs or {}
    a_obs = after_obs or {}

    before_win = str(b_obs.get("active_window") or (before_frame.active_window if before_frame else "") or "desktop")
    after_win = str(a_obs.get("active_window") or (after_frame.active_window if after_frame else "") or "desktop")
    window_changed = bool(before_win and after_win and before_win != after_win)

    mad_score = 0.0
    local_mad_score: float | None = None
    if before_frame is not None and after_frame is not None and before_frame is not after_frame:
        if before_frame.jpeg_bytes and after_frame.jpeg_bytes:
            try:
                b_thumb = _mask_hud_regions(
                    Image.open(io.BytesIO(before_frame.jpeg_bytes)).convert("L").resize((64, 36), Image.Resampling.BOX)
                )
                a_thumb = _mask_hud_regions(
                    Image.open(io.BytesIO(after_frame.jpeg_bytes)).convert("L").resize((64, 36), Image.Resampling.BOX)
                )
                mad_score = float(compute_thumbnail_mad(b_thumb, a_thumb))
            except Exception:
                mad_score = float(after_frame.mad_score)
            rect = b_obs.get("capture_rect") or (
                before_frame.capture_rect.to_dict() if before_frame.capture_rect else None
            )
            local_mad_score = _compute_local_mad(
                before_frame.jpeg_bytes,
                after_frame.jpeg_bytes,
                bbox=target_bbox,
                coords=target_coords,
                capture_rect=rect,
            )
        else:
            mad_score = float(after_frame.mad_score)
    elif after_frame is not None and before_frame is not after_frame:
        mad_score = float(after_frame.mad_score)

    if local_mad_score is not None:
        pixel_changed = local_mad_score >= 1.5 or mad_score >= 2.5
    else:
        pixel_changed = mad_score >= 2.0

    b_els: list[dict[str, Any]] = list(b_obs.get("elements") or [])
    a_els: list[dict[str, Any]] = list(a_obs.get("elements") or [])

    b_sig_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    for el in b_els:
        b_sig_map.setdefault(_element_signature(el), el)

    a_sig_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    for el in a_els:
        a_sig_map.setdefault(_element_signature(el), el)

    b_sigs = set(b_sig_map.keys())
    a_sigs = set(a_sig_map.keys())

    # Match with spatial tolerance so 1px jitter across a 24px cell boundary does not flicker
    def _matches_any_with_tolerance(el: dict[str, Any], candidates: dict[str, list[tuple[int, int]]]) -> bool:
        key = _element_text_key(el)
        pts = candidates.get(key)
        if not pts:
            return False
        c = el.get("center") or {}
        cx, cy = int(c.get("x", 0)), int(c.get("y", 0))
        return any(abs(cx - px) <= 24 and abs(cy - py) <= 24 for px, py in pts)

    b_centers_by_text: dict[str, list[tuple[int, int]]] = {}
    for el in b_sig_map.values():
        c = el.get("center") or {}
        b_centers_by_text.setdefault(_element_text_key(el), []).append((int(c.get("x", 0)), int(c.get("y", 0))))

    a_centers_by_text: dict[str, list[tuple[int, int]]] = {}
    for el in a_sig_map.values():
        c = el.get("center") or {}
        a_centers_by_text.setdefault(_element_text_key(el), []).append((int(c.get("x", 0)), int(c.get("y", 0))))

    added_sigs = [
        s for s, el in a_sig_map.items()
        if s not in b_sigs and not _matches_any_with_tolerance(el, b_centers_by_text)
    ]
    removed_sigs = [
        s for s, el in b_sig_map.items()
        if s not in a_sigs and not _matches_any_with_tolerance(el, a_centers_by_text)
    ]
    union_count = len(b_sigs | a_sigs)
    if union_count == 0:
        overlap_ratio = 1.0
    else:
        matched_count = len(b_sigs) - len(removed_sigs)
        overlap_ratio = round(max(0, min(union_count, matched_count)) / float(union_count), 3)

    added_elements = [_format_diff_item(a_sig_map[s]) for s in added_sigs[:15]]
    removed_elements = [_format_diff_item(b_sig_map[s]) for s in removed_sigs[:15]]
    elements_changed = bool(added_sigs or removed_sigs or abs(len(b_els) - len(a_els)) >= 2)

    target_present_before = False
    target_present_after = False
    if element_id is not None:
        b_map = b_obs.get("elements_map") or {}
        target_el = b_map.get(str(element_id)) or b_map.get(element_id)
        if isinstance(target_el, dict):
            target_present_before = True
            sig = _element_signature(target_el)
            target_present_after = sig in a_sigs or _matches_any_with_tolerance(target_el, a_centers_by_text)
    elif target_label:
        needle = target_label.strip().lower()
        if needle:
            target_present_before = any(
                needle in str(e.get("label") or e.get("ocr_text") or e.get("icon_description") or "").lower()
                for e in b_els
            )
            target_present_after = any(
                needle in str(e.get("label") or e.get("ocr_text") or e.get("icon_description") or "").lower()
                for e in a_els
            )

    return {
        "before_window": before_win,
        "after_window": after_win,
        "window_changed": window_changed,
        "mad_score": round(mad_score, 2),
        "local_mad_score": round(local_mad_score, 2) if local_mad_score is not None else None,
        "pixel_changed": pixel_changed,
        "before_count": len(b_els),
        "after_count": len(a_els),
        "count_delta": len(a_els) - len(b_els),
        "overlap_ratio": overlap_ratio,
        "added_count": len(added_sigs),
        "removed_count": len(removed_sigs),
        "added_elements": added_elements,
        "removed_elements": removed_elements,
        "elements_changed": elements_changed,
        "target_present_before": target_present_before,
        "target_present_after": target_present_after,
    }


def _observation_image_bytes(
    frame: ScreenFrame | None,
    obs: dict[str, Any] | None,
    *,
    prefer_raw: bool = True,
) -> bytes | None:
    """Return image bytes for verification. Defaults to raw frame bytes to avoid OmniParser box false diffs."""
    if prefer_raw and frame is not None and frame.jpeg_bytes:
        return frame.jpeg_bytes
    if obs and isinstance(obs.get("annotated_image_base64"), str) and obs["annotated_image_base64"]:
        try:
            return base64.b64decode(obs["annotated_image_base64"])
        except Exception:
            pass
    if frame is not None and frame.jpeg_bytes:
        return frame.jpeg_bytes
    return None


def _is_clipboard_hotkey(op: str, action_desc: str, keys: list[str] | None) -> bool:
    if op == "copy_text":
        return True
    if op == "press" and keys:
        norm = [str(k).lower() for k in keys]
        if any(m in norm for m in ("ctrl", "control", "super")) and any(k in norm for k in _CLIPBOARD_ONLY_KEYS):
            return True
    return op == "press" and ("ctrl+c" in action_desc.lower() or "ctrl+x" in action_desc.lower())


def _deterministic_verify(
    *,
    op: str,
    action_desc: str,
    diff: dict[str, Any],
    before_summary: dict[str, Any],
    after_summary: dict[str, Any],
    keys: list[str] | None = None,
) -> StepVerification:
    win_chg = bool(diff.get("window_changed"))
    el_chg = bool(diff.get("elements_changed"))
    pix_chg = bool(diff.get("pixel_changed"))
    mad = float(diff.get("mad_score", 0.0) or 0.0)

    if _is_clipboard_hotkey(op, action_desc, keys):
        clip_changed = diff.get("clipboard_changed")
        if clip_changed is True:
            ok = True
            conf = 0.9
            ev = "Clipboard content changed after copy action."
        elif clip_changed is False:
            ok = False
            conf = 0.8
            ev = "Clipboard content did not change after copy action."
        else:
            ok = bool(win_chg or el_chg or pix_chg)
            conf = 0.72 if ok else 0.55
            ev = (
                f"Clipboard action showed screen delta (MAD={mad:.1f}, added={diff.get('added_count', 0)})."
                if ok
                else f"No clipboard verification or visible delta detected after '{action_desc}' (MAD={mad:.1f})."
            )
        return StepVerification(
            verified=ok,
            confidence=conf,
            method="structural_diff",
            evidence=ev,
            page_changed=win_chg or el_chg,
            should_retry=not ok,
            correction_hint="" if ok else "Confirm text is selected before pressing copy.",
            before_summary=before_summary,
            after_summary=after_summary,
            diff=diff,
        )

    if op in {"hover", "move"}:
        hover_revealed = bool(el_chg or pix_chg or mad >= 0.8)
        return StepVerification(
            verified=hover_revealed,
            confidence=0.86 if hover_revealed else 0.55,
            method="hover_reobserve",
            evidence=(
                f"Hover completed and revealed UI changes (MAD={mad:.1f}, +{diff.get('added_count', 0)} elements)."
                if hover_revealed
                else f"No visible hover delta detected after '{action_desc}' (MAD={mad:.1f})."
            ),
            page_changed=hover_revealed,
            should_retry=not hover_revealed,
            correction_hint="" if hover_revealed else "Target did not show a hover state or reveal a menu; re-check coordinates.",
            before_summary=before_summary,
            after_summary=after_summary,
            diff=diff,
        )

    verified = win_chg or el_chg or pix_chg
    page_changed = win_chg or el_chg or mad >= 4.0

    if verified:
        reasons: list[str] = []
        if win_chg:
            reasons.append(f"window changed ({diff.get('before_window')} -> {diff.get('after_window')})")
        if el_chg:
            reasons.append(
                f"elements delta +{diff.get('added_count', 0)}/-{diff.get('removed_count', 0)}"
            )
        if pix_chg and not reasons:
            reasons.append(f"screen delta MAD={mad:.1f}")
        evidence = "Verified via next-frame diff: " + ", ".join(reasons) + "."
        hint = ""
    else:
        evidence = (
            f"No visible or UI-element change detected after '{action_desc}' "
            f"(window={diff.get('after_window')}, MAD={mad:.1f}, overlap={diff.get('overlap_ratio')})."
        )
        hint = f"Target UI stayed identical after '{action_desc}'; verify focus/target coordinates or retry on an updated element."

    return StepVerification(
        verified=verified,
        confidence=0.82 if verified else 0.78,
        method="structural_diff",
        evidence=evidence,
        page_changed=page_changed,
        should_retry=not verified,
        correction_hint=hint,
        before_summary=before_summary,
        after_summary=after_summary,
        diff=diff,
    )


async def verify_action_with_inference(
    *,
    instruction: str,
    action_desc: str,
    op: str,
    mode: str,
    action_result: dict[str, Any],
    before_frame: ScreenFrame | None,
    before_obs: dict[str, Any] | None,
    after_frame: ScreenFrame | None,
    after_obs: dict[str, Any] | None,
    target_label: str | None = None,
    element_id: int | None = None,
    keys: list[str] | None = None,
) -> StepVerification:
    """Compare BEFORE page inference + action vs AFTER next-image inference to confirm completion."""
    target_meta = action_result.get("target") if isinstance(action_result.get("target"), dict) else None
    t_bbox = target_meta.get("bbox") if isinstance(target_meta, dict) and isinstance(target_meta.get("bbox"), dict) else None
    t_coords: tuple[int, int] | None = None
    if isinstance(target_meta, dict) and "x" in target_meta and "y" in target_meta:
        try:
            t_coords = (int(target_meta["x"]), int(target_meta["y"]))
        except (TypeError, ValueError):
            t_coords = None
    elif "x" in action_result and "y" in action_result:
        try:
            t_coords = (int(action_result["x"]), int(action_result["y"]))
        except (TypeError, ValueError):
            t_coords = None

    before_summary = summarize_page_inference(before_frame, before_obs, target_label=target_label, element_id=element_id)
    after_summary = summarize_page_inference(after_frame, after_obs)
    diff = compute_inference_diff(
        before_frame,
        before_obs,
        after_frame,
        after_obs,
        target_label=target_label,
        element_id=element_id,
        target_bbox=t_bbox,
        target_coords=t_coords,
    )
    if "clipboard_changed" in action_result:
        diff["clipboard_changed"] = action_result["clipboard_changed"]

    if action_result.get("ok") is False:
        err = str(action_result.get("error") or f"Action '{action_desc}' returned failure.")
        return StepVerification(
            verified=False,
            confidence=0.98,
            method="action_error",
            evidence=err,
            page_changed=bool(diff.get("window_changed") or diff.get("elements_changed")),
            should_retry=True,
            correction_hint=f"Fix execution error ({err}) and retry using the latest screen state.",
            before_summary=before_summary,
            after_summary=after_summary,
            diff=diff,
        )

    if op == "answer":
        sources = action_result.get("sources") or []
        notes = action_result.get("notes") or {}
        has_evidence = bool(sources) or bool(notes)
        return StepVerification(
            verified=has_evidence,
            confidence=0.95 if has_evidence else 0.4,
            method="research_synthesis" if has_evidence else "research_unbacked",
            evidence=(
                "Synthesized final answer backed by fetched notes/sources."
                if has_evidence
                else "Final answer lacked supporting sources or notes."
            ),
            page_changed=False,
            should_retry=not has_evidence,
            before_summary=before_summary,
            after_summary=after_summary,
            diff=diff,
        )

    if mode in {"dry_run", "guide"} or op in _NON_VISUAL_SUCCESS_OPS:
        return StepVerification(
            verified=True,
            confidence=1.0,
            method="simulated",
            evidence=f"Non-mutating or {mode} step recorded.",
            page_changed=False,
            should_retry=False,
            before_summary=before_summary,
            after_summary=after_summary,
            diff=diff,
        )

    s = config_manager.settings
    before_img = _observation_image_bytes(before_frame, before_obs)
    after_img = _observation_image_bytes(after_frame, after_obs)

    # Strictly AFTER compute_inference_diff: annotate click target on a copy for the VLM verifier.
    if after_img is not None:
        click_norm = _extract_click_norm_coords(op, action_result, before_frame, before_obs)
        if click_norm is not None:
            try:
                after_img = annotate_pointer_marker(after_img, click_norm[0], click_norm[1])
            except Exception as exc:
                logger.debug("Pointer marker annotation skipped: %s", exc)

    if s.provider_mode == "demo" or before_img is None or after_img is None:
        return _deterministic_verify(
            op=op,
            action_desc=action_desc,
            diff=diff,
            before_summary=before_summary,
            after_summary=after_summary,
            keys=keys,
        )

    before_elements_txt = format_elements_for_prompt(before_obs, limit=60) or "(no Set-of-Mark elements)"
    after_elements_txt = format_elements_for_prompt(after_obs, limit=60) or "(no Set-of-Mark elements)"
    target_desc = f"[{element_id}] {target_label or ''}".strip() if element_id is not None else (target_label or "n/a")

    prompt = (
        "You are Yoo's strict post-action visual verification engine.\n"
        "You are given TWO screenshots in chronological order plus their Set-of-Mark inferences:\n"
        "- Image 1 = BEFORE action (page state taken into consideration)\n"
        "- Image 2 = AFTER action (next captured image right after executing the step)\n\n"
        f"Overall user goal: {instruction}\n"
        f"Executed action: {action_desc}\n"
        f"Target considered in BEFORE frame: {target_desc}\n"
        f"Window before -> after: {diff['before_window']} -> {diff['after_window']} (changed={diff['window_changed']})\n"
        f"Visual MAD delta: {diff['mad_score']} | Overlap ratio: {diff['overlap_ratio']}\n"
        f"Added elements in AFTER ({diff['added_count']}): {diff['added_elements']}\n"
        f"Removed elements from BEFORE ({diff['removed_count']}): {diff['removed_elements']}\n\n"
        f"BEFORE Set-of-Mark elements:\n{before_elements_txt}\n\n"
        f"AFTER Set-of-Mark elements:\n{after_elements_txt}\n\n"
        "Compare BEFORE vs AFTER carefully and answer ONLY JSON matching:\n"
        '{\n'
        '  "verified": true/false,\n'
        '  "confidence": 0.0-1.0,\n'
        '  "page_changed": true/false,\n'
        '  "evidence": "one concrete sentence comparing BEFORE vs AFTER state",\n'
        '  "should_retry": true/false,\n'
        '  "correction_hint": "if verified is false, specific fix on the AFTER screen; else empty string"\n'
        '}\n'
        "Rules:\n"
        "- verified=true ONLY if Image 2 + AFTER elements genuinely show the executed action took effect "
        "(e.g., clicked button opened menu/page, typed text appeared in field, scroll shifted visible content, URL/app opened).\n"
        "- verified=false if the page/target stayed unchanged or the wrong control was hit.\n"
        "- page_changed=true if the UI navigated, scrolled significantly, opened a popup/menu, or layout shifted so old #id boxes are now stale."
    )

    data: dict[str, Any] = {}
    method = "vlm_inference_diff"
    try:
        if s.provider_mode == "ollama" or s.decider_model == "ollama":
            method = "ollama_inference_diff"
            async with httpx.AsyncClient(timeout=20.0) as http:
                resp = await http.post(
                    f"{s.ollama_base_url.rstrip('/')}/api/generate",
                    json={
                        "model": s.ollama_model,
                        "prompt": prompt,
                        "images": [
                            base64.b64encode(before_img).decode("ascii"),
                            base64.b64encode(after_img).decode("ascii"),
                        ],
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                data = _extract_json_obj(resp.json().get("response", ""))
        else:
            client = config_manager.get_client()
            primary_model = s.decider_model if s.decider_model not in {"ollama", "demo"} else "gemini-2.5-flash"
            candidates = _verifier_model_candidates(primary_model)
            last_exc: Exception | None = None
            for idx, model_name in enumerate(candidates):
                cfg_kwargs: dict[str, Any] = {
                    "temperature": 0.05,
                    "response_mime_type": "application/json",
                }
                if model_name.startswith("gemini-2.5"):
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                try:
                    response = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=model_name,
                            contents=[
                                types.Part.from_bytes(data=before_img, mime_type=_detect_image_mime(before_img)),
                                types.Part.from_bytes(data=after_img, mime_type=_detect_image_mime(after_img)),
                                prompt,
                            ],
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        ),
                        timeout=8.0,
                    )
                    data = _extract_json_obj(response.text or "")
                    last_exc = None
                    break
                except Exception as inner_exc:
                    last_exc = inner_exc
                    if idx + 1 < len(candidates) and _is_retryable_model_error(inner_exc):
                        logger.warning(
                            "VLM step verify %s failed (%s); retrying with %s",
                            model_name,
                            type(inner_exc).__name__,
                            candidates[idx + 1],
                        )
                        continue
                    raise
            if last_exc is not None:
                raise last_exc
    except Exception as exc:
        logger.warning("VLM step verification fallback (%s: %s)", type(exc).__name__, exc)
        return _deterministic_verify(
            op=op,
            action_desc=action_desc,
            diff=diff,
            before_summary=before_summary,
            after_summary=after_summary,
            keys=keys,
        )

    if "verified" not in data:
        return _deterministic_verify(
            op=op,
            action_desc=action_desc,
            diff=diff,
            before_summary=before_summary,
            after_summary=after_summary,
            keys=keys,
        )

    verified = bool(data.get("verified"))
    page_changed = bool(data.get("page_changed", diff["window_changed"] or diff["elements_changed"]))
    confidence = float(data.get("confidence", 0.85) or 0.85)
    evidence = str(data.get("evidence") or "").strip() or (
        "Action confirmed by BEFORE/AFTER inference comparison." if verified else "Action did not produce expected screen change."
    )
    should_retry = bool(data.get("should_retry", not verified)) and not verified
    correction_hint = str(data.get("correction_hint") or "").strip()

    # Guard against vague VLM false positives when a navigation/open landed on a generic root page.
    if verified and op == "open":
        mismatch = check_destination_mismatch(instruction, str(diff.get("after_window") or ""))
        if mismatch:
            verified = False
            should_retry = True
            evidence = mismatch
            correction_hint = (
                "The URL landed on a generic home/dashboard page instead of the requested destination. "
                "Navigate via the profile/menu UI or use the full destination URL."
            )

    if not verified and not correction_hint:
        correction_hint = "Inspect the AFTER elements carefully and target the exact control again."

    return StepVerification(
        verified=verified,
        confidence=confidence,
        method=method,
        evidence=evidence,
        page_changed=page_changed,
        should_retry=should_retry,
        correction_hint=correction_hint,
        before_summary=before_summary,
        after_summary=after_summary,
        diff=diff,
    )


@dataclass
class TaskAssessment:
    """Lightweight end-of-task goal assessor ported from NVIDIA/NOCA's Assessor role.

    Judges whether the overall user objective was satisfied from recorded step
    evidence and the final screen observation — never equating finished steps
    with task success.
    """

    satisfied: bool
    status: str  # "satisfied" | "unmet" | "unknown"
    confidence: float
    method: str
    conclusion: str
    gaps: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "satisfied": self.satisfied,
            "status": self.status,
            "confidence": round(float(self.confidence), 3),
            "method": self.method,
            "conclusion": self.conclusion,
            "gaps": list(self.gaps),
            "evidence": list(self.evidence),
        }


def _deterministic_assess_task(
    *,
    instruction: str,
    steps: list[dict[str, Any]],
    consecutive_failures: int,
    killed: bool,
) -> TaskAssessment:
    if killed:
        return TaskAssessment(
            satisfied=False,
            status="unmet",
            confidence=1.0,
            method="deterministic_assessor",
            conclusion="Task halted before completion.",
            gaps=["Global kill switch or human takeover interrupted execution."],
        )

    if not steps:
        return TaskAssessment(
            satisfied=False,
            status="unknown",
            confidence=0.65,
            method="deterministic_assessor",
            conclusion="No executable actions were recorded for this goal.",
            gaps=["No observed steps or evidence were produced."],
        )

    failed_steps = [
        str(s.get("command") or s.get("op") or "step")
        for s in steps
        if not s.get("verified")
    ]
    mutating_ops = {"click", "double_click", "right_click", "type", "press", "drag", "paste_at", "shell", "open"}
    mutating_steps = [s for s in steps if str(s.get("op") or "") in mutating_ops]
    changed_steps = [
        s for s in mutating_steps
        if bool((s.get("verification") or {}).get("page_changed"))
        or bool(s.get("verified"))
    ]
    ev_lines = [
        f"{s.get('command')}: {(s.get('verification') or {}).get('evidence') or ('ok' if s.get('verified') else 'unverified')}"
        for s in steps[-6:]
    ]

    if consecutive_failures > 0:
        return TaskAssessment(
            satisfied=False,
            status="unmet",
            confidence=0.88,
            method="deterministic_assessor",
            conclusion=f"Task ended with {consecutive_failures} consecutive unverified failure(s).",
            gaps=[f"Unverified step: {fs}" for fs in failed_steps[-3:]],
            evidence=ev_lines,
        )

    last_step = steps[-1]
    if not last_step.get("verified"):
        return TaskAssessment(
            satisfied=False,
            status="unmet",
            confidence=0.82,
            method="deterministic_assessor",
            conclusion="Final step could not be verified against the screen.",
            gaps=[f"Final step unverified: {last_step.get('command')}"],
            evidence=ev_lines,
        )

    if mutating_steps and not changed_steps:
        return TaskAssessment(
            satisfied=False,
            status="unknown",
            confidence=0.72,
            method="deterministic_assessor",
            conclusion="Actions ran without observable screen or state change.",
            gaps=["Confirm the requested outcome visually or provide a clearer target."],
            evidence=ev_lines,
        )

    return TaskAssessment(
        satisfied=True,
        status="satisfied",
        confidence=0.78,
        method="deterministic_assessor",
        conclusion=f"All {len(steps)} recorded step(s) completed with supporting verification evidence for '{instruction[:60]}'.",
        gaps=[],
        evidence=ev_lines,
    )


async def assess_task_completion(
    *,
    instruction: str,
    mode: str,
    steps: list[dict[str, Any]],
    final_frame: ScreenFrame | None,
    final_obs: dict[str, Any] | None,
    skill_verification_notes: str = "",
    consecutive_failures: int = 0,
    killed: bool = False,
) -> TaskAssessment:
    """Assess whether the overall user goal is supported by final evidence (NOCA Assessor pattern)."""
    if any(
        (str(s.get("op") or "") == "answer" and bool(s.get("verified")))
        or ((s.get("verification") or {}).get("method") == "research_synthesis" and bool(s.get("verified")))
        for s in steps
    ):
        ans_step = next(
            s
            for s in reversed(steps)
            if str(s.get("op") or "") == "answer"
            or (s.get("verification") or {}).get("method") == "research_synthesis"
        )
        ans_res = ans_step.get("result") or {}
        sources = ans_res.get("sources") or []
        notes = ans_res.get("notes") or {}
        if sources or notes:
            return TaskAssessment(
                satisfied=True,
                status="satisfied",
                confidence=0.92,
                method="research_synthesis",
                conclusion=str(ans_res.get("answer") or ans_step.get("command") or "Research task synthesized."),
                gaps=[],
                evidence=[str(u) for u in (sources[:6] if isinstance(sources, list) else [])],
            )

    if mode in {"dry_run", "guide"}:
        return TaskAssessment(
            satisfied=not killed,
            status="satisfied" if not killed else "unmet",
            confidence=1.0,
            method="simulated",
            conclusion=f"Simulated {len(steps)} step(s) in {mode} mode.",
            gaps=["Halted early."] if killed else [],
            evidence=[str(s.get("command") or s.get("op") or "") for s in steps[-6:]],
        )

    if killed or not steps or consecutive_failures > 0:
        return _deterministic_assess_task(
            instruction=instruction,
            steps=steps,
            consecutive_failures=consecutive_failures,
            killed=killed,
        )

    s = config_manager.settings
    final_img = _observation_image_bytes(final_frame, final_obs)
    if s.provider_mode == "demo" or final_img is None:
        return _deterministic_assess_task(
            instruction=instruction,
            steps=steps,
            consecutive_failures=consecutive_failures,
            killed=killed,
        )

    ledger_lines = []
    for idx, st in enumerate(steps[-12:], start=1):
        ver = st.get("verification") or {}
        ledger_lines.append(
            f"{idx}. {st.get('command')} | verified={st.get('verified')} | "
            f"page_changed={ver.get('page_changed')} | evidence={str(ver.get('evidence') or '')[:140]}"
        )
    final_elements_txt = format_elements_for_prompt(final_obs, limit=60) or "(no Set-of-Mark elements)"
    final_win = str((final_obs or {}).get("active_window") or (final_frame.active_window if final_frame else "") or "desktop")
    skill_block = (
        f"\nSkill verification checks (confirm relevant ones):\n{skill_verification_notes}\n"
        if skill_verification_notes.strip()
        else ""
    )

    prompt = (
        "You are Yoo's end-of-task Assessor. Do NOT equate finished steps with task success.\n"
        "Inspect the final screenshot, Set-of-Mark elements, and compact step ledger to decide "
        "whether the user's original goal is actually satisfied.\n\n"
        f"User goal: {instruction}\n"
        f"Final active window: {final_win}\n"
        f"Compact step ledger:\n" + "\n".join(ledger_lines) + "\n"
        f"{skill_block}\n"
        f"Final Set-of-Mark elements:\n{final_elements_txt}\n\n"
        "Respond ONLY with JSON:\n"
        "{\n"
        '  "status": "satisfied" | "unmet" | "unknown",\n'
        '  "confidence": 0.0-1.0,\n'
        '  "conclusion": "one concise sentence stating final outcome",\n'
        '  "gaps": ["specific unmet requirement or missing evidence"],\n'
        '  "evidence": ["concrete item observed in final state"]\n'
        "}"
    )

    data: dict[str, Any] = {}
    method = "vlm_assessor"
    try:
        if s.provider_mode == "ollama" or s.decider_model == "ollama":
            method = "ollama_assessor"
            async with httpx.AsyncClient(timeout=20.0) as http:
                resp = await http.post(
                    f"{s.ollama_base_url.rstrip('/')}/api/generate",
                    json={
                        "model": s.ollama_model,
                        "prompt": prompt,
                        "images": [base64.b64encode(final_img).decode("ascii")],
                        "stream": False,
                    },
                )
                resp.raise_for_status()
                data = _extract_json_obj(resp.json().get("response", ""))
        else:
            client = config_manager.get_client()
            primary_model = s.decider_model if s.decider_model not in {"ollama", "demo"} else "gemini-2.5-flash"
            candidates = _verifier_model_candidates(primary_model)
            last_exc: Exception | None = None
            for idx, model_name in enumerate(candidates):
                cfg_kwargs: dict[str, Any] = {
                    "temperature": 0.05,
                    "response_mime_type": "application/json",
                }
                if model_name.startswith("gemini-2.5"):
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                try:
                    response = await asyncio.wait_for(
                        client.aio.models.generate_content(
                            model=model_name,
                            contents=[
                                types.Part.from_bytes(data=final_img, mime_type=_detect_image_mime(final_img)),
                                prompt,
                            ],
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        ),
                        timeout=10.0,
                    )
                    data = _extract_json_obj(response.text or "")
                    last_exc = None
                    break
                except Exception as inner_exc:
                    last_exc = inner_exc
                    if idx + 1 < len(candidates) and _is_retryable_model_error(inner_exc):
                        logger.warning(
                            "Assessor %s failed (%s); retrying with %s",
                            model_name,
                            type(inner_exc).__name__,
                            candidates[idx + 1],
                        )
                        continue
                    raise
            if last_exc is not None:
                raise last_exc
    except Exception as exc:
        logger.warning("End-of-task Assessor fallback (%s: %s)", type(exc).__name__, exc)
        return _deterministic_assess_task(
            instruction=instruction,
            steps=steps,
            consecutive_failures=consecutive_failures,
            killed=killed,
        )

    status = str(data.get("status") or "").strip().lower()
    if status not in {"satisfied", "unmet", "unknown"}:
        return _deterministic_assess_task(
            instruction=instruction,
            steps=steps,
            consecutive_failures=consecutive_failures,
            killed=killed,
        )

    gaps = [str(g).strip() for g in (data.get("gaps") or []) if str(g).strip()]
    evidence = [str(e).strip() for e in (data.get("evidence") or []) if str(e).strip()]
    conclusion = str(data.get("conclusion") or "").strip() or f"Assessment status: {status}."
    satisfied = status == "satisfied"
    if satisfied:
        mismatch = check_destination_mismatch(instruction, final_win)
        if mismatch:
            satisfied = False
            status = "unmet"
            conclusion = mismatch
            gaps.append(mismatch)
    return TaskAssessment(
        satisfied=satisfied,
        status=status,
        confidence=float(data.get("confidence", 0.8) or 0.8),
        method=method,
        conclusion=conclusion,
        gaps=gaps,
        evidence=evidence,
    )
