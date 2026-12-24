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
from PIL import Image

from yoo_brain.config import config_manager
from yoo_brain.perception import format_elements_for_prompt
from yoo_brain.screen import ScreenFrame, compute_thumbnail_mad

logger = logging.getLogger("yoo_brain.verifier")

_NON_VISUAL_SUCCESS_OPS = {"wait", "say", "guide", "find", "done"}
_CLIPBOARD_ONLY_KEYS = {"c", "x", "insert"}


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


def _element_signature(el: dict[str, Any]) -> tuple[str, int, int]:
    """Build a coarse spatial+text signature so slight pixel jitter matches cleanly."""
    ocr_t = str(el.get("ocr_text") or "").strip()
    icon_d = str(el.get("icon_description") or "").strip()
    lbl = str(el.get("label") or "").strip()
    text = (ocr_t or icon_d or lbl).lower()
    text = re.sub(r"\s+", " ", text)[:48]
    c = el.get("center") or {}
    # Bucket into 24px grid cells to tolerate minor caret/hover shifts
    bx = int(c.get("x", 0)) // 24
    by = int(c.get("y", 0)) // 24
    return (text, bx, by)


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


def compute_inference_diff(
    before_frame: ScreenFrame | None,
    before_obs: dict[str, Any] | None,
    after_frame: ScreenFrame | None,
    after_obs: dict[str, Any] | None,
    target_label: str | None = None,
    element_id: int | None = None,
) -> dict[str, Any]:
    """Compute structural UI-element and visual MAD diff between two consecutive inferences."""
    b_obs = before_obs or {}
    a_obs = after_obs or {}

    before_win = str(b_obs.get("active_window") or (before_frame.active_window if before_frame else "") or "desktop")
    after_win = str(a_obs.get("active_window") or (after_frame.active_window if after_frame else "") or "desktop")
    window_changed = bool(before_win and after_win and before_win != after_win)

    mad_score = 0.0
    if before_frame is not None and after_frame is not None and before_frame is not after_frame:
        if before_frame.jpeg_bytes and after_frame.jpeg_bytes:
            try:
                b_thumb = Image.open(io.BytesIO(before_frame.jpeg_bytes)).convert("L").resize((64, 36))
                a_thumb = Image.open(io.BytesIO(after_frame.jpeg_bytes)).convert("L").resize((64, 36))
                mad_score = float(compute_thumbnail_mad(b_thumb, a_thumb))
            except Exception:
                mad_score = float(after_frame.mad_score)
        else:
            mad_score = float(after_frame.mad_score)
    elif after_frame is not None and before_frame is not after_frame:
        mad_score = float(after_frame.mad_score)
    pixel_changed = mad_score >= 1.2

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
    added_sigs = [s for s in a_sig_map.keys() if s not in b_sigs]
    removed_sigs = [s for s in b_sig_map.keys() if s not in a_sigs]
    common_count = len(b_sigs & a_sigs)
    union_count = max(1, len(b_sigs | a_sigs))
    overlap_ratio = round(common_count / float(union_count), 3)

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
            target_present_after = sig in a_sigs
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


def _observation_image_bytes(frame: ScreenFrame | None, obs: dict[str, Any] | None) -> bytes | None:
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
        return StepVerification(
            verified=True,
            confidence=0.72,
            method="structural_diff",
            evidence=f"Clipboard action completed (MAD={mad:.1f}, added={diff.get('added_count', 0)}).",
            page_changed=win_chg or el_chg,
            should_retry=False,
            before_summary=before_summary,
            after_summary=after_summary,
            diff=diff,
        )

    if op in {"hover", "move"}:
        hover_revealed = el_chg or mad >= 0.8
        return StepVerification(
            verified=True,
            confidence=0.86 if hover_revealed else 0.72,
            method="hover_reobserve",
            evidence=(
                f"Hover completed and revealed UI changes (MAD={mad:.1f}, +{diff.get('added_count', 0)} elements)."
                if hover_revealed
                else f"Pointer moved/hovered cleanly (MAD={mad:.1f})."
            ),
            page_changed=hover_revealed,
            should_retry=False,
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
    before_summary = summarize_page_inference(before_frame, before_obs, target_label=target_label, element_id=element_id)
    after_summary = summarize_page_inference(after_frame, after_obs)
    diff = compute_inference_diff(
        before_frame,
        before_obs,
        after_frame,
        after_obs,
        target_label=target_label,
        element_id=element_id,
    )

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
            model_name = s.decider_model if s.decider_model not in {"ollama", "demo"} else "gemini-2.5-flash"
            if model_name == "demo":
                model_name = "gemini-2.5-flash"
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
                        types.Part.from_bytes(data=before_img, mime_type="image/jpeg"),
                        types.Part.from_bytes(data=after_img, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(**cfg_kwargs),
                ),
                timeout=8.0,
            )
            data = _extract_json_obj(response.text or "")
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
            model_name = s.decider_model if s.decider_model not in {"ollama", "demo"} else "gemini-2.5-flash"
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
                        types.Part.from_bytes(data=final_img, mime_type="image/jpeg"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(**cfg_kwargs),
                ),
                timeout=10.0,
            )
            data = _extract_json_obj(response.text or "")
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
    return TaskAssessment(
        satisfied=(status == "satisfied"),
        status=status,
        confidence=float(data.get("confidence", 0.8) or 0.8),
        method=method,
        conclusion=conclusion,
        gaps=gaps,
        evidence=evidence,
    )
