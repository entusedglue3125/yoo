"""Gated post-task reflection engine and explicit 'Teach Yoo' correction workflow."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

import httpx
from google.genai import types

from yoo_brain.config import config_manager
from yoo_brain.environment import extract_domain_hint
from yoo_brain.memory import MemoryStore, memory_store
from yoo_brain.skills import SkillRegistry, skill_registry

logger = logging.getLogger("yoo_brain.learner")

_WEB_SKILL_PREFIXES = ("site-", "workflow-browser", "workflow-autobrowse")
_WEB_OPS = {"browse", "fetch", "open"}
_URL_RE = re.compile(r"https?://[^\s\"']+", re.IGNORECASE)


def _extract_web_domain(episode: dict[str, Any], note: str = "") -> str:
    """Best-effort domain detection from episode window, instruction, note, or step commands."""
    for candidate in (
        note,
        str(episode.get("initial_window") or ""),
        str(episode.get("instruction") or ""),
    ):
        dom = extract_domain_hint(candidate)
        if dom:
            return dom
        m = _URL_RE.search(candidate)
        if m:
            from urllib.parse import urlparse

            host = (urlparse(m.group(0)).hostname or "").lower().removeprefix("www.")
            if host:
                return host
    for step in episode.get("steps") or []:
        m = _URL_RE.search(str(step.get("command") or ""))
        if m:
            from urllib.parse import urlparse

            host = (urlparse(m.group(0)).hostname or "").lower().removeprefix("www.")
            if host:
                return host
    return ""


def is_web_episode(episode: dict[str, Any]) -> bool:
    """Return True if an episode involved web browsing, `browse` CLI, or `fetch`."""
    if not episode:
        return False
    skill_ids = [str(s).lower() for s in (episode.get("active_skill_ids") or [])]
    if any(sid.startswith(_WEB_SKILL_PREFIXES) for sid in skill_ids):
        return True
    if _extract_web_domain(episode):
        return True
    for step in episode.get("steps") or []:
        if str(step.get("op") or "").lower() in _WEB_OPS:
            return True
    return False


def infer_episode_scope(episode: dict[str, Any], note: str = "") -> tuple[str, str]:
    """Infer `(scope_type, scope_key)` for explicit corrections and web episodes."""
    app_hint = str(episode.get("initial_app") or episode.get("initial_window") or "desktop").strip()
    lower_note = (note or "").lower()
    if "zorin" in lower_note or "hot corner" in lower_note or "taskbar" in lower_note:
        return "os", "zorin"
    if "spotify" in lower_note or "spotify" in app_hint.lower():
        return "app", "spotify"
    domain = _extract_web_domain(episode, note)
    if domain:
        return "site", domain
    return "app", (app_hint.split(" - ")[-1].strip()[:48] or "desktop")


def _extract_json_obj(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {}
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except Exception:
                pass
    return {}


def should_reflect(episode: dict[str, Any]) -> bool:
    """Only reflect when a task retried, failed verification, or received negative feedback/correction."""
    if not episode:
        return False
    if bool(episode.get("had_retries")):
        return True
    if not bool(episode.get("verified_ok", True)):
        return True
    if str(episode.get("user_feedback") or "").lower() == "negative":
        return True
    if str(episode.get("correction_note") or "").strip():
        return True
    return False


def format_lessons_for_prompt(lessons: list[dict[str, Any]], max_chars: int = 1200) -> str:
    """Format active learned lessons into a compact prompt section."""
    if not lessons:
        return ""
    lines: list[str] = []
    used = 0
    for item in lessons:
        scope = f"{item.get('scope_type')}:{item.get('scope_key')}"
        rule = str(item.get("rule_text") or "").strip()
        extra = ""
        if item.get("wrong_action") and item.get("right_action"):
            extra = f" (avoid: {item['wrong_action']}; use: {item['right_action']})"
        line = f"- [{scope}] {rule}{extra}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def teach_rule(
    *,
    scope_key: str,
    rule_text: str,
    scope_type: str = "app",
    wrong_action: str = "",
    right_action: str = "",
    trigger_pattern: str = "",
    persist_to_skill_md: bool = True,
    store: MemoryStore | None = None,
    registry: SkillRegistry | None = None,
) -> dict[str, Any]:
    """Immediately record a user-taught correction as an ACTIVE lesson and learned SKILL.md entry."""
    mem = store or memory_store
    reg = registry or skill_registry
    lesson = mem.upsert_lesson(
        scope_type=scope_type,
        scope_key=scope_key,
        rule_text=rule_text,
        trigger_pattern=trigger_pattern,
        wrong_action=wrong_action,
        right_action=right_action,
        confidence=0.95,
        status="active",
        source="user_correction",
    )
    skill_summary = None
    if persist_to_skill_md:
        try:
            doc = reg.append_learned_rule(
                scope_type=scope_type,
                scope_key=scope_key,
                rule_text=rule_text,
            )
            skill_summary = doc.to_summary()
        except Exception as exc:
            logger.warning("Failed to append learned skill file: %s", exc)
    return {"ok": True, "lesson": lesson, "skill": skill_summary}


async def _call_reflection_model(prompt: str) -> dict[str, Any]:
    s = config_manager.settings
    if s.provider_mode == "demo" or s.decider_model == "demo":
        return {}
    try:
        if s.provider_mode == "ollama" or s.decider_model == "ollama":
            async with httpx.AsyncClient(timeout=18.0) as http:
                resp = await http.post(
                    f"{s.ollama_base_url.rstrip('/')}/api/generate",
                    json={"model": s.ollama_model, "prompt": prompt, "stream": False},
                )
                resp.raise_for_status()
                return _extract_json_obj(resp.json().get("response", ""))

        client = config_manager.get_client()
        model_name = s.decider_model if s.decider_model not in {"ollama", "demo"} else "gemini-2.5-flash"
        cfg_kwargs: dict[str, Any] = {
            "temperature": 0.1,
            "response_mime_type": "application/json",
        }
        if model_name.startswith("gemini-2.5"):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        resp = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=model_name,
                contents=[prompt],
                config=types.GenerateContentConfig(**cfg_kwargs),
            ),
            timeout=10.0,
        )
        return _extract_json_obj(resp.text or "")
    except Exception as exc:
        logger.warning("Reflection model failed (%s: %s)", type(exc).__name__, exc)
        return {}


async def reflect_on_episode(
    episode_id: str,
    *,
    correction_note: str = "",
    force: bool = False,
    store: MemoryStore | None = None,
    registry: SkillRegistry | None = None,
) -> dict[str, Any]:
    """Distill a failed/retried/corrected episode into a quarantined candidate (or active user) lesson."""
    mem = store or memory_store
    reg = registry or skill_registry
    ep = mem.get_episode(episode_id)
    if ep is None:
        return {"ok": False, "skipped": True, "reason": "episode_not_found"}

    note = (correction_note or ep.get("correction_note") or "").strip()
    if not force and not note and not should_reflect(ep):
        return {"ok": True, "skipped": True, "reason": "clean_success_no_reflection_needed"}

    steps = ep.get("steps") or []
    step_lines = [
        f"{s['seq']}. `{s['command']}` verified={s['verified']} evidence={s.get('evidence', '')!r}"
        + (f" hint={s['correction_hint']!r}" if s.get("correction_hint") else "")
        for s in steps[-10:]
    ]
    app_hint = str(ep.get("initial_app") or ep.get("initial_window") or "desktop").strip()

    # If user provided an explicit correction note, always store an active lesson immediately
    if note:
        scope_guess, scope_key = infer_episode_scope(ep, note)
        return teach_rule(
            scope_type=scope_guess,
            scope_key=scope_key,
            rule_text=note,
            trigger_pattern=str(ep.get("instruction") or "")[:120],
            persist_to_skill_md=True,
            store=mem,
            registry=reg,
        )

    web_mode = is_web_episode(ep)
    domain_hint = _extract_web_domain(ep) if web_mode else ""
    extra_guidance = (
        "This is a WEB episode (autobrowse trace-and-improve mode). "
        "Cite the exact failing step and propose ONE generalizable navigation hypothesis "
        "(e.g., direct URL fast path, wait/selector check, on-screen grounding for active visible windows, "
        "`fetch` with `format=\"markdown\"` for background static reads, or `browse` CLI for background/headless tasks). "
        "NEVER include raw HTML dumps, cookies, tokens, or pixel coordinates.\n"
        if web_mode
        else "NEVER include hardcoded screen pixel coordinates (x, y) or passwords.\n"
    )
    prompt = (
        "You are Yoo's post-task reflection analyst.\n"
        "Distill a concise, generalizable interaction lesson from this automation episode.\n"
        f"{extra_guidance}"
        f"Task: {ep.get('instruction')}\n"
        f"OS: {ep.get('os_profile')}\n"
        f"Active app: {app_hint} | Window: {ep.get('initial_window')}"
        + (f" | Domain: {domain_hint}" if domain_hint else "")
        + "\n"
        f"Outcome verified_ok={ep.get('verified_ok')} had_retries={ep.get('had_retries')} feedback={ep.get('user_feedback')}\n"
        "Steps:\n"
        + "\n".join(step_lines)
        + "\n\nRespond ONLY JSON:\n"
        '{"should_save": true/false, "scope_type": "os|app|site|global", "scope_key": "short name like spotify, zorin, or domain.com", '
        '"trigger_pattern": "short task trigger", "wrong_action": "what failed", "right_action": "what worked or should be tried", '
        '"rule_text": "one clear reusable procedural rule without pixel coordinates or raw HTML", "confidence": 0.4-0.85}'
    )

    data = await _call_reflection_model(prompt)
    if not data or not data.get("should_save") or not str(data.get("rule_text") or "").strip():
        return {"ok": True, "skipped": True, "reason": "no_generalizable_lesson"}

    inferred_type, inferred_key = infer_episode_scope(ep)
    scope_type = str(data.get("scope_type") or (inferred_type if web_mode else "app"))
    scope_key = str(data.get("scope_key") or (domain_hint if scope_type == "site" and domain_hint else app_hint))
    lesson = mem.upsert_lesson(
        scope_type=scope_type,
        scope_key=scope_key,
        trigger_pattern=str(data.get("trigger_pattern") or ep.get("instruction") or ""),
        wrong_action=str(data.get("wrong_action") or ""),
        right_action=str(data.get("right_action") or ""),
        rule_text=str(data.get("rule_text") or ""),
        confidence=float(data.get("confidence", 0.6) or 0.6),
        status="candidate",  # Quarantined until corroborated or approved by user
        source="reflection",
    )
    updated_skill = None
    # Only promote to learned site SKILL.md once corroborated to 'active' (avoids memory/skill bloat)
    if lesson.get("scope_type") == "site" and lesson.get("status") == "active":
        try:
            doc = reg.append_learned_rule(
                scope_type="site",
                scope_key=str(lesson.get("scope_key") or domain_hint),
                rule_text=str(lesson.get("rule_text") or ""),
            )
            updated_skill = doc.to_summary()
        except Exception as exc:
            logger.warning("Failed to update learned site skill: %s", exc)
    result: dict[str, Any] = {"ok": True, "lesson": lesson, "skipped": False}
    if updated_skill is not None:
        result["skill"] = updated_skill
    return result
