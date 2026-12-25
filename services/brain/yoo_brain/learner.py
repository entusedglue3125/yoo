"""4-stage non-parametric procedural learning pipeline (PAHF + AWM + ACE + Trace2Skill)."""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from google.genai import types

from yoo_brain.config import config_manager
from yoo_brain.environment import extract_domain_hint
from yoo_brain.memory import MemoryStore, memory_store
from yoo_brain.safety import classify_action_risk
from yoo_brain.skills import SkillRegistry, skill_registry

logger = logging.getLogger("yoo_brain.learner")

_WEB_SKILL_PREFIXES = ("site-", "workflow-browser", "workflow-autobrowse")
_WEB_OPS = {"browse", "fetch", "open"}
_URL_RE = re.compile(r"https?://[^\s\"']+", re.IGNORECASE)
_ANY_SCHEME_RE = re.compile(r"\b(?:javascript|file|data|vbscript):", re.IGNORECASE)
_PIXEL_COORD_RE = re.compile(
    r"(?:\b(?:click|double_click|right_click|move|hover|drag)\s+\d{2,4}\s+\d{2,4}\b|\(\s*\d{2,4}\s*,\s*\d{2,4}\s*\))",
    re.IGNORECASE,
)
_SECRET_LEAK_RE = re.compile(
    r"\b(?:password|passwd|passcode|pin|secret|api[_\s-]?key|access[_\s-]?token|auth[_\s-]?token|otp|cvv)\s*[:=]\s*\S+",
    re.IGNORECASE,
)
_DANGEROUS_SHELL_RE = re.compile(
    r"\b(?:rm\s+-[^\s]*r[^\s]*\s+(?:/|~|\$HOME)|mkfs|dd\s+.*of=/dev/|shutdown|reboot|poweroff|chmod\s+-R\s+777\s+/)",
    re.IGNORECASE,
)
_PASSWORD_FIELD_RE = re.compile(r"\b(?:password|passwd|passcode|pin|otp|cvv|secret|token|keychain|bitwarden|1password|keepass)\b", re.IGNORECASE)

# PAHF personal reference triggers
_PERSONAL_REF_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("my_github_profile", "profile", re.compile(r"\bmy\s+(?:github\s+)?(?:page|profile|github)\b", re.IGNORECASE)),
    ("my_portfolio", "site", re.compile(r"\bmy\s+(?:portfolio|website|personal\s+site)\b", re.IGNORECASE)),
    ("repo:", "repo", re.compile(r"\bmy\s+(?:repo(?:sitory)?|project)(?:\s+called|\s+named)?\s+([a-zA-Z0-9._-]+)\b", re.IGNORECASE)),
    ("repo_ambiguous", "repo", re.compile(r"\bmy\s+(?:repo(?:sitory)?|repos)\b", re.IGNORECASE)),
)

SLOW_SUCCESS_STEP_THRESHOLD = 3
SLOW_SUCCESS_LATENCY_MS = 6000.0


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
            host = (urlparse(m.group(0)).hostname or "").lower().removeprefix("www.")
            if host:
                return host
    for step in episode.get("steps") or []:
        m = _URL_RE.search(str(step.get("command") or ""))
        if m:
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


def _scope_to_knowledge_scope(scope_type: str, rule_text: str = "", ops: list[str] | None = None) -> str:
    """Map lesson scope_type to action_knowledge scope_type (`global | web | app`)."""
    st = (scope_type or "").strip().lower()
    if st in {"site", "web"}:
        return "web"
    if st == "global":
        return "global"
    combined = f"{rule_text} {' '.join(ops or [])}"
    if _URL_RE.search(combined):
        return "web"
    return "app"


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


def _get_excluded_apps() -> tuple[str, ...]:
    env_raw = os.environ.get("YOO_EXCLUDED_APPS", "")
    env_apps = [p.strip().lower() for p in env_raw.split(",") if p.strip()]
    cfg_apps: list[str] = []
    try:
        cfg_apps = [a.strip().lower() for a in config_manager.settings.excluded_apps if a.strip()]
    except Exception:
        pass
    seen: list[str] = []
    for item in (*env_apps, *cfg_apps):
        if item and item not in seen:
            seen.append(item)
    return tuple(seen)


def _strip_raw_pixels(text: str) -> str:
    return _PIXEL_COORD_RE.sub("", text or "").strip()


def validate_learned_rule(
    *,
    rule_text: str = "",
    ops: list[str] | None = None,
    trigger_template: str = "",
) -> tuple[bool, str]:
    """Deterministic safety gate for learned rules before promotion to active."""
    combined = " \n ".join([rule_text or "", trigger_template or "", *(ops or [])]).strip()
    if not combined:
        return False, "empty_rule"
    if _SECRET_LEAK_RE.search(combined):
        return False, "contains_inline_secret"
    if _ANY_SCHEME_RE.search(combined):
        return False, "unsafe_url_scheme"
    if _DANGEROUS_SHELL_RE.search(combined):
        return False, "destructive_shell_command"
    if _PIXEL_COORD_RE.search(combined):
        return False, "contains_raw_pixel_coordinates"
    for op in ops or []:
        decision = classify_action_risk("shell" if op.startswith("shell ") else "act", op, "")
        if decision.requires_confirmation and decision.category in {"password_entry", "destructive_command"}:
            return False, f"blocked_category:{decision.category}"
    return True, "ok"


def detect_personal_alias_ambiguity(
    instruction: str,
    *,
    store: MemoryStore | None = None,
) -> dict[str, Any] | None:
    """PAHF pre-action check: return a concise monochrome clarification payload if an alias is ambiguous."""
    mem = store or memory_store
    text = (instruction or "").strip()
    if not text:
        return None
    for alias_key, alias_type, pat in _PERSONAL_REF_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        if alias_key == "repo:":
            repo_name = (m.group(1) or "").strip()
            if not repo_name or repo_name.lower() in {"called", "named", "list", "page"}:
                continue
            target_key = f"repo:{repo_name.lower()}"
            exact = mem.get_user_alias(target_key)
            if exact:
                return None
            # Also check if my_github_profile can disambiguate
            if mem.get_user_alias("my_github_profile"):
                return None
            return {
                "type": "clarification_request",
                "alias_key": target_key,
                "alias_type": "repo",
                "question": f"Which URL should '{repo_name}' open? Reply with your GitHub profile or repo URL.",
                "candidates": [],
            }
        if alias_key == "repo_ambiguous":
            matches = mem.lookup_user_aliases("repo", alias_type="repo", limit=5)
            if len(matches) == 1:
                return None
            if len(matches) == 0 and mem.get_user_alias("my_github_profile"):
                return None
            return {
                "type": "clarification_request",
                "alias_key": "repo:default",
                "alias_type": "repo",
                "question": (
                    "Multiple saved repositories match. Which repository URL should I open?"
                    if len(matches) > 1
                    else "Which repository or GitHub profile URL should I save for 'my repo'?"
                ),
                "candidates": [
                    {"alias_key": str(c.get("alias_key") or ""), "value": str(c.get("value") or "")}
                    for c in matches
                ],
            }
        exact = mem.get_user_alias(alias_key)
        if exact:
            return None
        matches = mem.lookup_user_aliases(alias_key.replace("_", " "), alias_type=alias_type, limit=5)
        if len(matches) == 1:
            return None
        return {
            "type": "clarification_request",
            "alias_key": alias_key,
            "alias_type": alias_type,
            "question": (
                f"Multiple entries match '{alias_key.replace('_', ' ')}'. Which URL should I use?"
                if len(matches) > 1
                else f"What URL should I save for '{alias_key.replace('_', ' ')}'?"
            ),
            "candidates": [
                {"alias_key": str(c.get("alias_key") or ""), "value": str(c.get("value") or "")}
                for c in matches
            ],
        }
    return None


def is_slow_success(episode: dict[str, Any]) -> bool:
    """Return True when a verified-successful episode was slow enough to compress into a candidate macro."""
    if not episode or not bool(episode.get("verified_ok", False)):
        return False
    step_count = int(episode.get("step_count") or len(episode.get("steps") or []))
    if step_count >= SLOW_SUCCESS_STEP_THRESHOLD:
        return True
    started = float(episode.get("started_at") or 0.0)
    ended = float(episode.get("ended_at") or 0.0)
    if ended > started and ((ended - started) * 1000.0) >= SLOW_SUCCESS_LATENCY_MS:
        return True
    return False


def should_reflect(episode: dict[str, Any]) -> bool:
    """Reflect on errors/retries, user corrections, OR slow verified successes (4-signal capture)."""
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
    if is_slow_success(episode):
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


def _derive_ops_from_action(right_action: str, rule_text: str) -> list[str]:
    """Extract full untruncated op lines from right_action or direct URL in rule_text."""
    ra = (right_action or "").strip()
    if ra:
        lines = [ln.strip() for ln in ra.splitlines() if ln.strip()]
        if lines:
            return [_strip_raw_pixels(ln) for ln in lines if _strip_raw_pixels(ln)]
    m_url = _URL_RE.search(rule_text or "")
    if m_url:
        return [f"open {m_url.group(0).rstrip('.,;)')}"]
    return []


def curate_knowledge_delta(
    *,
    op_type: str,  # ADD | UPDATE | REMOVE | SUPERSEDE
    payload: dict[str, Any],
    store: MemoryStore | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Deterministic, non-LLM ACE Curator applying localized deltas without context collapse."""
    mem = store or memory_store
    action = (op_type or "ADD").strip().upper()

    if action == "REMOVE":
        target_id = str(payload.get("id") or "").strip()
        if not target_id:
            return {"ok": False, "error": "missing_rule_id"}
        updated = mem.update_knowledge_status(target_id, "disabled", reason=reason or "ACE Curator REMOVE")
        return {"ok": updated is not None, "action": "REMOVE", "entry": updated}

    ops = payload.get("ops")
    if isinstance(ops, str):
        ops = [ln.strip() for ln in ops.splitlines() if ln.strip()]
    elif not isinstance(ops, list):
        ops = _derive_ops_from_action(str(payload.get("action_op") or ""), str(payload.get("reason") or ""))

    clean_ops = [_strip_raw_pixels(str(o)) for o in ops if _strip_raw_pixels(str(o))]
    trigger_template = str(payload.get("trigger_template") or "").strip()
    pattern = str(payload.get("pattern") or trigger_template or "").strip()
    safe_ok, safe_reason = validate_learned_rule(
        rule_text=str(payload.get("reason") or pattern),
        ops=clean_ops,
        trigger_template=trigger_template,
    )
    if not safe_ok:
        return {"ok": False, "skipped": True, "reason": f"safety_rejected:{safe_reason}"}

    source = str(payload.get("source") or "self_error").strip().lower()
    # Hard quarantine: self_error and self_slow_success always start as candidate
    if source in {"self_error", "self_slow_success", "reflection"}:
        eff_status = "candidate"
    else:
        eff_status = str(payload.get("status") or "active").strip().lower()

    supersedes_id = payload.get("supersedes_id")
    if action == "SUPERSEDE" and not supersedes_id and (trigger_template or pattern):
        existing_matches = mem.search_action_knowledge(trigger_template or pattern, limit=5)
        for ex in existing_matches:
            if (
                str(ex.get("status") or "active") == "active"
                and str(ex.get("kind") or "") == str(payload.get("kind") or "reflex")
                and str(ex.get("scope_type") or "global") == str(payload.get("scope_type") or "global")
                and (
                    (trigger_template and str(ex.get("trigger_template") or "").lower() == trigger_template.lower())
                    or str(ex.get("pattern") or "").lower() == pattern.lower()
                )
            ):
                supersedes_id = str(ex["id"])
                break

    entry = mem.upsert_action_knowledge(
        kind=str(payload.get("kind") or "reflex"),
        pattern=pattern[:200],
        app_name=str(payload.get("app_name") or "")[:120],
        target_label=str(payload.get("target_label") or "")[:200],
        action_op="\n".join(clean_ops),
        ops=clean_ops,
        outcome=str(payload.get("outcome") or eff_status),
        confidence=float(payload.get("confidence", 0.8) or 0.8),
        reason=str(payload.get("reason") or reason)[:400],
        scope_type=str(payload.get("scope_type") or "global"),
        trigger_template=trigger_template,
        slot_schema=payload.get("slot_schema") if isinstance(payload.get("slot_schema"), dict) else None,
        status=eff_status,
        source=source,
        supersedes_id=str(supersedes_id) if supersedes_id else None,
        post_condition=payload.get("post_condition") if isinstance(payload.get("post_condition"), dict) else None,
        entry_id=str(payload["entry_id"]) if payload.get("entry_id") else None,
    )
    return {"ok": True, "action": action, "entry": entry}


def _sync_lesson_to_action_knowledge(
    mem: MemoryStore,
    lesson: dict[str, Any],
    *,
    source: str | None = None,
    status_override: str | None = None,
) -> dict[str, Any] | None:
    """Mirror active/taught lessons into action_knowledge WITHOUT [:48] truncation or app_name mismatch."""
    if not lesson or not hasattr(mem, "upsert_action_knowledge"):
        return None
    pattern = str(lesson.get("trigger_pattern") or lesson.get("rule_text") or "").strip()
    if not pattern:
        return None
    rule_text = str(lesson.get("rule_text") or "").strip()
    right_action = str(lesson.get("right_action") or "").strip()
    ops = _derive_ops_from_action(right_action, rule_text)
    safe_ok, _ = validate_learned_rule(rule_text=rule_text, ops=ops)
    if not safe_ok:
        logger.info("Skipped syncing unsafe lesson to action_knowledge: %s", pattern[:60])
        return None

    conf = float(lesson.get("confidence", 0.8) or 0.8)
    has_direct_url = bool(_URL_RE.search(rule_text) or _URL_RE.search(right_action))
    kind = "reflex" if (conf >= 0.85 and has_direct_url and ops) else "playbook"
    raw_scope = str(lesson.get("scope_type") or "global")
    k_scope = _scope_to_knowledge_scope(raw_scope, rule_text, ops)
    # Decouple app_name from site/domain scopes so web reflexes fire inside any browser
    app_name = str(lesson.get("scope_key") or "")[:120] if k_scope == "app" else ""
    eff_source = source or (
        "user_taught" if str(lesson.get("source") or "") == "user_correction" else "self_error"
    )
    eff_status = status_override or (
        "active" if eff_source in {"user_taught", "user_takeover"} else "candidate"
    )
    post_cond: dict[str, Any] = {}
    if has_direct_url:
        m = _URL_RE.search(right_action or rule_text)
        if m:
            host = (urlparse(m.group(0)).hostname or "").lower().removeprefix("www.")
            if host:
                post_cond["expected_host"] = host

    try:
        curated = curate_knowledge_delta(
            op_type="SUPERSEDE" if eff_status == "active" else "ADD",
            payload={
                "kind": kind,
                "pattern": pattern[:200],
                "app_name": app_name,
                "target_label": "",
                "ops": ops,
                "action_op": "\n".join(ops) if ops else right_action,
                "outcome": eff_status,
                "confidence": conf,
                "reason": rule_text[:400],
                "scope_type": k_scope,
                "status": eff_status,
                "source": eff_source,
                "post_condition": post_cond,
            },
            store=mem,
            reason=f"Synced from lesson {lesson.get('id', '')}",
        )
        return curated.get("entry")
    except Exception as exc:
        logger.warning("Failed to sync lesson into action_knowledge: %s", exc)
        return None


def record_takeover_delta(
    *,
    instruction: str,
    attempted_action: str,
    app_name: str,
    window_title: str,
    user_url: str = "",
    store: MemoryStore | None = None,
) -> dict[str, Any]:
    """Safely record a manual human takeover delta, skipping excluded apps, passwords, and raw pixels."""
    mem = store or memory_store
    lower_app = (app_name or "").lower()
    lower_win = (window_title or "").lower()
    excluded = _get_excluded_apps()
    if any(ex in lower_app or ex in lower_win for ex in excluded):
        return {"ok": False, "skipped": True, "reason": "excluded_app"}
    if _PASSWORD_FIELD_RE.search(lower_win) or _PASSWORD_FIELD_RE.search(attempted_action or ""):
        return {"ok": False, "skipped": True, "reason": "password_context"}
    if _SECRET_LEAK_RE.search(instruction or "") or _SECRET_LEAK_RE.search(user_url or ""):
        return {"ok": False, "skipped": True, "reason": "secret_detected"}

    clean_attempt = _strip_raw_pixels(attempted_action)[:200]
    clean_url = (user_url or "").strip()
    if clean_url:
        parsed = urlparse(clean_url)
        if parsed.scheme.lower() not in {"http", "https"}:
            clean_url = ""

    ops = [f"open {clean_url}"] if clean_url else []
    scope_type = "web" if clean_url else "app"
    rule_text = (
        f"After takeover on '{instruction[:100]}', open {clean_url} instead of {clean_attempt or 'previous step'}."
        if clean_url
        else f"User took over during '{instruction[:100]}' in {app_name or window_title[:48]} (avoid: {clean_attempt or 'previous step'})."
    )
    safe_ok, safe_reason = validate_learned_rule(rule_text=rule_text, ops=ops)
    if not safe_ok:
        return {"ok": False, "skipped": True, "reason": safe_reason}

    entry = curate_knowledge_delta(
        op_type="ADD",
        payload={
            "kind": "reflex" if ops else "playbook",
            "pattern": instruction[:160] or (window_title[:80] or "takeover"),
            "app_name": "" if scope_type == "web" else app_name[:120],
            "ops": ops,
            "confidence": 0.86 if ops else 0.72,
            "reason": rule_text,
            "scope_type": scope_type,
            "status": "candidate" if not ops else "active",
            "source": "user_takeover",
            "post_condition": (
                {"expected_host": (urlparse(clean_url).hostname or "").lower().removeprefix("www.")}
                if clean_url
                else {"expected_window": window_title[:80]}
            ),
        },
        store=mem,
        reason="Recorded manual human takeover delta",
    )
    return {"ok": bool(entry.get("ok")), "entry": entry.get("entry"), "source": "user_takeover"}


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
    """Immediately record a user-taught correction as an ACTIVE lesson and action_knowledge entry."""
    mem = store or memory_store
    reg = registry or skill_registry
    safe_ok, safe_reason = validate_learned_rule(
        rule_text=rule_text,
        ops=_derive_ops_from_action(right_action, rule_text),
    )
    if not safe_ok:
        return {"ok": False, "blocked": True, "reason": safe_reason}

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
    knowledge = _sync_lesson_to_action_knowledge(
        mem, lesson, source="user_taught", status_override="active"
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
    return {"ok": True, "lesson": lesson, "knowledge": knowledge, "skill": skill_summary}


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
    """Distill a failed, retried, corrected, OR slow-success episode into typed quarantined knowledge."""
    mem = store or memory_store
    reg = registry or skill_registry
    ep = mem.get_episode(episode_id)
    if ep is None:
        return {"ok": False, "skipped": True, "reason": "episode_not_found"}

    note = (correction_note or ep.get("correction_note") or "").strip()
    if not force and not note and not should_reflect(ep):
        return {"ok": True, "skipped": True, "reason": "clean_fast_success_no_reflection_needed"}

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

    signal = "self_slow_success" if is_slow_success(ep) and not bool(ep.get("had_retries")) else "self_error"
    steps = ep.get("steps") or []
    step_lines = [
        f"{s['seq']}. `{_strip_raw_pixels(str(s['command']))}` verified={s['verified']} evidence={s.get('evidence', '')!r}"
        + (f" hint={s['correction_hint']!r}" if s.get("correction_hint") else "")
        for s in steps[-10:]
    ]
    app_hint = str(ep.get("initial_app") or ep.get("initial_window") or "desktop").strip()
    web_mode = is_web_episode(ep)
    domain_hint = _extract_web_domain(ep) if web_mode else ""

    # Offline/deterministic fallback for slow successes when reflection model is unavailable (e.g. demo/tests)
    prompt = (
        "You are Yoo's post-task reflection analyst.\n"
        "Distill a concise, typed procedural artifact from this automation episode.\n"
        f"Signal type: {signal}\n"
        "artifact_type must be one of: alias_fact | parameterized_reflex | procedural_playbook\n"
        "NEVER include raw pixel coordinates (x, y), passwords, tokens, cookies, or raw HTML dumps.\n"
        f"Task: {ep.get('instruction')}\n"
        f"OS: {ep.get('os_profile')}\n"
        f"Active app: {app_hint} | Window: {ep.get('initial_window')}"
        + (f" | Domain: {domain_hint}" if domain_hint else "")
        + "\n"
        f"Outcome verified_ok={ep.get('verified_ok')} had_retries={ep.get('had_retries')} steps={len(steps)}\n"
        "Steps:\n"
        + "\n".join(step_lines)
        + "\n\nRespond ONLY JSON:\n"
        '{"should_save": true/false, "artifact_type": "alias_fact|parameterized_reflex|procedural_playbook", '
        '"scope_type": "global|web|app", "scope_key": "short name", '
        '"trigger_template": "safe template like open my {repo} repo", '
        '"ops": ["full untruncated command line"], '
        '"post_condition": {"expected_host": "optional"}, '
        '"alias_key": "optional", "alias_value": "optional", '
        '"wrong_action": "what failed", "right_action": "what worked", '
        '"rule_text": "one reusable rule", "confidence": 0.4-0.85}'
    )

    data = await _call_reflection_model(prompt)
    if not data:
        # Deterministic slow-success compression fallback when no LLM is configured
        if signal == "self_slow_success":
            open_cmds = [
                str(s.get("command") or "").strip()
                for s in steps
                if str(s.get("op") or "").lower() == "open" and bool(s.get("verified"))
            ]
            if open_cmds:
                last_open = _strip_raw_pixels(open_cmds[-1])
                host = (urlparse(last_open.split(None, 1)[-1]).hostname or "").lower().removeprefix("www.")
                curated = curate_knowledge_delta(
                    op_type="ADD",
                    payload={
                        "kind": "reflex",
                        "pattern": str(ep.get("instruction") or "")[:160],
                        "trigger_template": str(ep.get("instruction") or "").strip().lower()[:160],
                        "ops": [last_open],
                        "scope_type": "web",
                        "app_name": "",
                        "confidence": 0.72,
                        "status": "candidate",
                        "source": "self_slow_success",
                        "reason": f"Compressed {len(steps)}-step verified workflow to direct open.",
                        "post_condition": {"expected_host": host} if host else {},
                    },
                    store=mem,
                )
                return {
                    "ok": bool(curated.get("ok")),
                    "skipped": False,
                    "signal": signal,
                    "artifact_type": "parameterized_reflex",
                    "knowledge": curated.get("entry"),
                }
        return {"ok": True, "skipped": True, "reason": "no_generalizable_lesson"}

    if not data.get("should_save"):
        return {"ok": True, "skipped": True, "reason": "model_declined"}

    artifact_type = str(data.get("artifact_type") or "procedural_playbook").strip().lower()
    if artifact_type == "alias_fact" and data.get("alias_key") and data.get("alias_value"):
        alias = mem.upsert_user_alias(
            alias_key=str(data["alias_key"]),
            value=str(data["alias_value"]),
            alias_type="repo" if str(data["alias_key"]).lower().startswith("repo:") else "entity",
            scope_type="global",
            confidence=min(0.85, float(data.get("confidence", 0.65) or 0.65)),
            source=signal,
            allow_overwrite_user=False,
        )
        return {"ok": True, "skipped": False, "signal": signal, "artifact_type": "alias_fact", "alias": alias}

    rule_text = _strip_raw_pixels(str(data.get("rule_text") or ""))
    if not rule_text:
        return {"ok": True, "skipped": True, "reason": "empty_rule_text"}

    inferred_type, inferred_key = infer_episode_scope(ep)
    scope_type = str(data.get("scope_type") or inferred_type)
    scope_key = str(data.get("scope_key") or (domain_hint if web_mode and domain_hint else app_hint))
    right_action = _strip_raw_pixels(str(data.get("right_action") or ""))
    raw_ops = data.get("ops") if isinstance(data.get("ops"), list) else _derive_ops_from_action(right_action, rule_text)
    ops = [_strip_raw_pixels(str(o)) for o in raw_ops if _strip_raw_pixels(str(o))]

    # Self-reflected outputs ALWAYS start as candidate (quarantined promotion)
    lesson = mem.upsert_lesson(
        scope_type=scope_type if scope_type in {"os", "app", "site", "global"} else "app",
        scope_key=scope_key,
        trigger_pattern=str(data.get("trigger_template") or ep.get("instruction") or ""),
        wrong_action=_strip_raw_pixels(str(data.get("wrong_action") or "")),
        right_action=right_action,
        rule_text=rule_text,
        confidence=min(0.85, float(data.get("confidence", 0.65) or 0.65)),
        status="candidate",
        source=signal,
    )
    k_scope = _scope_to_knowledge_scope(scope_type, rule_text, ops)
    curated = curate_knowledge_delta(
        op_type="ADD",
        payload={
            "kind": "reflex" if artifact_type == "parameterized_reflex" else "playbook",
            "pattern": str(data.get("trigger_template") or ep.get("instruction") or rule_text)[:200],
            "trigger_template": str(data.get("trigger_template") or "").strip(),
            "ops": ops,
            "scope_type": k_scope,
            "app_name": "" if k_scope in {"web", "global"} else scope_key,
            "confidence": min(0.85, float(data.get("confidence", 0.65) or 0.65)),
            "status": "candidate",
            "source": signal,
            "reason": rule_text,
            "post_condition": data.get("post_condition") if isinstance(data.get("post_condition"), dict) else {},
        },
        store=mem,
    )
    updated_skill = None
    # Preserve backward-compatible promotion to learned site SKILL.md once corroborated to 'active'
    if lesson.get("scope_type") == "site" and lesson.get("status") == "active":
        try:
            doc = reg.append_learned_rule(
                scope_type="site",
                scope_key=str(lesson.get("scope_key") or domain_hint),
                rule_text=str(lesson.get("rule_text") or ""),
                is_user_taught=False,
            )
            updated_skill = doc.to_summary()
        except Exception as exc:
            logger.warning("Failed to update learned site skill: %s", exc)
    result: dict[str, Any] = {
        "ok": True,
        "skipped": False,
        "signal": signal,
        "artifact_type": artifact_type,
        "lesson": lesson,
        "knowledge": curated.get("entry"),
    }
    if updated_skill is not None:
        result["skill"] = updated_skill
    return result


def consolidate_skills(
    *,
    store: MemoryStore | None = None,
    registry: SkillRegistry | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Trace2Skill offline batch consolidation: separate Error vs Success extraction, propose diffs only."""
    mem = store or memory_store
    reg = registry or skill_registry
    episodes = mem.list_episodes(limit=limit)

    error_rules: dict[str, list[str]] = {}
    success_rules: dict[str, list[str]] = {}

    for ep in episodes:
        inst = str(ep.get("instruction") or "").strip()
        if not inst:
            continue
        scope_t, scope_k = infer_episode_scope(ep)
        bucket_key = f"{scope_t}:{scope_k}"
        if not bool(ep.get("verified_ok", True)) or bool(ep.get("had_retries", False)):
            error_rules.setdefault(bucket_key, []).append(
                f"Avoid failing retry on '{inst[:80]}' (verify state before repeating)."
            )
        elif is_slow_success(ep):
            success_rules.setdefault(bucket_key, []).append(
                f"Prefer direct path for '{inst[:80]}' (compressed from {ep.get('step_count', 0)} steps)."
            )

    # Deduplicate and weight error-derived patches more conservatively than success-only drafts
    proposals: list[dict[str, Any]] = []
    all_keys = sorted(set(error_rules) | set(success_rules))
    for bkey in all_keys:
        stype, skey = bkey.split(":", 1)
        err_items = list(dict.fromkeys(error_rules.get(bkey) or []))
        ok_items = list(dict.fromkeys(success_rules.get(bkey) or []))
        proposed_lines = [*[f"- [error-weighted] {r}" for r in err_items[:3]], *[f"- [success-draft] {r}" for r in ok_items[:2]]]
        if not proposed_lines:
            continue
        existing_skill = reg.get_skill(f"learned-{stype}-{skey}")
        before_text = existing_skill.body if existing_skill else ""
        after_text = (before_text.rstrip() + "\n\n" if before_text else f"# Learned Rules ({skey})\n\n") + "\n".join(proposed_lines) + "\n"
        diff = "".join(
            difflib.unified_diff(
                before_text.splitlines(keepends=True),
                after_text.splitlines(keepends=True),
                fromfile=f"learned-{stype}-{skey}.md (current)",
                tofile=f"learned-{stype}-{skey}.md (proposed)",
            )
        )
        proposals.append(
            {
                "scope_type": stype,
                "scope_key": skey,
                "error_count": len(err_items),
                "success_count": len(ok_items),
                "proposed_rules": proposed_lines,
                "diff": diff,
                "applied": False,  # Never silently overwrite human-written SKILL.md files
            }
        )

    return {
        "ok": True,
        "episodes_scanned": len(episodes),
        "proposal_count": len(proposals),
        "proposals": proposals,
    }
