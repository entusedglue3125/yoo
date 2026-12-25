"""Parallel headless multi-step research runner (Skydive-style enumerate -> fetch -> notes -> verdict)."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from yoo_brain.browser_controller import fetch_url as _default_fetch_url
from yoo_brain.config import YOO_DIR, config_manager

logger = logging.getLogger("yoo_brain.research")

DEFAULT_MAX_ITEMS = 25
DEFAULT_README_MAX_BYTES = 4096
DEFAULT_CONCURRENCY = 5
DEFAULT_FETCH_TIMEOUT_S = 8.0

_GITHUB_RESERVED_PATHS = frozenset(
    {
        "login",
        "signin",
        "signup",
        "settings",
        "explore",
        "notifications",
        "marketplace",
        "topics",
        "trending",
        "orgs",
        "organizations",
        "features",
        "pricing",
        "about",
        "search",
        "pulls",
        "issues",
        "codespaces",
        "sponsors",
        "new",
        "dashboard",
    }
)

_GITHUB_USER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_GITHUB_URL_USER_RE = re.compile(r"github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))\b", re.IGNORECASE)
_EXPLICIT_USER_RE = re.compile(r"\b(?:github\s+user|user|username|account)\s+@?([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))\b", re.IGNORECASE)
_RESEARCH_INTENT_RE = re.compile(
    r"(?:"
    r"\bread\s+(?:each|every|all)\s+(?:readme|repo|repositor|page|doc)"
    r"|\bgo\s+into\s+(?:each|every|all)\s+(?:of\s+my\s+)?(?:repo|repositor)"
    r"|\bcompare\s+(?:all\s+|my\s+)?(?:repo|repositor|project)"
    r"|\bwhich\s+(?:is|are)\s+(?:my\s+)?best\s+(?:project|repo|repositor)"
    r"|\b(?:rank|rate|evaluate|review|audit|summarize)\s+(?:all\s+|each\s+)?(?:of\s+my\s+)?(?:repo|repositor|project|readme)"
    r"|\bbest\s+project\b.*\b(?:repo|repositor|github|readme)"
    r"|\b(?:repo|repositor|github|readme)\b.*\bbest\s+project\b"
    r")",
    re.IGNORECASE,
)
_GITHUB_HINT_RE = re.compile(r"\b(github|repo|repos|repositories|repository|readme)\b", re.IGNORECASE)

FetcherFn = Callable[..., Awaitable[dict[str, Any]]]
ProgressFn = Callable[[str], Any]
LLMFn = Callable[[str], Awaitable[str]]


def is_research_intent(goal: str) -> bool:
    """Return True when a goal is a read-only multi-step research/comparison task."""
    text = (goal or "").strip()
    if not text:
        return False
    return bool(_RESEARCH_INTENT_RE.search(text))


def is_github_research_intent(goal: str) -> bool:
    """Return True when a research goal targets GitHub repositories/READMEs."""
    text = (goal or "").strip()
    if not text:
        return False
    return bool(_RESEARCH_INTENT_RE.search(text) and _GITHUB_HINT_RE.search(text))


def _extract_github_user_from_text(text: str) -> str | None:
    if not text:
        return None
    for m in _GITHUB_URL_USER_RE.finditer(text):
        candidate = m.group(1)
        if candidate.lower() not in _GITHUB_RESERVED_PATHS:
            return candidate
    return None


def resolve_github_username(
    goal: str = "",
    *,
    active_window: str = "",
    memory_store: Any | None = None,
    skills_dir: Path | None = None,
) -> str | None:
    """Resolve GitHub username from instruction, active window, learned skill, memory, or env."""
    # 1. Explicit URL or username in the instruction
    from_goal = _extract_github_user_from_text(goal)
    if from_goal:
        return from_goal
    m_user = _EXPLICIT_USER_RE.search(goal or "")
    if m_user and m_user.group(1).lower() not in _GITHUB_RESERVED_PATHS:
        return m_user.group(1)

    # 2. Active browser window title / URL
    from_win = _extract_github_user_from_text(active_window)
    if from_win:
        return from_win

    # 3. Learned GitHub skill markdown files
    base_skills = skills_dir or (YOO_DIR / "skills")
    if base_skills.exists():
        for path in sorted(base_skills.rglob("*github*.md")):
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            found = _extract_github_user_from_text(content)
            if found:
                return found

    # 4. SQLite action_knowledge / lessons (optional duck-typed memory store)
    if memory_store is None:
        try:
            from yoo_brain.memory import memory_store as default_mem

            memory_store = default_mem
        except Exception:
            memory_store = None

    if memory_store is not None:
        try:
            if hasattr(memory_store, "list_action_knowledge"):
                for row in memory_store.list_action_knowledge(limit=50):
                    for key in ("action_op", "reason", "pattern"):
                        found = _extract_github_user_from_text(str(row.get(key) or ""))
                        if found:
                            return found
        except Exception:
            pass

    # 5. Environment variable fallback
    env_user = (os.getenv("YOO_GITHUB_USER") or "").strip()
    if env_user and env_user.lower() not in _GITHUB_RESERVED_PATHS:
        return env_user
    return None


async def _emit_progress(progress_cb: ProgressFn | None, message: str) -> None:
    if progress_cb is None:
        return
    try:
        res = progress_cb(message)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logger.debug("Research progress_cb failed: %s", exc)


def _extract_body_text(fetch_res: dict[str, Any]) -> str:
    for key in ("content", "text", "body", "markdown", "data"):
        val = fetch_res.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _clip_utf8(text: str, max_bytes: int = DEFAULT_README_MAX_BYTES) -> str:
    raw = (text or "").strip()
    encoded = raw.encode("utf-8")
    if len(encoded) <= max_bytes:
        return raw
    return encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip() + "\n...[truncated]"


def _is_rate_limit_or_private(res: dict[str, Any]) -> str | None:
    status = res.get("status_code") or res.get("status")
    err = str(res.get("error") or "").lower()
    if status == 429 or "rate limit" in err:
        return "GitHub API rate limit exceeded"
    if status == 403 and ("rate" in err or "limit" in err or not err):
        return "GitHub API rate limit or access denied (HTTP 403)"
    if status == 404:
        return "GitHub user or repositories not found / private (HTTP 404)"
    return None


async def _fetch_readme_for_repo(
    user: str,
    repo_name: str,
    default_branch: str,
    *,
    fetcher: FetcherFn,
    max_bytes: int,
    timeout_s: float,
) -> tuple[str, str]:
    """Fetch README excerpt trying HEAD/README.md -> HEAD/README.rst -> <default_branch>/README.md."""
    candidates: list[str] = [
        f"https://raw.githubusercontent.com/{user}/{repo_name}/HEAD/README.md",
        f"https://raw.githubusercontent.com/{user}/{repo_name}/HEAD/README.rst",
    ]
    if default_branch and default_branch.upper() != "HEAD":
        candidates.append(
            f"https://raw.githubusercontent.com/{user}/{repo_name}/{default_branch}/README.md"
        )
    headers = {"User-Agent": "yoo-os-agent/0.2"}
    for url in candidates:
        try:
            res = await asyncio.wait_for(
                fetcher(
                    url,
                    format="raw",
                    max_chars=max_bytes + 512,
                    timeout=timeout_s,
                    headers=headers,
                ),
                timeout=timeout_s + 1.0,
            )
        except Exception as exc:
            logger.debug("README fetch error for %s: %s", url, exc)
            continue
        status = res.get("status_code") or res.get("status")
        if res.get("ok") and (status is None or int(status) < 400):
            body = _extract_body_text(res)
            if body:
                return url, _clip_utf8(body, max_bytes=max_bytes)
    return "", ""


def _deterministic_synthesize_github(
    user: str,
    goal: str,
    notes: dict[str, dict[str, Any]],
    *,
    skipped_forks: int,
    skipped_archived: int,
) -> str:
    """Deterministic ranked verdict when no LLM callable/API key is available."""
    if not notes:
        return f"No non-fork, active public repositories were found for GitHub user '{user}'."

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for name, info in notes.items():
        stars = int(info.get("stars") or 0)
        readme_len = int(info.get("readme_len") or 0)
        has_desc = 1 if str(info.get("description") or "").strip() else 0
        lang = str(info.get("language") or "").strip()
        readme_bonus = min(readme_len / 500.0, 5.0)
        score = stars * 3.0 + readme_bonus + has_desc * 1.5 + (0.5 if lang else 0.0)
        scored.append((score, name, info))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_name, top_info = scored[0]

    lines: list[str] = [
        f"GitHub Portfolio Review for {user} ({len(notes)} repos inspected)",
        f"Top pick: {top_name} — {top_info.get('description') or 'Best documented/highest-signal project'}",
        "",
        "Ranked projects:",
    ]
    for rank, (score, name, info) in enumerate(scored[:10], start=1):
        lang = info.get("language") or "n/a"
        stars = int(info.get("stars") or 0)
        readme_status = f"{info.get('readme_len', 0)} chars README" if info.get("readme_len") else "no README"
        desc = (info.get("description") or "No description").strip()[:100]
        lines.append(f"{rank}. {name} ({lang}, {stars} stars, {readme_status}, score={score:.1f}) — {desc}")

    caveats: list[str] = []
    if skipped_forks:
        caveats.append(f"skipped {skipped_forks} fork(s)")
    if skipped_archived:
        caveats.append(f"skipped {skipped_archived} archived repo(s)")
    missing_readme = [n for n, i in notes.items() if not i.get("readme_len")]
    if missing_readme:
        caveats.append(f"{len(missing_readme)} repo(s) missing README")
    if caveats:
        lines.append("")
        lines.append("Caveats: " + "; ".join(caveats) + ".")
    return "\n".join(lines)


async def _synthesize_verdict(
    prompt: str,
    *,
    llm: LLMFn | None,
    fallback_text: str,
) -> str:
    if llm is not None:
        try:
            text = (await llm(prompt) or "").strip()
            if text:
                return text
        except Exception as exc:
            logger.warning("Research llm callable failed (%s); using fallback", exc)
            return fallback_text

    s = config_manager.settings
    if s.provider_mode == "demo" or not s.gemini_api_key:
        return fallback_text

    try:
        from google.genai import types

        client = config_manager.get_client()
        model_name = s.planner_model if s.planner_model not in {"ollama", "demo"} else "gemini-2.5-flash"
        cfg_kwargs: dict[str, Any] = {"temperature": 0.2}
        if model_name.startswith("gemini-2.5"):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        resp = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=model_name,
                contents=[prompt],
                config=types.GenerateContentConfig(**cfg_kwargs),
            ),
            timeout=25.0,
        )
        text = (resp.text or "").strip()
        if text:
            return text
    except Exception as exc:
        logger.warning("Research LLM synthesis fallback (%s: %s)", type(exc).__name__, exc)
    return fallback_text


def _build_github_synthesis_prompt(
    user: str,
    goal: str,
    notes: dict[str, dict[str, Any]],
    *,
    skipped_forks: int,
    skipped_archived: int,
) -> str:
    compact_items: list[str] = []
    for name, info in notes.items():
        excerpt = str(info.get("readme_excerpt") or "").replace("\r", "")[:1400]
        compact_items.append(
            f"### {name}\n"
            f"- URL: {info.get('url')}\n"
            f"- Language: {info.get('language') or 'n/a'} | Stars: {info.get('stars', 0)} | Updated: {info.get('pushed_at', '')}\n"
            f"- Description: {info.get('description') or '(none)'}\n"
            f"- README excerpt ({info.get('readme_len', 0)} chars):\n{excerpt or '(no README found)'}\n"
        )
    caveat_line = f"Skipped {skipped_forks} fork(s) and {skipped_archived} archived repo(s)."
    return (
        "You are Yoo's technical research synthesizer.\n"
        f"User goal: {goal}\n"
        f"GitHub user: {user}\n"
        f"Inspected repositories: {len(notes)} ({caveat_line})\n\n"
        "Using ONLY the README excerpts and metadata below:\n"
        "1. Name the TOP PICK clearly with concrete reasons from its README.\n"
        "2. Briefly rank/evaluate the notable projects (strengths & gaps).\n"
        "3. State caveats (missing READMEs, skipped forks/archived repos, limited stars/activity).\n\n"
        + "\n".join(compact_items)
    )


async def run_research_task(
    goal: str,
    *,
    github_user: str | None = None,
    urls: list[str] | None = None,
    max_items: int = DEFAULT_MAX_ITEMS,
    progress_cb: ProgressFn | None = None,
    llm: LLMFn | None = None,
    fetcher: FetcherFn | None = None,
    active_window: str = "",
    max_readme_bytes: int = DEFAULT_README_MAX_BYTES,
    concurrency: int = DEFAULT_CONCURRENCY,
    fetch_timeout_s: float = DEFAULT_FETCH_TIMEOUT_S,
    skip_forks: bool = True,
    skip_archived: bool = True,
) -> dict[str, Any]:
    """Execute a bounded, parallel headless research task and return a synthesized verdict."""
    t0 = time.perf_counter()
    active_fetcher = fetcher or _default_fetch_url
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "yoo-os-agent/0.2",
    }

    # Mode A: Explicit URL list research
    if urls:
        targets = [u.strip() for u in urls if str(u).strip()][: max(1, int(max_items))]
        sem = asyncio.Semaphore(max(1, int(concurrency)))
        notes: dict[str, dict[str, Any]] = {}
        sources: list[str] = []

        async def _fetch_one_url(idx: int, url: str) -> None:
            async with sem:
                try:
                    res = await asyncio.wait_for(
                        active_fetcher(
                            url,
                            format="markdown",
                            max_chars=max_readme_bytes,
                            timeout=fetch_timeout_s,
                            headers={"User-Agent": "yoo-os-agent/0.2"},
                        ),
                        timeout=fetch_timeout_s + 1.0,
                    )
                except Exception as exc:
                    notes[url] = {"url": url, "error": str(exc), "excerpt": ""}
                    await _emit_progress(progress_cb, f"[{idx}/{len(targets)}] Failed: {url}")
                    return
                body = _clip_utf8(_extract_body_text(res), max_bytes=max_readme_bytes)
                if res.get("ok") and body:
                    sources.append(url)
                    notes[url] = {"url": url, "excerpt": body, "len": len(body)}
                else:
                    notes[url] = {"url": url, "error": res.get("error") or "empty", "excerpt": ""}
                await _emit_progress(progress_cb, f"[{idx}/{len(targets)}] Fetched: {url}")

        await asyncio.gather(*(_fetch_one_url(i, u) for i, u in enumerate(targets, start=1)))
        fallback = "\n".join(
            f"- {u}: {(info.get('excerpt') or info.get('error') or '')[:160]}"
            for u, info in notes.items()
        )
        prompt = (
            f"User goal: {goal}\n"
            "Synthesize a clear, concise answer grounded ONLY in these fetched pages:\n\n"
            + "\n\n".join(
                f"### {u}\n{info.get('excerpt', '')[:1600]}"
                for u, info in notes.items()
                if info.get("excerpt")
            )
        )
        answer = await _synthesize_verdict(prompt, llm=llm, fallback_text=fallback)
        return {
            "ok": bool(sources),
            "verified": bool(sources),
            "method": "research_synthesis",
            "answer": answer,
            "sources": sources,
            "notes": notes,
            "count": len(sources),
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Mode B: GitHub repositories + READMEs research
    user = github_user or resolve_github_username(goal, active_window=active_window)
    if user is not None:
        user = user.strip().lstrip("@")
        if not _GITHUB_USER_RE.fullmatch(user) or user.lower() in _GITHUB_RESERVED_PATHS:
            msg = f"Invalid GitHub username: {user!r}."
            return {
                "ok": False,
                "verified": False,
                "method": "research_fallback",
                "fallback_to_browser": True,
                "error": msg,
                "answer": msg,
                "sources": [],
                "notes": {},
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
    if not user:
        msg = "Could not determine GitHub username from instruction, active window, or learned skills."
        return {
            "ok": False,
            "verified": False,
            "method": "research_fallback",
            "fallback_to_browser": True,
            "error": msg,
            "answer": msg,
            "sources": [],
            "notes": {},
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    per_page = max(25, min(100, int(max_items) + 10))
    repos_url = f"https://api.github.com/users/{user}/repos?per_page={per_page}&sort=updated"
    await _emit_progress(progress_cb, f"Listing public repositories for {user}...")
    try:
        repos_res = await asyncio.wait_for(
            active_fetcher(
                repos_url,
                format="raw",
                max_chars=1_000_000,
                timeout=fetch_timeout_s,
                headers=headers,
            ),
            timeout=fetch_timeout_s + 1.0,
        )
    except Exception as exc:
        msg = f"GitHub API request failed ({type(exc).__name__}: {exc}). Falling back to browser path."
        return {
            "ok": False,
            "verified": False,
            "method": "research_fallback",
            "fallback_to_browser": True,
            "error": msg,
            "answer": msg,
            "sources": [],
            "notes": {},
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    api_err = _is_rate_limit_or_private(repos_res)
    if api_err or not repos_res.get("ok"):
        msg = f"{api_err or repos_res.get('error') or 'GitHub API unavailable'}. Falling back to browser path."
        return {
            "ok": False,
            "verified": False,
            "method": "research_fallback",
            "fallback_to_browser": True,
            "error": msg,
            "answer": msg,
            "sources": [],
            "notes": {},
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    raw_body = _extract_body_text(repos_res)
    parsed_repos: Any = None
    try:
        parsed_repos = json.loads(raw_body) if raw_body else []
    except json.JSONDecodeError as exc:
        # fetch_url caps raw bodies (~200 KB); retry with a smaller per_page so JSON stays complete.
        retry_url = f"https://api.github.com/users/{user}/repos?per_page=20&sort=updated"
        try:
            retry_res = await asyncio.wait_for(
                active_fetcher(
                    retry_url,
                    format="raw",
                    max_chars=1_000_000,
                    timeout=fetch_timeout_s,
                    headers=headers,
                ),
                timeout=fetch_timeout_s + 1.0,
            )
            retry_body = _extract_body_text(retry_res)
            if retry_res.get("ok") and retry_body:
                parsed_repos = json.loads(retry_body)
                repos_url = retry_url
        except Exception:
            pass
        if parsed_repos is None:
            msg = f"Could not parse GitHub API JSON ({exc}). Falling back to browser path."
            return {
                "ok": False,
                "verified": False,
                "method": "research_fallback",
                "fallback_to_browser": True,
                "error": msg,
                "answer": msg,
                "sources": [],
                "notes": {},
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    if not isinstance(parsed_repos, list):
        msg = "Unexpected GitHub API response format. Falling back to browser path."
        return {
            "ok": False,
            "verified": False,
            "method": "research_fallback",
            "fallback_to_browser": True,
            "error": msg,
            "answer": msg,
            "sources": [],
            "notes": {},
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    skipped_forks = 0
    skipped_archived = 0
    selected_repos: list[dict[str, Any]] = []
    for repo in parsed_repos:
        if not isinstance(repo, dict):
            continue
        if skip_forks and repo.get("fork"):
            skipped_forks += 1
            continue
        if skip_archived and repo.get("archived"):
            skipped_archived += 1
            continue
        selected_repos.append(repo)

    selected_repos = selected_repos[: max(1, int(max_items))]
    total = len(selected_repos)
    notes_gh: dict[str, dict[str, Any]] = {}
    sources_gh: list[str] = [repos_url]
    sem = asyncio.Semaphore(max(1, int(concurrency)))

    async def _inspect_repo(idx: int, repo: dict[str, Any]) -> None:
        name = str(repo.get("name") or "").strip()
        if not name:
            return
        default_branch = str(repo.get("default_branch") or "HEAD").strip()
        async with sem:
            readme_url, excerpt = await _fetch_readme_for_repo(
                user,
                name,
                default_branch,
                fetcher=active_fetcher,
                max_bytes=max_readme_bytes,
                timeout_s=fetch_timeout_s,
            )
            if readme_url:
                sources_gh.append(readme_url)
            notes_gh[name] = {
                "url": str(repo.get("html_url") or f"https://github.com/{user}/{name}"),
                "stars": int(repo.get("stargazers_count") or 0),
                "language": repo.get("language") or "",
                "description": str(repo.get("description") or "").strip(),
                "pushed_at": str(repo.get("pushed_at") or "").strip(),
                "default_branch": default_branch,
                "readme_url": readme_url,
                "readme_len": len(excerpt),
                "readme_excerpt": excerpt,
            }
            await _emit_progress(progress_cb, f"[{idx}/{total}] Read README: {name}")

    await asyncio.gather(*(_inspect_repo(i, r) for i, r in enumerate(selected_repos, start=1)))

    fallback_verdict = _deterministic_synthesize_github(
        user,
        goal,
        notes_gh,
        skipped_forks=skipped_forks,
        skipped_archived=skipped_archived,
    )
    prompt = _build_github_synthesis_prompt(
        user,
        goal,
        notes_gh,
        skipped_forks=skipped_forks,
        skipped_archived=skipped_archived,
    )
    answer = await _synthesize_verdict(prompt, llm=llm, fallback_text=fallback_verdict)
    return {
        "ok": True,
        "verified": True,
        "method": "research_synthesis",
        "github_user": user,
        "answer": answer,
        "sources": sources_gh,
        "notes": notes_gh,
        "skipped_forks": skipped_forks,
        "skipped_archived": skipped_archived,
        "count": len(notes_gh),
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


__all__ = [
    "DEFAULT_CONCURRENCY",
    "DEFAULT_MAX_ITEMS",
    "DEFAULT_README_MAX_BYTES",
    "is_github_research_intent",
    "is_research_intent",
    "resolve_github_username",
    "run_research_task",
]
