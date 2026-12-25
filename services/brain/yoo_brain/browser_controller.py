"""Local-first Browser Controller (`browse` CLI, lightweight `fetch`, and CDP fallback) for Yoo.

Integrates the local-first capabilities of `vendor/browserbase-skills` (`browser`,
`safe-browser`, and `fetch`) without requiring Browserbase cloud API keys or paid
services, alongside Yoo's existing optional CDP/Playwright helper (from `vendor/NOCA`).

Split routing policy:
  - **On-screen / active browser window (default for interactive user tasks):**
    Drive the visible browser directly via Yoo's desktop/visual grounding
    (`actuation-rs` + OmniParser v2, shortcuts, hover/click/type). Do NOT run
    `fetch_url()` or spawn `browse --local` for active logged-in windows.
  - **Background / headless / read-only tasks:**
    1. `fetch_url()` — lightweight HTTP fetch for static HTML/docs/JSON (supports
       `format="markdown"` or `"text"` to strip scripts/styles/nav/attributes).
    2. `BrowseCLIController` — local `browse` CLI (`--local` isolated by default;
       `--auto-connect`/`--cdp` only when explicitly attached/requested). Prefer
       `get_markdown()` for reading and capped `snapshot()` for clicking refs.
    3. Pixel / Accessibility fallback if background DOM/CLI control fails.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen

import httpx

DEFAULT_CDP_URL = os.environ.get("YOO_BROWSER_CDP_URL", "http://127.0.0.1:9222")
_PARTIAL_DOWNLOAD_SUFFIXES = (".crdownload", ".part", ".tmp")

_LOCAL_BROWSER_CANDIDATES = (
    "google-chrome-stable",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "brave-browser",
)
_LINUX_NON_BB_MARKERS = ("xdg-open", "run-mailcap", "sensible-browser", "mailcap")
_BROWSE_ALLOWED_MODES = ("local", "auto-connect", "cdp", "remote")
_BROWSE_SAFE_ACTIONS = {
    "open",
    "reload",
    "back",
    "forward",
    "snapshot",
    "refs",
    "get",
    "click",
    "click_xy",
    "hover",
    "type",
    "fill",
    "select",
    "upload",
    "press",
    "mouse",
    "highlight",
    "is",
    "wait",
    "tab",
    "status",
    "stop",
    "screenshot",
}
_CLOUD_CLI_ARGS = {"--remote", "cloud", "--verified", "--proxies", "--persist", "--context-id"}
_DEFAULT_FETCH_MAX_CHARS = 24000
_DEFAULT_SNAPSHOT_MAX_CHARS = 6000
_DEFAULT_FETCH_TIMEOUT = 15.0
_MAX_FETCH_REDIRECTS = 5
_BOT_GATE_STATUS_CODES = {403, 429, 503}
_ATTACHED_MODES = {"auto-connect", "cdp"}


# ---------------------------------------------------------------------------
# Binary discovery (avoids colliding with Debian/Ubuntu /usr/bin/browse -> xdg-open)
# ---------------------------------------------------------------------------


def _is_non_browserbase_browse_wrapper(path: Path) -> bool:
    """Return True if `path` is Linux's `xdg-open` / `run-mailcap` symlink, not Browserbase CLI."""
    try:
        resolved = path.resolve()
        resolved_name = resolved.name.lower()
        if resolved_name in _LINUX_NON_BB_MARKERS:
            return True
        if resolved.is_file() and resolved.stat().st_size < 16384:
            head = resolved.read_text(encoding="utf-8", errors="ignore")[:512].lower()
            if "xdg-open" in head or "run-mailcap" in head or "registered default application" in head:
                return True
    except OSError:
        return False
    return False


def find_browse_binary() -> str | None:
    """Locate the real Browserbase `browse` CLI binary, ignoring Linux `xdg-open` symlinks."""
    override = os.environ.get("YOO_BROWSE_BIN", "").strip()
    candidates: list[str] = []
    if override:
        candidates.append(override)

    path_hit = shutil.which("browse")
    if path_hit:
        candidates.append(path_hit)

    home = Path.home()
    candidates.extend(
        [
            str(home / ".local" / "bin" / "browse"),
            str(home / ".npm-global" / "bin" / "browse"),
            str(home / ".local" / "lib" / "node_modules" / ".bin" / "browse"),
            "/usr/local/bin/browse",
        ]
    )

    seen: set[str] = set()
    for raw in candidates:
        if not raw or raw in seen:
            continue
        seen.add(raw)
        p = Path(raw).expanduser()
        if not (p.is_file() and os.access(p, os.X_OK)):
            continue
        if _is_non_browserbase_browse_wrapper(p):
            continue
        return str(p)
    return None


def find_local_browser_binary() -> str | None:
    """Find an installed local Chromium-family browser (Chrome, Chromium, or Brave)."""
    for name in _LOCAL_BROWSER_CANDIDATES:
        hit = shutil.which(name)
        if hit:
            return hit
    return None


def linux_install_hints() -> dict[str, Any]:
    """Return concrete Linux installation commands when `browse` CLI or Chrome is missing."""
    path_browse = shutil.which("browse")
    xdg_collision = bool(path_browse and _is_non_browserbase_browse_wrapper(Path(path_browse)))
    return {
        "xdg_open_collision": xdg_collision,
        "colliding_path": path_browse if xdg_collision else None,
        "install_browse_cli": "npm install -g browse",
        "install_chrome_linux": "sudo apt install google-chrome-stable",
        "existing_browser_note": (
            "If Brave or Chromium is already installed, launch with "
            "`--remote-debugging-port=9222 --remote-allow-origins=*` and use "
            "`browse open <url> --auto-connect` or `--cdp http://127.0.0.1:9222`. "
            "Note: `browse stop` terminates the attached browser process."
        ),
    }


# ---------------------------------------------------------------------------
# safe-browser inspired domain allowlist enforcement & audit log
# ---------------------------------------------------------------------------


def normalize_domain_pattern(pattern: str) -> str:
    """Normalize a domain allowlist entry (strip scheme, port, trailing dot, leading `*.`)."""
    raw = (pattern or "").strip().lower()
    if not raw:
        return ""
    if "://" in raw:
        raw = urlparse(raw).hostname or ""
    raw = raw.split("/", 1)[0].split(":", 1)[0].strip().rstrip(".")
    if raw.startswith("*."):
        raw = raw[2:]
    return raw


def parse_env_allowed_domains() -> list[str]:
    """Read optional default domain allowlist from YOO_BROWSER_ALLOWED_DOMAINS."""
    raw = os.environ.get("YOO_BROWSER_ALLOWED_DOMAINS", "").strip()
    if not raw:
        return []
    return [d for d in (normalize_domain_pattern(x) for x in raw.split(",")) if d]


def is_url_allowed(
    url: str,
    allowed_domains: list[str] | tuple[str, ...] | None = None,
) -> tuple[bool, str]:
    """Validate URL scheme (`http`/`https`) and optional domain allowlist (exact or subdomain)."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        return False, f"Only http:// and https:// URLs are permitted (got scheme {parsed.scheme!r})."
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return False, "URL is missing a valid hostname."

    if not allowed_domains:
        return True, "allowed_no_allowlist"

    normalized = [d for d in (normalize_domain_pattern(entry) for entry in allowed_domains) if d]
    if not normalized:
        return True, "allowed_no_allowlist"

    for dom in normalized:
        if host == dom or host.endswith("." + dom):
            return True, f"allowed_domain:{dom}"
    return False, f"Blocked off-domain host '{host}'. Allowed domains: {', '.join(normalized)}"


@dataclass
class AuditEntry:
    timestamp: float
    surface: str
    action: str
    url: str
    host: str
    decision: str  # "allow" | "block"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SafeBrowseGuard:
    """Tracks allow/block decisions for constrained autonomous web tasks."""

    def __init__(self, max_entries: int = 200) -> None:
        self._max_entries = max(10, max_entries)
        self._entries: list[AuditEntry] = []

    def check_url(
        self,
        url: str,
        *,
        surface: str,
        action: str,
        allowed_domains: list[str] | tuple[str, ...] | None = None,
    ) -> tuple[bool, str]:
        ok, reason = is_url_allowed(url, allowed_domains)
        host = (urlparse(url).hostname or "").lower().rstrip(".")
        self._entries.append(
            AuditEntry(
                timestamp=time.time(),
                surface=surface,
                action=action,
                url=url[:300],
                host=host,
                decision="allow" if ok else "block",
                reason=reason,
            )
        )
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries :]
        return ok, reason

    def record(self, *, surface: str, action: str, url: str, decision: str, reason: str) -> None:
        host = (urlparse(url).hostname or "").lower().rstrip(".") if url else ""
        self._entries.append(
            AuditEntry(
                timestamp=time.time(),
                surface=surface,
                action=action,
                url=url[:300],
                host=host,
                decision=decision,
                reason=reason,
            )
        )
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries :]

    def list_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self._entries[-max(1, limit) :]]

    def clear(self) -> None:
        self._entries.clear()


safe_browse_guard = SafeBrowseGuard()


# ---------------------------------------------------------------------------
# Lightweight `fetch` tool (no browser launch, no Browserbase API key)
# ---------------------------------------------------------------------------


_STRIP_TAGS = {"script", "style", "noscript", "svg", "nav"}


class _VisibleTextExtractor(HTMLParser):
    def __init__(self, *, strip_nav: bool = False) -> None:
        super().__init__()
        self._skip_tags = _STRIP_TAGS if strip_nav else {"script", "style", "noscript", "svg"}
        self._skip_stack: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._skip_tags:
            self._skip_stack.append(t)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_stack and t in self._skip_tags:
            # Pop matching tag (or top if HTML is slightly malformed)
            if t in self._skip_stack:
                while self._skip_stack:
                    if self._skip_stack.pop() == t:
                        break

    def handle_data(self, data: str) -> None:
        if not self._skip_stack:
            txt = data.strip()
            if txt:
                self.parts.append(txt)


class _MarkdownExtractor(HTMLParser):
    """Lightweight dependency-free HTML-to-markdown stripper (drops script/style/nav/attrs)."""

    _HEADING_PREFIX = {"h1": "# ", "h2": "## ", "h3": "### ", "h4": "#### ", "h5": "##### ", "h6": "###### "}
    _BLOCK_TAGS = {"p", "div", "section", "article", "main", "header", "footer", "blockquote", "pre", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_stack: list[str] = []
        self._out: list[str] = []
        self._link_href: str | None = None
        self._link_text: list[str] = []

    def _emit_newline(self, count: int = 1) -> None:
        if not self._out:
            return
        tail = "".join(self._out[-2:])
        existing = len(tail) - len(tail.rstrip("\n"))
        if existing < count:
            self._out.append("\n" * (count - existing))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _STRIP_TAGS:
            self._skip_stack.append(t)
            return
        if self._skip_stack:
            return
        if t in self._HEADING_PREFIX:
            self._emit_newline(2)
            self._out.append(self._HEADING_PREFIX[t])
        elif t == "li":
            self._emit_newline(1)
            self._out.append("- ")
        elif t == "br":
            self._out.append("\n")
        elif t in self._BLOCK_TAGS:
            self._emit_newline(2 if t in {"p", "section", "article", "main", "blockquote", "pre"} else 1)
        elif t == "a":
            href = dict(attrs).get("href") or ""
            if href.startswith(("http://", "https://", "/")):
                self._link_href = href
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_stack and t in _STRIP_TAGS:
            if t in self._skip_stack:
                while self._skip_stack:
                    if self._skip_stack.pop() == t:
                        break
            return
        if self._skip_stack:
            return
        if t == "a" and self._link_href is not None:
            label = re.sub(r"\s+", " ", "".join(self._link_text)).strip()
            href = self._link_href
            self._link_href = None
            self._link_text = []
            if label:
                self._out.append(f"[{label}]({href}) ")
        elif t in self._HEADING_PREFIX or t in self._BLOCK_TAGS:
            self._emit_newline(2 if t in self._HEADING_PREFIX or t in {"p", "pre"} else 1)
        elif t == "li":
            self._emit_newline(1)

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        cleaned = re.sub(r"\s+", " ", data)
        if not cleaned.strip():
            return
        if self._link_href is not None:
            self._link_text.append(cleaned)
        else:
            self._out.append(cleaned.strip() + " ")

    def get_markdown(self) -> str:
        text = "".join(self._out)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def _extract_visible_text(html: str, *, strip_nav: bool = False) -> str:
    parser = _VisibleTextExtractor(strip_nav=strip_nav)
    try:
        parser.feed(html)
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def _extract_markdown(html: str) -> str:
    parser = _MarkdownExtractor()
    try:
        parser.feed(html)
    except Exception:
        return _extract_visible_text(html, strip_nav=True)
    return parser.get_markdown()


def _truncate_snapshot_text(text: str, max_chars: int = _DEFAULT_SNAPSHOT_MAX_CHARS) -> tuple[str, bool]:
    """Cap `browse snapshot` output so heavy pages don't flood the context window."""
    limit = max(500, min(50_000, int(max_chars)))
    if len(text) <= limit:
        return text, False
    notice = (
        f"\n...[truncated from {len(text)} to {limit} chars; "
        "use --filter / --max-depth for targeted refs, or `browse get markdown` for reading]"
    )
    return text[:limit].rstrip() + notice, True


def _detect_needs_browser(status_code: int, content_type: str, body: str) -> tuple[bool, str]:
    """Heuristic check for SPA shells or bot gates that warrant escalating to `browse`."""
    ctype = (content_type or "").lower()
    if "json" in ctype or "text/plain" in ctype or "xml" in ctype:
        return False, ""
    if status_code in _BOT_GATE_STATUS_CODES:
        return True, f"http_{status_code}"
    if "html" in ctype:
        lower = body.lower()
        if any(marker in lower for marker in ("checking your browser", "enable javascript", "cf-browser-verification")):
            return True, "bot_or_js_gate"
        visible = _extract_visible_text(body)
        if len(visible) < 40 and any(tok in lower for tok in ("id=\"root\"", "id='root'", "id=\"app\"", "id=\"__next\"", "<script")):
            return True, "empty_js_shell"
    return False, ""


async def fetch_url(
    url: str,
    *,
    allowed_domains: list[str] | tuple[str, ...] | None = None,
    follow_redirects: bool = True,
    max_chars: int = _DEFAULT_FETCH_MAX_CHARS,
    format: str = "raw",  # "raw" | "text" | "markdown"
    timeout: float = _DEFAULT_FETCH_TIMEOUT,
    headers: dict[str, str] | None = None,
    guard: SafeBrowseGuard | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch static HTML/JSON/text without launching a browser or using Browserbase cloud.

    Pass `format="markdown"` or `format="text"` on HTML pages to strip `<script>`,
    `<style>`, `<noscript>`, `<svg>`, `<nav>`, and raw HTML attributes before truncation.
    """
    active_guard = guard or safe_browse_guard
    eff_allowlist = list(allowed_domains) if allowed_domains is not None else parse_env_allowed_domains()
    fmt = (format or "raw").strip().lower()
    if fmt not in {"raw", "text", "markdown"}:
        return {"ok": False, "url": url, "error": f"Invalid format '{format}'. Use: raw, text, markdown."}

    ok, reason = active_guard.check_url(
        url,
        surface="fetch",
        action="fetch",
        allowed_domains=eff_allowlist or None,
    )
    if not ok:
        return {"ok": False, "blocked": True, "url": url, "error": reason}

    started = time.perf_counter()
    req_headers = {"User-Agent": "YooLocalFetch/0.2 (+local-first)"}
    if headers:
        req_headers.update(headers)

    current_url = url.strip()
    hops = 0
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
        ) as client:
            while True:
                resp = await client.get(current_url, headers=req_headers)
                if follow_redirects and resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if location and hops < _MAX_FETCH_REDIRECTS:
                        next_url = urljoin(current_url, location)
                        redir_ok, redir_reason = active_guard.check_url(
                            next_url,
                            surface="fetch",
                            action="redirect",
                            allowed_domains=eff_allowlist or None,
                        )
                        if not redir_ok:
                            return {
                                "ok": False,
                                "blocked": True,
                                "url": url,
                                "final_url": next_url,
                                "status_code": resp.status_code,
                                "untrusted_content": True,
                                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                                "error": f"Redirect blocked: {redir_reason}",
                            }
                        current_url = next_url
                        hops += 1
                        continue
                break
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "url": url,
            "final_url": current_url,
            "error": f"{type(exc).__name__}: {exc}",
            "needs_browser": False,
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
        }

    raw_text = resp.text or ""
    content_type = resp.headers.get("content-type", "")
    parsed_json: Any = None
    if "json" in content_type.lower():
        try:
            parsed_json = resp.json()
        except ValueError:
            parsed_json = None

    needs_browser, nb_reason = _detect_needs_browser(resp.status_code, content_type, raw_text)
    processed_text = raw_text
    if fmt in {"text", "markdown"} and "html" in content_type.lower():
        processed_text = _extract_markdown(raw_text) if fmt == "markdown" else _extract_visible_text(raw_text, strip_nav=True)
    limit = max(200, min(200_000, int(max_chars)))
    truncated = len(processed_text) > limit
    body = processed_text[:limit]

    return {
        "ok": 200 <= resp.status_code < 400,
        "url": url,
        "final_url": str(resp.url),
        "status_code": resp.status_code,
        "headers": dict(resp.headers),
        "content_type": content_type,
        "encoding": resp.encoding or "utf-8",
        "format": fmt,
        "raw_length": len(raw_text),
        "content": body,
        "json": parsed_json,
        "truncated": truncated,
        "redirects": hops,
        "needs_browser": needs_browser,
        "needs_browser_reason": nb_reason,
        "untrusted_content": True,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


# ---------------------------------------------------------------------------
# Local-first `browse` CLI wrapper with cloud guard + safe-browser allowlist
# ---------------------------------------------------------------------------


def _has_browserbase_api_key() -> bool:
    return bool(os.environ.get("BROWSERBASE_API_KEY", "").strip())


def _sanitized_local_env() -> dict[str, str]:
    """Strip BROWSERBASE_API_KEY and auto-set CHROME_PATH for Brave/Chromium on Linux."""
    env = dict(os.environ)
    env.pop("BROWSERBASE_API_KEY", None)
    if not env.get("CHROME_PATH"):
        detected = find_local_browser_binary()
        if detected:
            env["CHROME_PATH"] = detected
    return env


def _is_loopback_cdp_target(value: str) -> bool:
    """Return True if a `--cdp` target is a bare port or local loopback endpoint."""
    raw = (value or "").strip()
    if not raw:
        return False
    if raw.isdigit():
        return True
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").lower().rstrip(".")
    return host in {"127.0.0.1", "localhost", "::1"}


def _extract_positional_args(args: list[str]) -> list[str]:
    """Return positional arguments, skipping known browse flags and their values."""
    value_flags = {"-s", "--session", "--cdp", "--wait", "--timeout", "--target-id", "--chrome-arg", "--ignore-default-chrome-arg"}
    positionals: list[str] = []
    skip_next = False
    for tok in args:
        if skip_next:
            skip_next = False
            continue
        if tok in value_flags:
            skip_next = True
            continue
        if tok.startswith("-"):
            continue
        positionals.append(tok)
    return positionals


@dataclass
class BrowseCLIController:
    """Wrapper around Browserbase's local `browse` CLI with strict local-first guards."""

    default_mode: str = "local"  # "local" | "auto-connect" | "cdp"
    cdp_url: str | None = None
    allowed_domains: list[str] = field(default_factory=parse_env_allowed_domains)
    allow_cloud: bool = False
    binary_resolver: Any = find_browse_binary
    guard: SafeBrowseGuard = field(default_factory=lambda: safe_browse_guard)
    _last_open_mode: str | None = field(default=None, init=False, repr=False)

    def _effective_allowlist(self, override: list[str] | tuple[str, ...] | None) -> list[str]:
        if override is not None:
            return [d for d in (normalize_domain_pattern(x) for x in override) if d]
        return [d for d in (normalize_domain_pattern(x) for x in self.allowed_domains) if d]

    def _validate_mode_and_cloud_guard(
        self,
        *,
        mode: str,
        args: list[str],
        allow_cloud: bool | None = None,
        action: str = "",
    ) -> tuple[bool, str, str]:
        """Validate session mode and hard-block accidental cloud calls (including `env remote`)."""
        resolved_mode = (mode or self.default_mode or "local").strip().lower()
        if resolved_mode not in _BROWSE_ALLOWED_MODES:
            return False, resolved_mode, f"Invalid browse mode '{resolved_mode}'. Use: local, auto-connect, cdp."

        act_low = (action or "").strip().lower()
        low_args = [a.lower() for a in args]
        wants_env_remote = (
            (act_low == "env" and any(a == "remote" or a.startswith("remote=") for a in low_args))
            or any(low_args[i] == "env" and i + 1 < len(low_args) and low_args[i + 1] == "remote" for i in range(len(low_args)))
        )
        cloud_permitted = self.allow_cloud if allow_cloud is None else bool(allow_cloud)
        wants_cloud = (
            resolved_mode == "remote"
            or wants_env_remote
            or any(a.split("=", 1)[0] in _CLOUD_CLI_ARGS for a in low_args)
        )
        # Guard `--cdp` against remote/cloud WebSocket endpoints when cloud is disabled
        if not wants_cloud:
            for idx, tok in enumerate(args):
                low = tok.lower()
                cdp_val: str | None = None
                if low == "--cdp" and idx + 1 < len(args):
                    cdp_val = args[idx + 1]
                elif low.startswith("--cdp="):
                    cdp_val = tok.split("=", 1)[1]
                if cdp_val is not None and not _is_loopback_cdp_target(cdp_val):
                    wants_cloud = True
                    break

        if wants_cloud:
            if not _has_browserbase_api_key():
                return (
                    False,
                    resolved_mode,
                    "Blocked Browserbase cloud call: BROWSERBASE_API_KEY is not set. Use --local or --auto-connect.",
                )
            if not cloud_permitted:
                return (
                    False,
                    resolved_mode,
                    "Blocked Browserbase cloud call: local-first policy is enabled (allow_cloud=False).",
                )
        return True, resolved_mode, "ok"

    def build_command(
        self,
        action: str,
        args: list[str] | None = None,
        *,
        mode: str | None = None,
        cdp_url: str | None = None,
        allowed_domains: list[str] | tuple[str, ...] | None = None,
        allow_cloud: bool | None = None,
        allow_kill_attached: bool = False,
        binary_path: str | None = None,
    ) -> tuple[list[str] | None, str | None]:
        """Build a validated `browse` CLI argv list or return `(None, error_message)`."""
        act = (action or "").strip().lower()
        raw_args = [str(a) for a in (args or [])]
        if act == "env":
            ok_env, _, env_err = self._validate_mode_and_cloud_guard(
                mode=mode or self.default_mode,
                args=raw_args,
                allow_cloud=allow_cloud,
                action=act,
            )
            if not ok_env:
                self.guard.record(surface="browse_cli", action=act, url="", decision="block", reason=env_err)
                return None, env_err
            return None, f"Unsupported browse action '{action}'."
        if act == "cloud":
            if not _has_browserbase_api_key():
                err = "Blocked Browserbase cloud call: BROWSERBASE_API_KEY is not set. Use --local or --auto-connect."
                self.guard.record(surface="browse_cli", action=act, url="", decision="block", reason=err)
                return None, err
            if not (self.allow_cloud if allow_cloud is None else bool(allow_cloud)):
                err = "Blocked Browserbase cloud call: local-first policy is enabled (allow_cloud=False)."
                self.guard.record(surface="browse_cli", action=act, url="", decision="block", reason=err)
                return None, err
        elif act == "cdp":
            eff_allowlist = self._effective_allowlist(allowed_domains)
            if eff_allowlist:
                err = "Blocked raw `cdp` subcommand while safe-browser domain allowlist is active."
                self.guard.record(surface="browse_cli", action=act, url="", decision="block", reason=err)
                return None, err
        elif act not in _BROWSE_SAFE_ACTIONS:
            return None, f"Unsupported browse action '{action}'."

        ok_mode, resolved_mode, mode_err = self._validate_mode_and_cloud_guard(
            mode=mode or self.default_mode,
            args=raw_args,
            allow_cloud=allow_cloud,
            action=act,
        )
        if not ok_mode:
            self.guard.record(surface="browse_cli", action=act, url="", decision="block", reason=mode_err)
            return None, mode_err

        # Protect the user's attached Brave/Chrome browser and unsaved tabs from `browse stop`
        if act == "stop" and not allow_kill_attached:
            active_mode = (mode or self._last_open_mode or self.default_mode or "local").strip().lower()
            if active_mode in _ATTACHED_MODES:
                err = (
                    f"Blocked `browse stop` on attached browser (mode={active_mode}) to prevent "
                    "terminating your browser and unsaved tabs. Pass allow_kill_attached=True to override."
                )
                self.guard.record(surface="browse_cli", action=act, url="", decision="block", reason=err)
                return None, err

        # Strip caller-supplied conflicting mode flags so our explicit mode always wins on `open`
        cleaned_args = [
            a for a in raw_args if a.lower().split("=", 1)[0] not in {"--local", "--auto-connect", "--remote"}
        ]
        positionals = _extract_positional_args(cleaned_args)
        if act == "open":
            if not positionals:
                return None, "`browse open` requires a URL."
            target_url = positionals[0]
            eff_allowlist = self._effective_allowlist(allowed_domains)
            url_ok, url_reason = self.guard.check_url(
                target_url,
                surface="browse_cli",
                action="open",
                allowed_domains=eff_allowlist or None,
            )
            if not url_ok:
                return None, url_reason

            if resolved_mode == "local":
                cleaned_args.append("--local")
            elif resolved_mode == "auto-connect":
                cleaned_args.append("--auto-connect")
            elif resolved_mode == "cdp":
                target_cdp = (cdp_url or self.cdp_url or DEFAULT_CDP_URL).strip()
                if not _is_loopback_cdp_target(target_cdp):
                    if not _has_browserbase_api_key():
                        err = "Blocked non-loopback `--cdp` endpoint: BROWSERBASE_API_KEY is not set."
                        self.guard.record(surface="browse_cli", action=act, url=target_cdp, decision="block", reason=err)
                        return None, err
                    if not (self.allow_cloud if allow_cloud is None else bool(allow_cloud)):
                        err = "Blocked non-loopback `--cdp` endpoint: local-first policy is enabled (allow_cloud=False)."
                        self.guard.record(surface="browse_cli", action=act, url=target_cdp, decision="block", reason=err)
                        return None, err
                if not any(a.lower().split("=", 1)[0] == "--cdp" for a in cleaned_args):
                    cleaned_args.extend(["--cdp", target_cdp])
            elif resolved_mode == "remote":
                cleaned_args.append("--remote")

        elif act == "tab" and len(positionals) >= 2 and positionals[0].lower() == "new":
            target_url = positionals[1]
            eff_allowlist = self._effective_allowlist(allowed_domains)
            url_ok, url_reason = self.guard.check_url(
                target_url,
                surface="browse_cli",
                action="tab_new",
                allowed_domains=eff_allowlist or None,
            )
            if not url_ok:
                return None, url_reason

        bin_path = binary_path or self.binary_resolver()
        if not bin_path:
            hints = linux_install_hints()
            collision = (
                f" Note: '{hints['colliding_path']}' is Linux xdg-open, not the Browserbase browse CLI."
                if hints["xdg_open_collision"]
                else ""
            )
            return None, f"`browse` CLI not installed.{collision} Install with: {hints['install_browse_cli']}"

        return [bin_path, act, *cleaned_args], None

    def status(self) -> dict[str, Any]:
        browse_bin = self.binary_resolver()
        chrome_bin = find_local_browser_binary()
        hints = linux_install_hints()
        return {
            "installed": bool(browse_bin),
            "binary": browse_bin,
            "local_browser": chrome_bin,
            "default_mode": self.default_mode,
            "allow_cloud": self.allow_cloud,
            "browserbase_key_present": _has_browserbase_api_key(),
            "allowed_domains": list(self.allowed_domains),
            "xdg_open_collision": hints["xdg_open_collision"],
            "install_hints": hints if (not browse_bin or not chrome_bin) else None,
        }

    async def run(
        self,
        action: str,
        args: list[str] | None = None,
        *,
        mode: str | None = None,
        cdp_url: str | None = None,
        allowed_domains: list[str] | tuple[str, ...] | None = None,
        allow_cloud: bool | None = None,
        allow_kill_attached: bool = False,
        snapshot_max_chars: int = _DEFAULT_SNAPSHOT_MAX_CHARS,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Execute a validated local-first `browse` CLI command."""
        cmd, err = self.build_command(
            action,
            args,
            mode=mode,
            cdp_url=cdp_url,
            allowed_domains=allowed_domains,
            allow_cloud=allow_cloud,
            allow_kill_attached=allow_kill_attached,
        )
        if err or not cmd:
            blocked = bool(err and err.lower().startswith("blocked"))
            return {"ok": False, "blocked": blocked, "error": err or "Failed to build browse command."}

        act = action.strip().lower()
        eff_mode = (mode or self.default_mode).strip().lower()
        cloud_run = eff_mode == "remote" or act == "cloud"
        sub_env = dict(os.environ) if cloud_run else _sanitized_local_env()

        def _exec() -> dict[str, Any]:
            started = time.perf_counter()
            try:
                proc = subprocess.run(
                    cmd,
                    env=sub_env,
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                return {
                    "ok": False,
                    "fallback": True,
                    "command": cmd,
                    "error": f"`browse {action}` timed out after {timeout:.0f}s.",
                }
            except OSError as exc:
                return {"ok": False, "fallback": True, "command": cmd, "error": str(exc)}
            stdout = (proc.stdout or "").strip()
            out: dict[str, Any] = {
                "ok": proc.returncode == 0,
                "fallback": proc.returncode != 0,
                "command": cmd,
                "returncode": proc.returncode,
                "stdout": stdout,
                "stderr": (proc.stderr or "").strip(),
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
            }
            if act == "snapshot" and proc.returncode == 0:
                orig_len = len(stdout)
                capped, truncated = _truncate_snapshot_text(stdout, max_chars=snapshot_max_chars)
                out["stdout"] = capped
                out["truncated"] = truncated
                out["original_chars"] = orig_len
            return out

        res = await asyncio.to_thread(_exec)
        if res.get("ok"):
            if act == "open":
                self._last_open_mode = eff_mode
            elif act == "stop":
                self._last_open_mode = None
        return res

    async def open(
        self,
        url: str,
        *,
        mode: str | None = None,
        wait: str | None = None,
        allowed_domains: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        args = [url]
        if wait in {"load", "domcontentloaded", "networkidle"}:
            args.extend(["--wait", wait])
        return await self.run("open", args, mode=mode, allowed_domains=allowed_domains)

    async def snapshot(
        self,
        *,
        full: bool = False,
        compact: bool = False,
        max_chars: int = _DEFAULT_SNAPSHOT_MAX_CHARS,
    ) -> dict[str, Any]:
        # browse@0.12.0 returns compact snapshots by default; --compact is deprecated and -c errors
        # Output is capped at `max_chars` (default 6000) to avoid flooding context windows.
        return await self.run("snapshot", ["--full"] if full else [], snapshot_max_chars=max_chars)

    async def get_markdown(self, selector: str | None = None) -> dict[str, Any]:
        """Prefer `browse get markdown` over `snapshot` when reading page content (no ref clicking)."""
        return await self.get("markdown", selector)

    async def get(self, prop: str, selector: str | None = None) -> dict[str, Any]:
        args = [prop] + ([selector] if selector else [])
        return await self.run("get", args)

    async def click(self, ref_or_selector: str) -> dict[str, Any]:
        return await self.run("click", [ref_or_selector])

    async def fill(self, selector: str, value: str, *, press_enter: bool = False) -> dict[str, Any]:
        args = [selector, value] + (["--press-enter"] if press_enter else [])
        return await self.run("fill", args)

    async def type_text(self, text: str) -> dict[str, Any]:
        return await self.run("type", [text])

    async def press(self, key: str) -> dict[str, Any]:
        return await self.run("press", [key])

    async def wait(self, wait_type: str, arg: str | None = None) -> dict[str, Any]:
        args = [wait_type] + ([str(arg)] if arg is not None else [])
        return await self.run("wait", args)

    async def stop(self, *, mode: str | None = None, allow_kill_attached: bool = False) -> dict[str, Any]:
        return await self.run("stop", [], mode=mode, allow_kill_attached=allow_kill_attached)


browse_cli = BrowseCLIController()


# ---------------------------------------------------------------------------
# Existing optional CDP/Playwright helper (from NOCA)
# ---------------------------------------------------------------------------


def cdp_version_ready(cdp_url: str | None = None, timeout: float = 0.6) -> dict[str, Any] | None:
    """Probe a Chrome DevTools Protocol endpoint (`/json/version`) like NOCA's browser controller."""
    url = (cdp_url or DEFAULT_CDP_URL).rstrip("/")
    try:
        with urlopen(f"{url}/json/version", timeout=timeout) as resp:
            if 200 <= resp.status < 300:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, URLError, ValueError):
        return None
    return None


def playwright_installed() -> bool:
    """Return True if the `playwright` Python package is importable without importing it."""
    return importlib.util.find_spec("playwright") is not None


def filter_completed_downloads(
    downloads_dir: str | Path,
    before_mtimes: dict[str, float],
) -> list[str]:
    """Return completed files added/updated since `before_mtimes` (excluding partial suffixes)."""
    folder = Path(downloads_dir).expanduser()
    try:
        current = {p.name: p.stat().st_mtime for p in folder.iterdir() if p.is_file()}
    except OSError:
        return []
    return sorted(
        str(folder / name)
        for name, mtime in current.items()
        if before_mtimes.get(name) != mtime and not name.lower().endswith(_PARTIAL_DOWNLOAD_SUFFIXES)
    )


def snapshot_downloads(downloads_dir: str | Path | None = None) -> dict[str, float]:
    folder = Path(downloads_dir or (Path.home() / "Downloads")).expanduser()
    try:
        return {p.name: p.stat().st_mtime for p in folder.iterdir() if p.is_file()}
    except OSError:
        return {}


class LightweightBrowserController:
    """Optional CDP/Playwright helper with cached session, active tab detection, and lock guard."""

    def __init__(self, cdp_url: str | None = None) -> None:
        self.cdp_url = (cdp_url or DEFAULT_CDP_URL).rstrip("/")
        self._lock = threading.Lock()
        self._pw: Any = None
        self._browser: Any = None

    def _reset_session_locked(self) -> None:
        browser, pw = self._browser, self._pw
        self._browser = None
        self._pw = None
        if browser is not None:
            try:
                browser.close()
            except Exception:
                pass
        if pw is not None:
            try:
                pw.stop()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._reset_session_locked()

    def _ensure_browser_locked(self) -> Any:
        if self._browser is not None:
            try:
                if self._browser.is_connected():
                    return self._browser
            except Exception:
                pass
            self._reset_session_locked()

        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        self._pw = sync_playwright().start()
        try:
            self._browser = self._pw.chromium.connect_over_cdp(self.cdp_url)
            return self._browser
        except Exception:
            self._reset_session_locked()
            raise

    @staticmethod
    def _select_active_page(pages: list[Any]) -> Any | None:
        if not pages:
            return None
        for page in reversed(pages):
            try:
                if page.evaluate("() => document.visibilityState === 'visible'"):
                    return page
            except Exception:
                continue
        return pages[-1]

    def status(self) -> dict[str, Any]:
        version_info = cdp_version_ready(self.cdp_url)
        pw_ok = playwright_installed()
        cli_status = browse_cli.status()
        ready = bool(version_info and pw_ok)
        if ready:
            mode = "cdp_playwright"
        elif cli_status["installed"]:
            mode = "browse_cli_local"
        else:
            mode = "pixel_fallback"
        return {
            "surface": "browser",
            "mode": mode,
            "cdp_url": self.cdp_url,
            "cdp_ready": bool(version_info),
            "playwright_installed": pw_ok,
            "browser": (version_info or {}).get("Browser"),
            "available": ready or bool(cli_status["installed"]),
            "browse_cli": cli_status,
            "fetch_available": True,
            "interactive_default": "on_screen_visual",
            "routing": {
                "on_screen_interactive": "pixel_a11y_direct",
                "background_static": "fetch",
                "background_interactive": "browse_cli_local",
            },
            "priority_order": ["fetch", "browse_cli", "cdp_playwright", "pixel_fallback"],
            "fallback": "actuation-rs (yo-actuate) + OmniParser v2",
        }

    async def get_current_state(self) -> dict[str, Any]:
        """Inspect active CDP page URL, title, and interactive elements if attached."""
        status = await asyncio.to_thread(self.status)
        if not (status["cdp_ready"] and status["playwright_installed"]):
            return {"ok": False, "fallback": True, "reason": "No CDP browser/Playwright attached.", **status}

        def _read() -> dict[str, Any]:
            with self._lock:
                for attempt in range(2):
                    try:
                        browser = self._ensure_browser_locked()
                        if not browser.contexts or not browser.contexts[0].pages:
                            return {"ok": False, "error": "No open browser pages."}
                        page = self._select_active_page(list(browser.contexts[0].pages))
                        if page is None:
                            return {"ok": False, "error": "No open browser pages."}
                        elements = page.evaluate(
                            """() => {
                                const sel = 'a, button, input, select, textarea, [role="button"], [role="link"]';
                                return Array.from(document.querySelectorAll(sel))
                                    .filter(el => el.offsetParent !== null)
                                    .slice(0, 80)
                                    .map((el, idx) => ({
                                        index: idx,
                                        tag: el.tagName.toLowerCase(),
                                        role: el.getAttribute('role') || '',
                                        text: (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.value || '').trim().slice(0, 80),
                                        name: el.getAttribute('name') || '',
                                        type: el.getAttribute('type') || '',
                                    }));
                            }"""
                        )
                        return {
                            "ok": True,
                            "url": page.url,
                            "title": page.title(),
                            "interactive_elements": elements,
                            "element_count": len(elements),
                        }
                    except Exception:
                        self._reset_session_locked()
                        if attempt == 1:
                            raise
                return {"ok": False, "fallback": True, "error": "CDP read failed."}

        try:
            return await asyncio.to_thread(_read)
        except Exception as exc:
            return {"ok": False, "fallback": True, "error": str(exc)}

    async def navigate(self, url: str) -> dict[str, Any]:
        """Navigate the active CDP browser tab to an http(s) URL."""
        ok, reason = safe_browse_guard.check_url(
            url,
            surface="cdp_playwright",
            action="navigate",
            allowed_domains=parse_env_allowed_domains() or None,
        )
        if not ok:
            return {"ok": False, "blocked": True, "error": reason}
        status = await asyncio.to_thread(self.status)
        if not (status["cdp_ready"] and status["playwright_installed"]):
            return {"ok": False, "fallback": True, "reason": "No CDP browser/Playwright attached."}

        def _go() -> dict[str, Any]:
            with self._lock:
                for attempt in range(2):
                    try:
                        browser = self._ensure_browser_locked()
                        ctx = browser.contexts[0] if browser.contexts else browser.new_context()
                        page = self._select_active_page(list(ctx.pages)) or ctx.new_page()
                        page.goto(url, wait_until="domcontentloaded", timeout=15000)
                        return {"ok": True, "url": page.url, "title": page.title()}
                    except Exception:
                        self._reset_session_locked()
                        if attempt == 1:
                            raise
                return {"ok": False, "fallback": True, "error": "CDP navigate failed."}

        try:
            return await asyncio.to_thread(_go)
        except Exception as exc:
            return {"ok": False, "fallback": True, "error": str(exc)}


browser_controller = LightweightBrowserController()


def get_controller_surfaces_status() -> dict[str, Any]:
    """Summarize Yoo's three control surfaces (computer / browser / terminal), matching NOCA."""
    from yoo_brain.actuation import find_actuate_binary, persistent_actuator
    from yoo_brain.config import config_manager

    rust_bin = find_actuate_binary()
    backend_kind = persistent_actuator.backend_kind
    if backend_kind == "none":
        backend_label = "yo-actuate (unstarted)" if rust_bin else "pyautogui-fallback"
    else:
        backend_label = backend_kind
    return {
        "computer": {
            "surface": "computer",
            "available": True,
            "backend": backend_label,
            "backend_kind": backend_kind,
            "binary": str(rust_bin) if rust_bin else None,
        },
        "browser": browser_controller.status(),
        "terminal": {
            "surface": "terminal",
            "available": bool(config_manager.settings.allow_shell),
            "backend": "local-subprocess",
        },
    }
