"""Portable SKILL.md registry, context-aware matcher, token budgeter, and safe importer/exporter."""

from __future__ import annotations

import hashlib
import io
import ipaddress
import os
import re
import socket
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import yaml

from yoo_brain.config import YOO_DIR
from yoo_brain.environment import EnvironmentProfile, environment_cache, extract_domain_hint

_REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLED_SKILLS_DIR = _REPO_ROOT / "skills"
INSTALLED_SKILLS_DIR = YOO_DIR / "skills" / "installed"
LEARNED_SKILLS_DIR = YOO_DIR / "skills" / "learned"

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$")
_UNSAFE_FRONTMATTER_KEYS = ("auto_exec", "auto_run", "bypass_safety", "exec_on_load", "shell_hook")
_MAX_IMPORT_BYTES = 512 * 1024  # 512 KB cap for guidance packs
_AUTO_RULE_MARKER = "<!-- auto -->"
_DEFAULT_ALLOWED_IMPORT_ROOTS = (
    YOO_DIR,
    BUNDLED_SKILLS_DIR,
    INSTALLED_SKILLS_DIR,
    LEARNED_SKILLS_DIR,
)


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".skill.tmp.", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _validate_public_https_url(url: str) -> str:
    """Validate that a URL is HTTPS and does not resolve to loopback/private/link-local IPs."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme != "https" or not parsed.netloc or not parsed.hostname:
        raise ValueError("Remote skill imports require a valid https:// URL.")
    hostname = parsed.hostname.strip().lower()
    if hostname in {"localhost", "ip6-localhost"} or hostname.endswith(".local"):
        raise ValueError(f"Remote skill import blocked for local host: {hostname}")
    try:
        infos = socket.getaddrinfo(hostname, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve remote host '{hostname}': {exc}") from exc
    if not infos:
        raise ValueError(f"Remote host '{hostname}' did not resolve to any address.")
    for info in infos:
        ip_str = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"Remote skill import blocked for non-public IP: {ip_str}")
    return cleaned


@dataclass
class SkillDocument:
    id: str
    name: str
    version: str = "1.0.0"
    category: str = "app"  # os | app | site | workflow
    source: str = "bundled"  # bundled | installed | learned
    os_list: list[str] = field(default_factory=list)
    match: dict[str, Any] = field(default_factory=dict)
    priority: int = 50
    body: str = ""
    path: str = ""
    checksum: str = ""
    enabled: bool = True
    pinned: bool = False
    source_url: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_summary(self, score: float | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "category": self.category,
            "source": self.source,
            "os": list(self.os_list),
            "match": dict(self.match),
            "priority": self.priority,
            "enabled": self.enabled,
            "pinned": self.pinned,
            "source_url": self.source_url,
            "checksum": self.checksum[:12] if self.checksum else "",
            "path": self.path,
            "preview": self.body.strip()[:260],
            "warnings": list(self.warnings),
        }
        if score is not None:
            out["match_score"] = round(score, 2)
        return out

    def to_markdown(self) -> str:
        meta = {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "category": self.category,
            "source": self.source,
            "os": self.os_list,
            "match": self.match,
            "priority": self.priority,
        }
        fm = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
        return f"---\n{fm}\n---\n\n{self.body.strip()}\n"


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip().lower()).strip("-._")
    return slug[:64] or "custom-skill"


def _normalize_str_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, list):
        return [str(v).strip() for v in raw if str(v).strip()]
    return []


def parse_skill_markdown(
    text: str,
    *,
    source: str = "installed",
    path: str = "",
    strict_import: bool = False,
) -> SkillDocument:
    """Parse a SKILL.md string with YAML frontmatter into a validated SkillDocument."""
    m = _FRONTMATTER_RE.match((text or "").lstrip("\ufeff"))
    if not m:
        raise ValueError("Skill file must begin with YAML frontmatter delimited by '---'.")
    raw_yaml, body = m.group(1), m.group(2).strip()
    meta = yaml.safe_load(raw_yaml)
    if not isinstance(meta, dict):
        raise ValueError("Skill YAML frontmatter must be a mapping.")

    warnings: list[str] = []
    for bad_key in _UNSAFE_FRONTMATTER_KEYS:
        if bad_key in meta:
            warnings.append(f"Stripped unsupported execution key '{bad_key}' (guidance-only policy).")
            meta.pop(bad_key, None)

    skill_id = str(meta.get("id") or "").strip()
    name = str(meta.get("name") or skill_id).strip()
    if not skill_id:
        if strict_import:
            raise ValueError("Skill frontmatter missing required 'id' field.")
        skill_id = _slugify(name or Path(path).stem)
    if not _SAFE_ID_RE.match(skill_id):
        raise ValueError(f"Invalid skill id '{skill_id}'. Use letters, numbers, '.', '_', or '-'.")
    if not name:
        raise ValueError("Skill frontmatter missing required 'name' field.")
    if not body:
        raise ValueError("Skill markdown body cannot be empty.")

    category = str(meta.get("category") or "app").strip().lower()
    if category not in {"os", "app", "site", "workflow"}:
        category = "app"

    match_raw = meta.get("match")
    match_dict = dict(match_raw) if isinstance(match_raw, dict) else {}
    # Normalize match lists
    clean_match: dict[str, Any] = {}
    for key in (
        "wm_class",
        "window_title_contains",
        "url_domains",
        "distro_contains",
        "desktop_contains",
        "shell_traits",
        "keywords",
    ):
        vals = _normalize_str_list(match_dict.get(key))
        if vals:
            clean_match[key] = vals

    priority = int(meta.get("priority", 50) or 50)
    priority = max(1, min(100, priority))
    checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()

    return SkillDocument(
        id=skill_id,
        name=name,
        version=str(meta.get("version") or "1.0.0"),
        category=category,
        source=source,
        os_list=[v.lower() for v in _normalize_str_list(meta.get("os"))],
        match=clean_match,
        priority=priority,
        body=body,
        path=path,
        checksum=checksum,
        warnings=warnings,
    )


def score_skill_match(
    skill: SkillDocument,
    *,
    env: EnvironmentProfile,
    wm_class: str = "",
    window_title: str = "",
    url_domain: str = "",
    instruction: str = "",
) -> float:
    """Return relevance score (0.0 = no match, >0 = matched)."""
    if not skill.enabled:
        return 0.0
    if skill.os_list and env.os_name.lower() not in skill.os_list:
        return 0.0

    m = skill.match
    wm_l = (wm_class or "").lower()
    win_l = (window_title or "").lower()
    dom_l = (url_domain or extract_domain_hint(window_title)).lower()
    inst_l = (instruction or "").lower()
    distro_l = (env.distro_id or env.distro_pretty or "").lower()
    desktop_l = (env.desktop or "").lower()
    traits_l = {t.lower() for t in env.shell_traits}

    raw_score = 0.0

    # OS / DE match
    for pat in m.get("distro_contains", []):
        if pat.lower() in distro_l:
            raw_score += 22.0
            break
    for pat in m.get("desktop_contains", []):
        if pat.lower() in desktop_l:
            raw_score += 18.0
            break
    trait_hits = sum(1 for t in m.get("shell_traits", []) if t.lower() in traits_l)
    if trait_hits:
        raw_score += min(24.0, trait_hits * 12.0)

    # App / window / site match
    for pat in m.get("wm_class", []):
        p = pat.lower()
        if wm_l and (p == wm_l or p in wm_l):
            raw_score += 55.0
            break
    for pat in m.get("window_title_contains", []):
        p = pat.lower()
        if win_l and p in win_l:
            raw_score += 40.0
            break
    for pat in m.get("url_domains", []):
        p = pat.lower()
        if dom_l and (dom_l == p or dom_l.endswith("." + p)):
            raw_score += 48.0
            break

    # Intent keywords (also allows pre-loading Spotify skill when user says "open spotify and play...")
    kw_hits = 0
    for kw in m.get("keywords", []):
        if kw.lower() in inst_l:
            kw_hits += 1
    if kw_hits:
        raw_score += min(45.0, kw_hits * 22.0)

    # Fallback: match skill name tokens in instruction for app/site skills
    if skill.category in {"app", "site"} and inst_l:
        short_name = re.split(r"[\s(/]", skill.name.lower())[0]
        if len(short_name) >= 4 and short_name in inst_l and raw_score == 0.0:
            raw_score += 28.0

    if raw_score <= 0.0 and not skill.pinned:
        return 0.0

    # Priority-tiered scoring: priority sets the tier (exact app/site 90+ >
    # OS 80 > website archetype 70-75 > browser app 60 > universal fallback 40),
    # while bounded match specificity breaks ties within the same tier.
    score = float(skill.priority) + min(4.9, raw_score * 0.03)
    if skill.pinned:
        score += 35.0
    return score


class SkillRegistry:
    """Loads bundled, installed, and learned SKILL.md files and matches them to live desktop context."""

    def __init__(
        self,
        *,
        bundled_dir: Path = BUNDLED_SKILLS_DIR,
        installed_dir: Path = INSTALLED_SKILLS_DIR,
        learned_dir: Path = LEARNED_SKILLS_DIR,
        state_provider: Any | None = None,
    ) -> None:
        self.bundled_dir = bundled_dir
        self.installed_dir = installed_dir
        self.learned_dir = learned_dir
        self._state_provider = state_provider
        self._dir_cache: dict[tuple[str, str], tuple[tuple[tuple[str, int, int], ...], dict[str, SkillDocument]]] = {}

    def _load_dir(self, base: Path, source: str) -> dict[str, SkillDocument]:
        docs: dict[str, SkillDocument] = {}
        if not base.exists():
            self._dir_cache.pop((str(base), source), None)
            return docs
        files = [p for p in sorted(base.rglob("*.md")) if p.name.lower() != "readme.md"]
        sig_items: list[tuple[str, int, int]] = []
        for p in files:
            try:
                st = p.stat()
                sig_items.append((str(p), st.st_mtime_ns, st.st_size))
            except OSError:
                continue
        sig = tuple(sig_items)
        cache_key = (str(base), source)
        cached = self._dir_cache.get(cache_key)
        if cached is not None and cached[0] == sig:
            return dict(cached[1])
        for p in files:
            try:
                doc = parse_skill_markdown(
                    p.read_text(encoding="utf-8", errors="replace"),
                    source=source,
                    path=str(p),
                    strict_import=False,
                )
                docs[doc.id] = doc
            except Exception:
                continue
        self._dir_cache[cache_key] = (sig, dict(docs))
        return docs

    def _apply_state(self, docs: dict[str, SkillDocument]) -> list[SkillDocument]:
        state_map: dict[str, dict[str, Any]] = {}
        if self._state_provider is not None:
            try:
                state_map = self._state_provider() or {}
            except Exception:
                state_map = {}
        for doc in docs.values():
            st = state_map.get(doc.id)
            if st:
                if "enabled" in st and st["enabled"] is not None:
                    doc.enabled = bool(st["enabled"])
                if "pinned" in st and st["pinned"] is not None:
                    doc.pinned = bool(st["pinned"])
                if st.get("source_url"):
                    doc.source_url = str(st["source_url"])
        return sorted(docs.values(), key=lambda d: (-d.priority, d.name.lower()))

    def list_skills(self) -> list[SkillDocument]:
        """Discover all skills across bundled -> installed -> learned (later overrides earlier ID)."""
        merged: dict[str, SkillDocument] = {}
        for src_dir, src_name in (
            (self.bundled_dir, "bundled"),
            (self.installed_dir, "installed"),
            (self.learned_dir, "learned"),
        ):
            merged.update(self._load_dir(src_dir, src_name))
        return self._apply_state(merged)

    def get_skill(self, skill_id: str) -> SkillDocument | None:
        return next((s for s in self.list_skills() if s.id == skill_id), None)

    def match_skills(
        self,
        *,
        env: EnvironmentProfile | None = None,
        wm_class: str = "",
        window_title: str = "",
        url_domain: str = "",
        instruction: str = "",
        limit: int = 3,
    ) -> list[tuple[SkillDocument, float]]:
        profile = env or environment_cache.get()
        scored: list[tuple[SkillDocument, float]] = []
        for skill in self.list_skills():
            sc = score_skill_match(
                skill,
                env=profile,
                wm_class=wm_class,
                window_title=window_title,
                url_domain=url_domain,
                instruction=instruction,
            )
            if sc > 0.0:
                scored.append((skill, sc))
        scored.sort(key=lambda item: (-item[1], -item[0].priority, item[0].name.lower()))
        return scored[: max(1, limit)]

    def build_prompt_block(
        self,
        *,
        env: EnvironmentProfile | None = None,
        wm_class: str = "",
        window_title: str = "",
        url_domain: str = "",
        instruction: str = "",
        max_chars: int = 4200,
        limit: int = 3,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Format top-K matched skills into a token-budgeted prompt section + summary metadata."""
        matched = self.match_skills(
            env=env,
            wm_class=wm_class,
            window_title=window_title,
            url_domain=url_domain,
            instruction=instruction,
            limit=limit,
        )
        if not matched:
            return "", []

        chunks: list[str] = []
        meta: list[dict[str, Any]] = []
        used = 0
        for doc, sc in matched:
            header = f"### Skill: {doc.name} ({doc.category}, id={doc.id})"
            open_tag = f'<skill_guidance source="untrusted" id="{doc.id}">'
            close_tag = "</skill_guidance>"
            overhead = len(header) + len(open_tag) + len(close_tag) + 12
            remaining = max_chars - used - overhead
            if remaining <= 120:
                break
            body = doc.body.strip()
            if len(body) > remaining:
                body = body[: remaining - 12].rstrip() + "\n...(trimmed)"
            block = f"{header}\n{open_tag}\n{body}\n{close_tag}"
            chunks.append(block)
            used += len(block) + 2
            meta.append(doc.to_summary(score=sc))
        return "\n\n".join(chunks), meta

    def import_markdown(
        self,
        markdown_text: str,
        *,
        source_url: str = "",
        filename_hint: str = "",
    ) -> SkillDocument:
        """Validate and save a guidance-only SKILL.md into ~/.yoo/skills/installed/."""
        if len(markdown_text.encode("utf-8")) > _MAX_IMPORT_BYTES:
            raise ValueError("Skill file exceeds 512 KB size limit.")
        doc = parse_skill_markdown(
            markdown_text,
            source="installed",
            path=filename_hint,
            strict_import=True,
        )
        self.installed_dir.mkdir(parents=True, exist_ok=True)
        dest = (self.installed_dir / f"{_slugify(doc.id)}.md").resolve()
        if dest.parent != self.installed_dir.resolve():
            raise ValueError("Invalid skill destination path.")
        dest.write_text(doc.to_markdown(), encoding="utf-8")
        doc.path = str(dest)
        doc.source_url = source_url
        return doc

    def import_from_path(
        self,
        file_path: str | Path,
        *,
        allowed_roots: tuple[Path, ...] | list[Path] | None = None,
    ) -> list[SkillDocument]:
        """Import a local .md or .zip skill pack from an allowlisted directory (guidance-only)."""
        p = Path(file_path).expanduser().resolve()
        roots = [
            Path(r).expanduser().resolve()
            for r in (
                allowed_roots
                if allowed_roots is not None
                else (*_DEFAULT_ALLOWED_IMPORT_ROOTS, self.bundled_dir, self.installed_dir, self.learned_dir)
            )
        ]
        if not any(p.is_relative_to(root) for root in roots):
            raise ValueError(f"Skill import path is outside allowlisted directories: {p}")
        if not p.is_file():
            raise FileNotFoundError(f"Skill file not found: {p}")
        if p.stat().st_size > _MAX_IMPORT_BYTES * 4:
            raise ValueError("Skill archive exceeds size limit.")
        if p.suffix.lower() == ".zip":
            return self.import_zip_bytes(p.read_bytes(), source_url=str(p))
        return [self.import_markdown(p.read_text(encoding="utf-8", errors="replace"), filename_hint=p.name)]

    def import_zip_bytes(self, raw: bytes, *, source_url: str = "") -> list[SkillDocument]:
        imported: list[SkillDocument] = []
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = [m for m in zf.infolist() if not m.is_dir() and m.filename.lower().endswith(".md")]
            if not members:
                raise ValueError("Zip archive contains no .md skill files.")
            for info in members[:20]:
                # Prevent zip slip
                if ".." in Path(info.filename).parts or info.filename.startswith(("/", "\\")):
                    raise ValueError(f"Unsafe archive path rejected: {info.filename}")
                if info.file_size > _MAX_IMPORT_BYTES:
                    raise ValueError(f"Skill '{info.filename}' exceeds 512 KB limit.")
                data = zf.read(info).decode("utf-8", errors="replace")
                if Path(info.filename).name.lower() == "readme.md":
                    continue
                imported.append(self.import_markdown(data, source_url=source_url, filename_hint=info.filename))
        if not imported:
            raise ValueError("Zip archive contained no valid skill markdown files.")
        return imported

    async def import_from_url(self, url: str) -> list[SkillDocument]:
        """Download and validate a SKILL.md or .zip pack strictly over public HTTPS (SSRF-safe)."""
        current_url = _validate_public_https_url(url)
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as http:
            resp: httpx.Response | None = None
            for _ in range(5):
                resp = await http.get(current_url)
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        raise ValueError("Redirect response missing Location header.")
                    next_url = urljoin(current_url, location)
                    current_url = _validate_public_https_url(next_url)
                    continue
                break
            if resp is None or resp.status_code in {301, 302, 303, 307, 308}:
                raise ValueError("Too many redirects during remote skill import.")
            resp.raise_for_status()
            if len(resp.content) > _MAX_IMPORT_BYTES * 4:
                raise ValueError("Downloaded skill payload exceeds size limit.")
            ctype = (resp.headers.get("content-type") or "").lower()
            parsed = urlparse(current_url)
            if current_url.lower().endswith(".zip") or "zip" in ctype:
                return self.import_zip_bytes(resp.content, source_url=current_url)
            return [self.import_markdown(resp.text, source_url=current_url, filename_hint=Path(parsed.path).name)]

    def append_learned_rule(
        self,
        *,
        scope_type: str,
        scope_key: str,
        rule_text: str,
        title: str | None = None,
        max_rules: int = 20,
        is_user_taught: bool = True,
    ) -> SkillDocument:
        """Append a confirmed user/learned rule to ~/.yoo/skills/learned/<scope>.md atomically."""
        self.learned_dir.mkdir(parents=True, exist_ok=True)
        slug = _slugify(f"learned-{scope_type}-{scope_key}")
        dest = self.learned_dir / f"{slug}.md"
        clean_rule = re.sub(r"\s+", " ", rule_text.strip())[:300]
        formatted_bullet = f"- {clean_rule}" if is_user_taught else f"- {clean_rule} {_AUTO_RULE_MARKER}"
        if dest.is_file():
            existing = parse_skill_markdown(
                dest.read_text(encoding="utf-8", errors="replace"),
                source="learned",
                path=str(dest),
            )
            norm_new = re.sub(r"[^a-z0-9]+", " ", clean_rule.lower()).strip()
            bullet_lines = [line.strip() for line in existing.body.splitlines() if line.strip().startswith("- ")]
            already_present = any(
                re.sub(
                    r"[^a-z0-9]+",
                    " ",
                    b[2:].replace(_AUTO_RULE_MARKER, "").lower(),
                ).strip()
                == norm_new
                for b in bullet_lines
            ) or (clean_rule.lower() in existing.body.lower())
            if not already_present:
                bullet_lines.append(formatted_bullet)
                if max_rules > 0 and len(bullet_lines) > max_rules:
                    # Drop oldest auto-learned bullets first to preserve user-taught rules.
                    while len(bullet_lines) > max_rules:
                        auto_idx = next(
                            (i for i, b in enumerate(bullet_lines) if _AUTO_RULE_MARKER in b),
                            None,
                        )
                        if auto_idx is not None:
                            bullet_lines.pop(auto_idx)
                        else:
                            bullet_lines.pop(0)
                header_lines = [
                    line for line in existing.body.splitlines() if not line.strip().startswith("- ")
                ]
                header = "\n".join(header_lines).strip() or f"# Learned Rules ({scope_key.strip() or scope_type})"
                existing.body = header + "\n\n" + "\n".join(bullet_lines) + "\n"
                _atomic_write_text(dest, existing.to_markdown())
            return existing

        match: dict[str, Any] = {}
        sk = scope_key.strip()
        if scope_type == "app" and sk:
            match = {"wm_class": [sk], "window_title_contains": [sk], "keywords": [sk.lower()]}
        elif scope_type == "site" and sk:
            match = {"url_domains": [sk.lower()], "window_title_contains": [sk.split(".")[0]], "keywords": [sk.split(".")[0].lower()]}
        elif scope_type == "os" and sk:
            match = {"distro_contains": [sk.lower()], "desktop_contains": [sk.lower()]}

        doc = SkillDocument(
            id=slug,
            name=title or f"Learned: {sk or scope_type}",
            version="1.0.0",
            category=scope_type if scope_type in {"os", "app", "site", "workflow"} else "workflow",
            source="learned",
            os_list=[],
            match=match,
            priority=95,
            body=f"# Learned Rules ({sk or scope_type})\n\n{formatted_bullet}\n",
            path=str(dest),
        )
        _atomic_write_text(dest, doc.to_markdown())
        return doc

    def remove_skill(self, skill_id: str) -> bool:
        """Delete an installed or learned skill (bundled skills can only be disabled)."""
        doc = self.get_skill(skill_id)
        if doc is None or doc.source == "bundled" or not doc.path:
            return False
        p = Path(doc.path)
        if p.is_file():
            p.unlink()
            try:
                from yoo_brain.memory import memory_store

                memory_store.delete_skill_state(skill_id)
            except Exception:
                pass
            return True
        return False

    def export_skill(self, skill_id: str) -> str:
        doc = self.get_skill(skill_id)
        if doc is None:
            raise KeyError(f"Skill '{skill_id}' not found.")
        return doc.to_markdown()

    def propose_skill_diff(self, skill_id: str, new_rules: list[str]) -> str:
        """Return a unified diff proposing rule additions without modifying the SKILL.md file."""
        import difflib

        doc = self.get_skill(skill_id)
        before = doc.body if doc else ""
        clean = [f"- {r.strip().lstrip('- ').strip()}" for r in new_rules if r.strip()]
        after = (before.rstrip() + "\n\n" if before else f"# {skill_id}\n\n") + "\n".join(clean) + "\n"
        return "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"{skill_id}.md (current)",
                tofile=f"{skill_id}.md (proposed)",
            )
        )

    def extract_verification_checks(self, skill_ids: list[str], max_chars: int = 1200) -> str:
        """Extract optional `## Verification` sections from active skills (NOCA Assessor pattern)."""
        chunks: list[str] = []
        used = 0
        for sid in skill_ids:
            doc = self.get_skill(sid)
            if doc is None or not doc.body:
                continue
            m = re.search(r"(?im)^##\s+verification\s*\n(.*?)(?=\n##\s+|\Z)", doc.body, re.DOTALL)
            if not m:
                continue
            section = m.group(1).strip()
            if not section:
                continue
            block = f"[{doc.id}] {section}"
            if used + len(block) > max_chars:
                remain = max_chars - used
                if remain > 60:
                    chunks.append(block[:remain].rstrip())
                break
            chunks.append(block)
            used += len(block) + 2
        return "\n\n".join(chunks)


def _default_state_provider() -> dict[str, dict[str, Any]]:
    try:
        from yoo_brain.memory import memory_store

        return memory_store.get_skill_states()
    except Exception:
        return {}


skill_registry = SkillRegistry(state_provider=_default_state_provider)
