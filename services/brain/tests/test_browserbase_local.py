"""Unit tests for local-first browserbase-skills integration (`browse` CLI, `fetch`, allowlist, skills, reflection)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from yoo_brain import browser_controller as bc
from yoo_brain import learner
from yoo_brain.browser_controller import (
    BrowseCLIController,
    SafeBrowseGuard,
    fetch_url,
    is_url_allowed,
)
from yoo_brain.environment import EnvironmentProfile
from yoo_brain.mcp_server import mcp_app
from yoo_brain.memory import MemoryStore
from yoo_brain.server import app
from yoo_brain.skills import BUNDLED_SKILLS_DIR, SkillRegistry


def _zorin_env() -> EnvironmentProfile:
    return EnvironmentProfile(
        os_name="linux",
        distro_id="zorin",
        distro_pretty="Zorin OS 18.2",
        desktop="zorin:GNOME",
        session_type="x11",
        hot_corners_enabled=True,
        has_persistent_taskbar=False,
        shell_traits=["no_taskbar", "hot_corner"],
    )


def test_browse_cli_local_and_autoconnect_flags(monkeypatch) -> None:
    monkeypatch.delenv("BROWSERBASE_API_KEY", raising=False)
    guard = SafeBrowseGuard()
    ctrl = BrowseCLIController(
        default_mode="local",
        binary_resolver=lambda: "/opt/fake/browse",
        guard=guard,
    )

    cmd_local, err = ctrl.build_command("open", ["http://localhost:3000"])
    assert err is None
    assert cmd_local == ["/opt/fake/browse", "open", "http://localhost:3000", "--local"]

    cmd_auto, err = ctrl.build_command("open", ["https://github.com"], mode="auto-connect")
    assert err is None
    assert cmd_auto == ["/opt/fake/browse", "open", "https://github.com", "--auto-connect"]

    cmd_cdp, err = ctrl.build_command("open", ["http://127.0.0.1:8080"], mode="cdp", cdp_url="http://127.0.0.1:9333")
    assert err is None
    assert cmd_cdp == ["/opt/fake/browse", "open", "http://127.0.0.1:8080", "--cdp", "http://127.0.0.1:9333"]


def test_browse_cli_hard_blocks_cloud_calls(monkeypatch) -> None:
    guard = SafeBrowseGuard()
    ctrl = BrowseCLIController(
        default_mode="local",
        allow_cloud=False,
        binary_resolver=lambda: "/opt/fake/browse",
        guard=guard,
    )

    # No BROWSERBASE_API_KEY -> remote mode, --remote arg, and `cloud` subcommand all blocked
    monkeypatch.delenv("BROWSERBASE_API_KEY", raising=False)

    cmd, err = ctrl.build_command("open", ["https://example.com"], mode="remote")
    assert cmd is None and err is not None and "BROWSERBASE_API_KEY" in err

    cmd, err = ctrl.build_command("open", ["https://example.com", "--remote"])
    assert cmd is None and err is not None and "BROWSERBASE_API_KEY" in err

    cmd, err = ctrl.build_command("cloud", ["sessions", "list"])
    assert cmd is None and err is not None and "BROWSERBASE_API_KEY" in err

    cmd, err = ctrl.build_command("env", ["remote"])
    assert cmd is None and err is not None and "BROWSERBASE_API_KEY" in err

    res = asyncio.run(ctrl.run("open", ["https://example.com"], mode="remote"))
    assert res["ok"] is False and res["blocked"] is True

    res_env = asyncio.run(ctrl.run("env", ["remote"]))
    assert res_env["ok"] is False and res_env["blocked"] is True

    # Even WITH BROWSERBASE_API_KEY set, allow_cloud=False still blocks cloud calls
    monkeypatch.setenv("BROWSERBASE_API_KEY", "bb_live_test_key_should_be_blocked")
    cmd, err = ctrl.build_command("open", ["https://example.com"], mode="remote")
    assert cmd is None and err is not None and "local-first policy" in err

    cmd, err = ctrl.build_command("env", ["remote"])
    assert cmd is None and err is not None and "local-first policy" in err

    # Bypass probes: --remote=true, remote --cdp wss://, and flag-before-URL in `tab new`
    cmd, err = ctrl.build_command("open", ["https://example.com", "--remote=true"])
    assert cmd is None and err is not None and "local-first policy" in err

    cmd, err = ctrl.build_command("open", ["https://example.com", "--cdp", "wss://connect.browserbase.com/abc"])
    assert cmd is None and err is not None and "local-first policy" in err

    cmd, err = ctrl.build_command("open", ["https://example.com"], mode="cdp", cdp_url="wss://connect.browserbase.com/abc")
    assert cmd is None and err is not None and "non-loopback" in err

    # Subprocess env strips BROWSERBASE_API_KEY in local mode
    sanitized = bc._sanitized_local_env()
    assert "BROWSERBASE_API_KEY" not in sanitized


def test_browse_stop_blocked_on_attached_modes_unless_explicit() -> None:
    guard = SafeBrowseGuard()
    ctrl = BrowseCLIController(
        default_mode="local",
        binary_resolver=lambda: "/opt/fake/browse",
        guard=guard,
    )

    # Local isolated session stop is allowed
    cmd_local, err = ctrl.build_command("stop", [], mode="local")
    assert err is None and cmd_local == ["/opt/fake/browse", "stop"]

    # Explicit auto-connect and cdp stops are blocked by default
    cmd_auto, err = ctrl.build_command("stop", [], mode="auto-connect")
    assert cmd_auto is None and err is not None and "unsaved tabs" in err

    cmd_cdp, err = ctrl.build_command("stop", [], mode="cdp")
    assert cmd_cdp is None and err is not None and "unsaved tabs" in err

    res_auto = asyncio.run(ctrl.stop(mode="auto-connect"))
    assert res_auto["ok"] is False and res_auto["blocked"] is True

    # Tracked `_last_open_mode` also protects against bare `ctrl.stop()` after attaching
    ctrl._last_open_mode = "auto-connect"
    cmd_tracked, err = ctrl.build_command("stop", [])
    assert cmd_tracked is None and err is not None and "mode=auto-connect" in err

    # Explicit override permits stop
    cmd_override, err = ctrl.build_command("stop", [], mode="auto-connect", allow_kill_attached=True)
    assert err is None and cmd_override == ["/opt/fake/browse", "stop"]


def test_browse_snapshot_cap_and_get_markdown(monkeypatch) -> None:
    huge_tree = "[0-1] RootWebArea: Big Page\n" + ("[0-2] StaticText: item row text\n" * 1200)
    assert len(huge_tree) > 30000

    class _FakeProc:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    recorded_cmds: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        recorded_cmds.append(list(cmd))
        if cmd[1] == "snapshot":
            return _FakeProc(huge_tree)
        return _FakeProc("# Heading\n\nClean markdown body.")

    monkeypatch.setattr(bc.subprocess, "run", _fake_run)
    ctrl = BrowseCLIController(
        default_mode="local",
        binary_resolver=lambda: "/opt/fake/browse",
        guard=SafeBrowseGuard(),
    )

    snap = asyncio.run(ctrl.snapshot())
    assert snap["ok"] is True
    assert snap["truncated"] is True
    assert snap["original_chars"] == len(huge_tree.strip())
    assert "truncated from" in snap["stdout"]
    assert "browse get markdown" in snap["stdout"]
    assert len(snap["stdout"]) < 6300

    md = asyncio.run(ctrl.get_markdown())
    assert md["ok"] is True and "Clean markdown body." in md["stdout"]
    assert recorded_cmds[-1] == ["/opt/fake/browse", "get", "markdown"]


def test_find_browse_binary_rejects_xdg_open_wrapper(tmp_path: Path, monkeypatch) -> None:
    xdg = tmp_path / "xdg-open"
    xdg.write_text("#!/bin/sh\n# Utility script to open a URL in the registered default application.\n", encoding="utf-8")
    xdg.chmod(0o755)
    fake_browse_link = tmp_path / "browse"
    fake_browse_link.symlink_to(xdg)

    assert bc._is_non_browserbase_browse_wrapper(fake_browse_link) is True

    monkeypatch.setenv("YOO_BROWSE_BIN", str(fake_browse_link))
    monkeypatch.setattr(bc.shutil, "which", lambda name: str(fake_browse_link) if name == "browse" else None)
    monkeypatch.setattr(bc.Path, "home", lambda: tmp_path)
    assert bc.find_browse_binary() is None

    hints = bc.linux_install_hints()
    assert hints["xdg_open_collision"] is True
    assert "npm install -g browse" in hints["install_browse_cli"]


def test_safe_browser_domain_allowlist_checks() -> None:
    allow = ["news.ycombinator.com", "*.github.com", "https://docs.python.org:443/3/"]

    ok, _ = is_url_allowed("https://news.ycombinator.com/news", allow)
    assert ok is True

    ok, _ = is_url_allowed("https://api.github.com/repos/foo/bar", allow)
    assert ok is True

    ok, _ = is_url_allowed("https://docs.python.org/3/library/", allow)
    assert ok is True

    ok, reason = is_url_allowed("https://evil.example.com/phish", allow)
    assert ok is False and "Blocked off-domain host" in reason

    ok, reason = is_url_allowed("https://notgithub.com/", allow)
    assert ok is False and "Blocked off-domain host" in reason

    ok, reason = is_url_allowed("file:///etc/passwd", allow)
    assert ok is False and "http://" in reason

    guard = SafeBrowseGuard()
    ctrl = BrowseCLIController(
        default_mode="local",
        allowed_domains=["news.ycombinator.com"],
        binary_resolver=lambda: "/opt/fake/browse",
        guard=guard,
    )

    cmd, err = ctrl.build_command("open", ["https://news.ycombinator.com/item?id=1"])
    assert err is None and cmd is not None

    cmd, err = ctrl.build_command("open", ["https://evil.example.com/"])
    assert cmd is None and err is not None and "Blocked off-domain" in err

    cmd, err = ctrl.build_command("tab", ["new", "https://evil.example.com/"])
    assert cmd is None and err is not None and "Blocked off-domain" in err

    cmd, err = ctrl.build_command("tab", ["--session", "foo", "new", "https://evil.example.com/"])
    assert cmd is None and err is not None and "Blocked off-domain" in err

    cmd, err = ctrl.build_command("open", ["--headless", "https://evil.example.com/"])
    assert cmd is None and err is not None and "Blocked off-domain" in err

    # Raw CDP passthrough must be blocked while allowlist is active
    cmd, err = ctrl.build_command("cdp", ["9222"])
    assert cmd is None and err is not None and "raw `cdp`" in err

    entries = guard.list_entries()
    decisions = [e["decision"] for e in entries]
    assert "allow" in decisions and decisions.count("block") >= 3


def test_fetch_url_static_json_spa_detection_and_redirect_allowlist() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.example.com":
            return httpx.Response(200, json={"hello": "world"}, headers={"content-type": "application/json"})
        if request.url.host == "static.example.com":
            return httpx.Response(
                200,
                text="<html><body><h1>Docs</h1><p>This is plenty of static readable HTML text content for Yoo.</p></body></html>",
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if request.url.host == "spa.example.com":
            return httpx.Response(
                200,
                text='<html><body><div id="root"></div><script src="/app.js"></script></body></html>',
                headers={"content-type": "text/html"},
            )
        if request.url.host == "redir.example.com":
            return httpx.Response(302, headers={"location": "https://blocked.evil.org/steal"})
        if request.url.host == "gate.example.com":
            return httpx.Response(403, text="Checking your browser...", headers={"content-type": "text/html"})
        return httpx.Response(404, text="not found")

    transport = httpx.MockTransport(handler)
    guard = SafeBrowseGuard()

    res_json = asyncio.run(fetch_url("https://api.example.com/data", transport=transport, guard=guard))
    assert res_json["ok"] is True
    assert res_json["json"] == {"hello": "world"}
    assert res_json["needs_browser"] is False
    assert res_json["untrusted_content"] is True

    res_static = asyncio.run(fetch_url("https://static.example.com/", transport=transport, guard=guard))
    assert res_static["ok"] is True and res_static["needs_browser"] is False

    res_spa = asyncio.run(fetch_url("https://spa.example.com/", transport=transport, guard=guard))
    assert res_spa["ok"] is True and res_spa["needs_browser"] is True
    assert res_spa["needs_browser_reason"] == "empty_js_shell"

    res_gate = asyncio.run(fetch_url("https://gate.example.com/", transport=transport, guard=guard))
    assert res_gate["needs_browser"] is True

    # Redirect to off-domain host must be blocked by allowlist
    res_redir = asyncio.run(
        fetch_url(
            "https://redir.example.com/",
            allowed_domains=["redir.example.com"],
            follow_redirects=True,
            transport=transport,
            guard=guard,
        )
    )
    assert res_redir["ok"] is False and res_redir["blocked"] is True
    assert "Redirect blocked" in res_redir["error"]


def test_fetch_url_markdown_and_text_strip_noise() -> None:
    noisy_html = (
        "<html><head><style>.big { color: red; " + ("x:1;" * 120) + " }</style></head>"
        "<body><nav class='top-nav'><a href='/home'>NavHome</a><a href='/login'>NavLogin</a></nav>"
        "<script>window.__STATE__ = '" + ("a" * 800) + "';</script>"
        "<main class='content' data-testid='main' style='padding:10px'>"
        "<h1>Product Docs</h1>"
        "<p class='lead'>Readable summary for <a href='https://example.com/guide'>Yoo Guide</a>.</p>"
        "<ul><li>Fast local fetch</li><li>Zero browser launch</li></ul>"
        "</main>"
        "<svg><path d='M0 0 L10 10'/></svg>"
        "</body></html>"
    )
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, text=noisy_html, headers={"content-type": "text/html; charset=utf-8"})
    )
    guard = SafeBrowseGuard()

    res_raw = asyncio.run(fetch_url("https://docs.example.com/", format="raw", transport=transport, guard=guard))
    res_md = asyncio.run(fetch_url("https://docs.example.com/", format="markdown", transport=transport, guard=guard))
    res_txt = asyncio.run(fetch_url("https://docs.example.com/", format="text", transport=transport, guard=guard))

    assert res_raw["format"] == "raw" and "<script>" in res_raw["content"]
    assert res_md["format"] == "markdown"
    assert res_md["raw_length"] == len(noisy_html)
    assert len(res_md["content"]) < len(res_raw["content"]) // 4
    for banned in ("<script", "<style", "window.__STATE__", "NavHome", "data-testid", "<svg"):
        assert banned not in res_md["content"]
        assert banned not in res_txt["content"]
    assert "# Product Docs" in res_md["content"]
    assert "[Yoo Guide](https://example.com/guide)" in res_md["content"]
    assert "Fast local fetch" in res_md["content"]
    assert "Product Docs" in res_txt["content"]
    assert "Fast local fetch" in res_txt["content"]

    bad_fmt = asyncio.run(fetch_url("https://docs.example.com/", format="xml", transport=transport, guard=guard))
    assert bad_fmt["ok"] is False and "Invalid format" in bad_fmt["error"]


def test_ported_skills_parsing_cleanliness_and_priority_resolution(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    by_id = {s.id: s for s in reg.list_skills()}

    assert "workflow-browser-cli" in by_id
    assert "workflow-autobrowse" in by_id

    for sid in ("workflow-browser-cli", "workflow-autobrowse"):
        doc = by_id[sid]
        assert doc.category == "workflow"
        assert doc.source == "bundled"
        low = doc.body.lower()
        import re

        assert "/plugin" not in low
        assert "browserbase_api_key" not in low
        assert "anthropic_api_key" not in low
        assert "~/.claude/skills" not in low
        assert re.search(r"--remote(?![-\w])", low) is None

    # Interactive site archetypes drive the active on-screen browser directly (no forced fetch/browse CLI preamble)
    for site_id in (
        "site-media-streaming",
        "site-ecommerce-booking",
        "site-saas-workspaces",
        "site-social-feeds",
    ):
        assert site_id in by_id
        low = by_id[site_id].body.lower()
        assert "tool priority" not in low
        assert "browse --local" not in low
        assert "browse` cli/dom" not in low

    # web-general stays neutral (on-screen visual grounding when focused, fetch/browse for background)
    wg_low = by_id["site-web-general"].body.lower()
    assert "on-screen" in wg_low and "background" in wg_low and "fetch" in wg_low and "browse" in wg_low

    # workflow-browser-cli explicitly warns NOT to spawn browse --local for active visible windows
    wb_low = by_id["workflow-browser-cli"].body.lower()
    assert "do not run `fetch_url()` or spawn `browse --local`" in wb_low
    assert "background" in wb_low

    env = _zorin_env()
    # Normal on-screen interactive task should NOT pull in workflow-browser-cli
    on_screen = reg.match_skills(
        env=env,
        wm_class="brave-browser",
        window_title="Deals on amazon.in - Brave",
        url_domain="amazon.in",
        instruction="Click the first shoe on this open website",
        limit=5,
    )
    on_screen_ids = [d.id for d, _ in on_screen]
    assert "site-ecommerce-booking" in on_screen_ids
    assert "workflow-browser-cli" not in on_screen_ids

    # Explicit background browse/fetch task loads workflow-browser-cli between site archetype (75) and fallback (40)
    ranked = reg.match_skills(
        env=env,
        wm_class="google-chrome",
        window_title="Deals on amazon.in - Google Chrome",
        url_domain="amazon.in",
        instruction="Fetch JSON metadata or browse snapshot on amazon.in in background",
        limit=5,
    )
    ids = [d.id for d, _ in ranked]
    assert ids[0] == "os-zorin-gnome-hotcorner"
    assert ids[1] == "site-ecommerce-booking"
    assert "workflow-browser-cli" in ids
    assert ids.index("site-ecommerce-booking") < ids.index("workflow-browser-cli")
    assert ids.index("workflow-browser-cli") < ids.index("site-web-general")

    # Autobrowse task loads workflow-autobrowse
    ab_ranked = reg.match_skills(
        env=env,
        wm_class="google-chrome",
        window_title="Example - Google Chrome",
        instruction="Run autobrowse trace to improve skill after retry",
        limit=4,
    )
    assert "workflow-autobrowse" in [d.id for d, _ in ab_ranked]


def test_autobrowse_web_reflection_gating_and_site_skill_promotion(tmp_path: Path, monkeypatch) -> None:
    store = MemoryStore(db_path=tmp_path / "web_mem.db")
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )

    # Clean web success must NOT trigger reflection
    clean_ep = store.record_episode(
        instruction="Fetch https://news.ycombinator.com",
        mode="drive",
        os_profile="Zorin OS",
        initial_app="google-chrome",
        initial_window="Hacker News - news.ycombinator.com",
        active_skill_ids=["workflow-browser-cli", "site-web-general"],
        applied_lesson_ids=[],
        started_at=time.time(),
        ended_at=time.time(),
        verified_ok=True,
        steps=[{"command": "fetch https://news.ycombinator.com", "op": "fetch", "verified": True, "verification": {}}],
    )
    assert learner.should_reflect(clean_ep) is False
    clean_res = asyncio.run(learner.reflect_on_episode(clean_ep["id"], store=store, registry=reg))
    assert clean_res["skipped"] is True

    # Failed/retried web episode triggers reflection and quarantines as candidate first
    retried_ep = store.record_episode(
        instruction="Extract orders from https://example-shop.com/orders",
        mode="drive",
        os_profile="Zorin OS",
        initial_app="google-chrome",
        initial_window="Orders - example-shop.com",
        active_skill_ids=["workflow-browser-cli", "site-ecommerce-booking"],
        applied_lesson_ids=[],
        started_at=time.time(),
        ended_at=time.time(),
        verified_ok=True,
        steps=[
            {"command": "fetch https://example-shop.com/orders", "op": "fetch", "verified": False, "verification": {"evidence": "empty_js_shell"}},
            {"command": "browse open https://example-shop.com/orders --auto-connect", "op": "browse", "verified": True, "verification": {"evidence": "loaded"}},
        ],
    )
    assert learner.is_web_episode(retried_ep) is True
    assert learner.infer_episode_scope(retried_ep) == ("site", "example-shop.com")

    async def _fake_reflect(_prompt: str) -> dict[str, Any]:
        return {
            "should_save": True,
            "scope_type": "site",
            "scope_key": "example-shop.com",
            "wrong_action": "fetch on SPA orders page",
            "right_action": "browse open --auto-connect then snapshot",
            "rule_text": "Use browse --auto-connect instead of fetch for the JS-rendered orders page.",
            "confidence": 0.72,
        }

    monkeypatch.setattr(learner, "_call_reflection_model", _fake_reflect)

    first = asyncio.run(learner.reflect_on_episode(retried_ep["id"], store=store, registry=reg))
    assert first["ok"] is True and first["lesson"]["status"] == "candidate"
    assert not list((tmp_path / "learned").glob("*.md"))

    # Second corroborating reflection promotes to active AND writes compact learned site SKILL.md
    second = asyncio.run(learner.reflect_on_episode(retried_ep["id"], store=store, registry=reg))
    assert second["ok"] is True and second["lesson"]["status"] == "active"
    assert "skill" in second
    learned_files = list((tmp_path / "learned").glob("*.md"))
    assert len(learned_files) == 1
    assert "example-shop.com" in learned_files[0].read_text(encoding="utf-8")

    # Learned skill rule dedup + max_rules cap prevents bloat
    for i in range(25):
        reg.append_learned_rule(scope_type="site", scope_key="example-shop.com", rule_text=f"Compact rule {i}")
    reg.append_learned_rule(scope_type="site", scope_key="example-shop.com", rule_text="Compact rule 24")
    doc = reg.get_skill("learned-site-example-shop.com")
    assert doc is not None
    bullets = [ln for ln in doc.body.splitlines() if ln.strip().startswith("- ")]
    assert len(bullets) <= 20


def test_browser_api_and_mcp_registration(monkeypatch) -> None:
    monkeypatch.delenv("BROWSERBASE_API_KEY", raising=False)
    client = TestClient(app)

    st = client.get("/api/browser/status")
    assert st.status_code == 200
    body = st.json()
    assert body["fetch_available"] is True
    assert body["interactive_default"] == "on_screen_visual"
    assert body["routing"]["on_screen_interactive"] == "pixel_a11y_direct"
    assert "browse_cli" in body
    assert body["priority_order"][0] == "fetch"

    bad_fetch = client.post("/api/browser/fetch", json={"url": "file:///etc/passwd"})
    assert bad_fetch.status_code == 200 and bad_fetch.json()["blocked"] is True

    aud = client.get("/api/browser/audit?limit=10")
    assert aud.status_code == 200 and aud.json()["ok"] is True and len(aud.json()["entries"]) >= 1

    tool_names = {t.name for t in mcp_app._tool_manager.list_tools()}
    assert {"yoo_web_fetch", "yoo_browse"}.issubset(tool_names)
