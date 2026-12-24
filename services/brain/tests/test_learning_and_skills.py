"""Unit and integration tests for Yoo's hover primitive, environment fingerprinting, skills, memory, and learning loop."""

from __future__ import annotations

import asyncio
import io
import time
import zipfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from yoo_brain.config import ConfigUpdateRequest, config_manager
from yoo_brain.environment import EnvironmentProfile, extract_domain_hint, parse_gnome_traits, parse_os_release
from yoo_brain.learner import format_lessons_for_prompt, reflect_on_episode, should_reflect, teach_rule
from yoo_brain.line_parser import parse_command_line
from yoo_brain.mcp_server import mcp_app
from yoo_brain.memory import MemoryStore
from yoo_brain.screen import MonitorInfo, ScreenFrame
from yoo_brain.skills import BUNDLED_SKILLS_DIR, SkillRegistry, parse_skill_markdown


def test_line_parser_hover_and_move() -> None:
    h_xy = parse_command_line("hover 500 300")
    assert h_xy is not None and h_xy.op == "hover" and h_xy.args == {"x": 500, "y": 300}
    assert h_xy.format_badge() == "hover 500 300"

    h_tgt = parse_command_line('hover "#12"')
    assert h_tgt is not None and h_tgt.op == "hover" and h_tgt.args == {"target": "#12"}
    assert h_tgt.format_badge() == 'hover "#12"'

    mv = parse_command_line("move 10 20")
    assert mv is not None and mv.op == "move" and mv.args == {"x": 10, "y": 20}


def test_environment_parsing_zorin_hotcorner_no_taskbar() -> None:
    distro_id, pretty = parse_os_release('PRETTY_NAME="Zorin OS 18.2"\nID=zorin\n')
    assert distro_id == "zorin"
    assert pretty == "Zorin OS 18.2"

    hc, taskbar, docks, exts, traits = parse_gnome_traits(
        desktop="zorin:GNOME",
        hot_corner_raw="true",
        extensions_raw="zorin-appindicator@zorinos.com\nzorin-tiling-shell@zorinos.com\n",
    )
    assert hc is True
    assert taskbar is False
    assert docks == []
    assert "zorin-appindicator@zorinos.com" in exts
    assert "no_taskbar" in traits
    assert "hot_corner" in traits

    _, taskbar_on, docks_on, _, traits_on = parse_gnome_traits(
        desktop="zorin:GNOME",
        hot_corner_raw="true",
        extensions_raw="zorin-taskbar@zorinos.com\n",
    )
    assert taskbar_on is True
    assert "zorin-taskbar@zorinos.com" in docks_on
    assert "zorin_taskbar_active" in traits_on

    assert extract_domain_hint("Spotify - Brave") == "open.spotify.com"
    assert extract_domain_hint("Lo-fi Beats - YouTube - Google Chrome") == "youtube.com"


def test_bundled_skills_zorin_and_spotify_rules(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    skills = {s.id: s for s in reg.list_skills()}
    assert "os-zorin-gnome-hotcorner" in skills
    assert "app-spotify-desktop" in skills

    # Locked decision #4 assertions
    zorin_body = skills["os-zorin-gnome-hotcorner"].body
    assert "press super" in zorin_body.lower()
    assert "hover 0 0" in zorin_body.lower()
    assert "fallback" in zorin_body.lower()

    spotify_body = skills["app-spotify-desktop"].body
    assert "hover" in spotify_body.lower()
    assert "double_click" in spotify_body.lower()
    assert "playerctl -p spotify" in spotify_body.lower()

    zorin_env = EnvironmentProfile(
        os_name="linux",
        distro_id="zorin",
        distro_pretty="Zorin OS 18.2",
        desktop="zorin:GNOME",
        session_type="x11",
        hot_corners_enabled=True,
        has_persistent_taskbar=False,
        shell_traits=["no_taskbar", "hot_corner"],
    )
    block, matched = reg.build_prompt_block(
        env=zorin_env,
        wm_class="Spotify",
        window_title="Spotify Premium",
        instruction="Play the second song in my playlist",
        max_chars=3000,
    )
    matched_ids = [m["id"] for m in matched]
    assert "app-spotify-desktop" in matched_ids
    assert "os-zorin-gnome-hotcorner" in matched_ids
    assert "Spotify Interaction Rules" in block
    assert "Zorin OS Navigation Rules" in block


def test_skill_safety_stripping_zip_slip_and_https_only(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=tmp_path / "bundled",
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    unsafe_md = (
        "---\n"
        "id: custom-test\n"
        "name: Custom Test\n"
        "auto_exec: true\n"
        "bypass_safety: true\n"
        "category: app\n"
        "---\n\n"
        "# Safe guidance only\n"
    )
    doc = reg.import_markdown(unsafe_md)
    assert doc.id == "custom-test"
    assert len(doc.warnings) == 2
    assert "auto_exec" not in doc.to_markdown()

    # Zip-slip must be rejected
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../escape.md", unsafe_md)
    try:
        reg.import_zip_bytes(bad_buf.getvalue())
        raise AssertionError("Expected zip-slip rejection")
    except ValueError as exc:
        assert "Unsafe archive path" in str(exc)

    # Non-HTTPS URL must be rejected
    try:
        asyncio.run(reg.import_from_url("http://example.com/skill.md"))
        raise AssertionError("Expected HTTPS-only rejection")
    except ValueError as exc:
        assert "https://" in str(exc)


def test_memory_store_redaction_promotion_and_demotion(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "memory.db")
    ep = store.record_episode(
        instruction="Log into account",
        mode="drive",
        os_profile="Zorin OS 18.2",
        initial_app="Bitwarden",
        initial_window="Bitwarden Vault",
        active_skill_ids=["os-zorin-gnome-hotcorner"],
        applied_lesson_ids=[],
        started_at=time.time() - 1,
        ended_at=time.time(),
        verified_ok=True,
        steps=[
            {
                "command": 'type "supersecret123"',
                "op": "type",
                "verified": True,
                "before_inference": {"active_window": "Bitwarden Vault", "target_considered": {"label": "password field"}},
                "after_inference": {"active_window": "Bitwarden Vault"},
                "verification": {"method": "structural_diff", "evidence": "ok", "diff": {}},
            }
        ],
    )
    assert "supersecret123" not in ep["steps"][0]["command"]
    assert "REDACTED" in ep["steps"][0]["command"]

    # Candidate lesson promotes to active on 2nd corroboration
    l1 = store.upsert_lesson(
        scope_type="app",
        scope_key="Spotify",
        rule_text="Hover the track row then double-click the highlighted area.",
        status="candidate",
        confidence=0.6,
        source="reflection",
    )
    assert l1["status"] == "candidate"
    l2 = store.record_lesson_outcome(l1["id"], succeeded=True)
    assert l2 is not None and l2["status"] == "active" and l2["evidence_count"] == 2

    # Repeated failures demote reflection-sourced lesson
    for _ in range(3):
        store.record_lesson_outcome(l1["id"], succeeded=False)
    after_demote = store.list_lessons(status="disabled")
    assert any(x["id"] == l1["id"] for x in after_demote)

    # Relevant lesson retrieval
    store.upsert_lesson(
        scope_type="app",
        scope_key="spotify",
        rule_text="Use inline Play button revealed on hover.",
        status="active",
        confidence=0.95,
        source="user_correction",
    )
    hits = store.get_relevant_lessons(wm_class="Spotify", window_title="Spotify", instruction="play track")
    assert len(hits) == 1
    assert "inline Play" in format_lessons_for_prompt(hits)


def test_reflection_gating_and_teach_rule(tmp_path: Path, monkeypatch) -> None:
    store = MemoryStore(db_path=tmp_path / "memory.db")
    reg = SkillRegistry(
        bundled_dir=tmp_path / "bundled",
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )

    clean_ep = store.record_episode(
        instruction="Open terminal",
        mode="drive",
        os_profile="Zorin OS",
        initial_app="desktop",
        initial_window="Desktop",
        active_skill_ids=[],
        applied_lesson_ids=[],
        started_at=time.time(),
        ended_at=time.time(),
        verified_ok=True,
        steps=[{"command": 'press super', "op": "press", "verified": True, "verification": {}}],
    )
    assert should_reflect(clean_ep) is False
    clean_res = asyncio.run(reflect_on_episode(clean_ep["id"], store=store, registry=reg))
    assert clean_res["skipped"] is True

    retried_ep = store.record_episode(
        instruction="Play song on Spotify",
        mode="drive",
        os_profile="Zorin OS",
        initial_app="Spotify",
        initial_window="Spotify",
        active_skill_ids=["app-spotify-desktop"],
        applied_lesson_ids=[],
        started_at=time.time(),
        ended_at=time.time(),
        verified_ok=True,
        steps=[
            {"command": 'click "Song Title"', "op": "click", "verified": False, "verification": {"evidence": "opened preview"}},
            {"command": 'double_click 220 340', "op": "double_click", "verified": True, "verification": {"evidence": "playing"}},
        ],
    )
    assert should_reflect(retried_ep) is True

    async def _fake_reflect(_prompt: str) -> dict[str, Any]:
        return {
            "should_save": True,
            "scope_type": "app",
            "scope_key": "spotify",
            "wrong_action": "single-click song title",
            "right_action": "hover row then double-click",
            "rule_text": "Hover over the track row and double-click instead of clicking the song title.",
            "confidence": 0.72,
        }

    from yoo_brain import learner

    monkeypatch.setattr(learner, "_call_reflection_model", _fake_reflect)
    refl_res = asyncio.run(reflect_on_episode(retried_ep["id"], store=store, registry=reg))
    assert refl_res["ok"] is True and refl_res["skipped"] is False
    assert refl_res["lesson"]["status"] == "candidate"

    # Explicit user correction -> immediately active + saved to learned SKILL.md
    taught = teach_rule(
        scope_type="app",
        scope_key="spotify",
        rule_text="Double-click the gray hovered row to start playback.",
        store=store,
        registry=reg,
    )
    assert taught["lesson"]["status"] == "active"
    assert taught["lesson"]["source"] == "user_correction"
    assert any(s.source == "learned" for s in reg.list_skills())


def test_engine_hover_reobserve_and_skill_injection(tmp_path: Path, monkeypatch) -> None:
    from yoo_brain import engine as engine_mod
    from yoo_brain.engine import FreefallEngine

    monkeypatch.setattr(engine_mod, "memory_store", MemoryStore(db_path=tmp_path / "eng_mem.db"))

    def _frame(win: str, shade: int) -> ScreenFrame:
        buf = io.BytesIO()
        Image.new("RGB", (64, 36), color=(shade, shade, shade)).save(buf, format="JPEG")
        return ScreenFrame(
            jpeg_bytes=buf.getvalue(),
            width=1920,
            height=1080,
            scaled_width=1920,
            scaled_height=1080,
            monitor=MonitorInfo(0, 0, 1920, 1080, 1.0),
            timestamp_ms=1000,
            changed=True,
            mad_score=0.0,
            redacted_count=0,
            active_window=win,
            wm_class="Spotify",
        )

    f1 = _frame("Spotify", 40)
    f2 = _frame("Spotify", 55)  # hover highlight appeared
    f3 = _frame("Spotify - Playing", 120)
    obs1 = {"ok": True, "active_window": "Spotify", "element_count": 1, "elements": [{"id": 0, "type": "text", "label": "Track 1", "center": {"x": 300, "y": 300}}], "elements_map": {}}
    obs2 = {
        "ok": True,
        "active_window": "Spotify",
        "element_count": 2,
        "elements": [
            {"id": 0, "type": "text", "label": "Track 1", "center": {"x": 300, "y": 300}},
            {"id": 1, "type": "button", "label": "Play Track 1", "center": {"x": 180, "y": 300}},
        ],
        "elements_map": {},
    }
    obs3 = {"ok": True, "active_window": "Spotify - Playing", "element_count": 2, "elements": [{"id": 1, "type": "button", "label": "Pause", "center": {"x": 960, "y": 1000}}], "elements_map": {}}

    eng = FreefallEngine()
    captures = [(f1, obs1), (f2, obs2), (f3, obs3)]
    captured_skill_ctx: list[str] = []

    async def fake_capture(*, mode: str, include_omni: bool = True, emit_preview: bool = True):
        return captures.pop(0) if captures else (f3, obs3)

    async def fake_decide(instruction: str, frame: Any):
        return {"should_act": True, "needs_screen": True, "summary": "Play track"}

    async def fake_stream(
        instruction,
        mode,
        frame,
        dropped,
        include_screen=True,
        observation=None,
        step_history=None,
    ):
        captured_skill_ctx.append(eng._turn_skill_context)
        if not step_history:
            yield 'hover 260 300\ndouble_click 260 300\n'
        else:
            yield 'click "#1"\ndone "Track playing"\n'

    async def fake_exec(cmd, mode, frame=None, skip_post_verify=False):
        return {"ok": True}

    eng._capture_page_inference = fake_capture  # type: ignore[method-assign]
    eng.decide = fake_decide  # type: ignore[method-assign]
    eng._stream_planner_chunks = fake_stream  # type: ignore[method-assign]
    eng.execute_command = fake_exec  # type: ignore[method-assign]

    orig_provider = config_manager.settings.provider_mode
    try:
        config_manager.update(ConfigUpdateRequest(provider_mode="demo"))
        res = asyncio.run(eng.run_task("Play the first song on Spotify", mode_override="drive"))
        assert res["ok"] is True
        assert any("Spotify Interaction Rules" in ctx for ctx in captured_skill_ctx)
        assert any(s["id"] == "app-spotify-desktop" for s in res["active_skills"])
        # Verify hover triggered re-observation & invalidated stale double_click before next pass
        assert res["steps"][0]["op"] == "hover"
        assert res["steps"][0]["verification"]["method"] == "hover_reobserve"
        assert res["steps"][0]["verification"]["page_changed"] is True
        assert res["steps"][1]["command"] == 'click "#1"'
    finally:
        config_manager.update(ConfigUpdateRequest(provider_mode=orig_provider))


def test_skills_and_learning_api_and_mcp(tmp_path: Path, monkeypatch) -> None:
    from yoo_brain import server

    test_store = MemoryStore(db_path=tmp_path / "api_mem.db")
    test_reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
        state_provider=test_store.get_skill_states,
    )
    monkeypatch.setattr(server, "memory_store", test_store)
    monkeypatch.setattr(server, "skill_registry", test_reg)

    client = TestClient(server.app)
    env_res = client.get("/api/environment")
    assert env_res.status_code == 200 and env_res.json()["ok"] is True

    sk_res = client.get("/api/skills")
    assert sk_res.status_code == 200
    skill_ids = {s["id"] for s in sk_res.json()["skills"]}
    assert {"os-zorin-gnome-hotcorner", "app-spotify-desktop"}.issubset(skill_ids)

    # Toggle skill off/on
    tog = client.post("/api/skills/toggle", json={"skill_id": "app-spotify-desktop", "enabled": False})
    assert tog.status_code == 200 and tog.json()["state"]["enabled"] is False
    client.post("/api/skills/toggle", json={"skill_id": "app-spotify-desktop", "enabled": True})

    # Import markdown skill + export + delete
    md = "---\nid: api-demo-skill\nname: API Demo Skill\ncategory: app\n---\n\n# Demo\n- Step 1\n"
    imp = client.post("/api/skills/import", json={"markdown": md})
    assert imp.status_code == 200 and imp.json()["imported"][0]["id"] == "api-demo-skill"

    exp = client.get("/api/skills/export/api-demo-skill")
    assert exp.status_code == 200 and "API Demo Skill" in exp.text

    dl = client.delete("/api/skills/api-demo-skill")
    assert dl.status_code == 200 and dl.json()["ok"] is True

    # Teach API -> active lesson
    teach_res = client.post(
        "/api/teach",
        json={"scope_type": "app", "scope_key": "spotify", "rule": "Hover row before double-click."},
    )
    assert teach_res.status_code == 200 and teach_res.json()["lesson"]["status"] == "active"

    ls_res = client.get("/api/lessons?status=active")
    assert ls_res.status_code == 200 and len(ls_res.json()["lessons"]) == 1

    # Verify MCP tools registered
    tool_names = {t.name for t in mcp_app._tool_manager.list_tools()}
    assert {"yoo_list_skills", "yoo_teach_rule"}.issubset(tool_names)


def _zorin_env_for_sites() -> EnvironmentProfile:
    return EnvironmentProfile(
        os_name="linux",
        distro_id="zorin",
        distro_pretty="Zorin OS 18.2",
        desktop="zorin:GNOME",
        session_type="wayland",
        hot_corners_enabled=True,
        has_persistent_taskbar=False,
        shell_traits=["no_taskbar", "hot_corner"],
    )


def test_bundled_website_archetype_skills_loaded(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    by_id = {s.id: s for s in reg.list_skills()}

    expected_priorities = {
        "site-web-general": 40,
        "site-media-streaming": 75,
        "site-ecommerce-booking": 75,
        "site-saas-workspaces": 75,
        "site-social-feeds": 70,
    }
    for skill_id, prio in expected_priorities.items():
        assert skill_id in by_id, f"Missing bundled skill {skill_id}"
        assert by_id[skill_id].priority == prio
        assert by_id[skill_id].category == "site"
        assert by_id[skill_id].source == "bundled"


def test_open_spotify_com_prioritizes_spotify_and_zorin_over_web_general(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    env = _zorin_env_for_sites()

    # Exact app/site (92) + OS (80) strictly outrank browser fallback (40), even without "Spotify" in title
    ranked = reg.match_skills(
        env=env,
        wm_class="google-chrome",
        window_title="Web Player - Google Chrome",
        url_domain="open.spotify.com",
        limit=10,
    )
    ids = [doc.id for doc, _ in ranked]
    assert ids[0] == "app-spotify-desktop"
    assert ids[1] == "os-zorin-gnome-hotcorner"
    assert ids.index("os-zorin-gnome-hotcorner") < ids.index("site-web-general")

    prompt_block, meta = reg.build_prompt_block(
        env=env,
        wm_class="google-chrome",
        window_title="Spotify - Google Chrome",
        url_domain="open.spotify.com",
        max_chars=4200,
        limit=3,
    )
    meta_ids = [m["id"] for m in meta]
    assert meta_ids[:2] == ["app-spotify-desktop", "os-zorin-gnome-hotcorner"]
    assert "site-web-general" not in meta_ids
    assert len(prompt_block) <= 4200


def test_amazon_in_injects_ecommerce_booking_and_zorin(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    env = _zorin_env_for_sites()

    prompt_block, meta = reg.build_prompt_block(
        env=env,
        wm_class="google-chrome",
        window_title="Online Shopping site in India - Google Chrome",
        url_domain="amazon.in",
        max_chars=4200,
        limit=3,
    )
    meta_ids = [m["id"] for m in meta]
    assert meta_ids[0] == "os-zorin-gnome-hotcorner"
    assert meta_ids[1] == "site-ecommerce-booking"
    assert "site-web-general" not in meta_ids
    assert "Place Order" in prompt_block
    assert len(prompt_block) <= 4200

    assert extract_domain_hint("Deals on amazon.in - Brave") == "amazon.in"
    assert extract_domain_hint("Specs - notion.so - Google Chrome") == "notion.so"
    _, meta_from_title = reg.build_prompt_block(
        env=env,
        wm_class="Brave-browser",
        window_title="Deals on amazon.in - Brave",
        max_chars=4200,
        limit=3,
    )
    assert "site-ecommerce-booking" in [m["id"] for m in meta_from_title]
    assert "os-zorin-gnome-hotcorner" in [m["id"] for m in meta_from_title]


def test_unknown_domain_in_browser_falls_back_to_web_general(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    env = _zorin_env_for_sites()

    for wm in ("google-chrome", "Google-chrome", "brave-browser", "Brave-browser"):
        prompt_block, meta = reg.build_prompt_block(
            env=env,
            wm_class=wm,
            window_title="Some Unknown Site",
            url_domain="unknown-example.xyz",
            max_chars=4200,
            limit=3,
        )
        meta_ids = [m["id"] for m in meta]
        assert "site-web-general" in meta_ids
        assert meta_ids[0] == "os-zorin-gnome-hotcorner"
        assert "cookie" in prompt_block.lower()
        assert len(prompt_block) <= 4200


def test_other_archetype_skills_match_with_priority_tiers(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    env = _zorin_env_for_sites()

    cases = [
        ("netflix.com", "Watch - Google Chrome", "site-media-streaming", 75),
        ("github.com", "Pull Requests - Google Chrome", "site-saas-workspaces", 75),
        ("x.com", "Home - Google Chrome", "site-social-feeds", 70),
    ]
    for domain, title, expected_id, expected_prio in cases:
        matched = reg.match_skills(
            env=env,
            wm_class="google-chrome",
            window_title=title,
            url_domain=domain,
            limit=3,
        )
        ids = [d.id for d, _ in matched]
        assert ids[0] == "os-zorin-gnome-hotcorner"
        assert ids[1] == expected_id
        assert matched[1][0].priority == expected_prio
        assert "site-web-general" not in ids

    yt = reg.match_skills(
        env=env,
        wm_class="google-chrome",
        window_title="Demo - YouTube - Google Chrome",
        url_domain="youtube.com",
        limit=3,
    )
    yt_ids = [d.id for d, _ in yt]
    assert yt_ids[:3] == ["os-zorin-gnome-hotcorner", "site-youtube", "site-media-streaming"]
