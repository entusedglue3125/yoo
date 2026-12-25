"""Tests for Priority 1 fixes (hover IPC/grounding) and NOCA-ported patterns."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from yoo_brain.browser_controller import (
    LightweightBrowserController,
    filter_completed_downloads,
    get_controller_surfaces_status,
)
from yoo_brain.environment import EnvironmentProfile
from yoo_brain.server import app
from yoo_brain.skills import BUNDLED_SKILLS_DIR, SkillRegistry
from yoo_brain.verifier import assess_task_completion


def test_rust_actuate_supports_hover_dry_run() -> None:
    from yoo_brain.actuation import execute_gui_action

    res = asyncio.run(execute_gui_action({"action": "hover", "dry_run": True}))
    assert res["ok"] is True
    assert res["action"] == "hover"


def test_locate_and_click_preserves_hover_action(monkeypatch) -> None:
    from yoo_brain import grounding
    from yoo_brain.screen import CaptureRect, MonitorInfo, ScreenFrame

    captured: list[dict[str, Any]] = []

    async def _fake_exec(payload: dict[str, Any], clearance: Any = None) -> dict[str, Any]:
        captured.append(dict(payload))
        return {"ok": True, "action": payload["action"], "cursor_after": [100, 120]}

    fake_frame = ScreenFrame(
        jpeg_bytes=b"",
        width=1920,
        height=1080,
        scaled_width=1920,
        scaled_height=1080,
        timestamp_ms=0,
        monitor=MonitorInfo(0, 0, 1920, 1080, 1.0),
        capture_rect=CaptureRect("display:0", "display", "Display 0", 0, 0, 1920, 1080, 1.0, 1.0, 1.0),
        active_window="Spotify",
        wm_class="Spotify",
        changed=False,
        mad_score=0.0,
        redacted_count=0,
    )

    async def _fake_locate(*_a, **_kw):
        return grounding.GroundedTarget(
            found=True,
            x=100,
            y=120,
            bbox={"left": 90, "top": 110, "width": 20, "height": 20},
            label="Track Row",
            source="omniparser_som",
            confidence=0.95,
            screen_width=1920,
            screen_height=1080,
            element_id=7,
        )

    async def _fake_obs(*_a, **_kw):
        return {"ok": True, "elements": [], "elements_map": {}, "element_count": 0}

    monkeypatch.setattr(grounding, "execute_gui_action", _fake_exec)
    monkeypatch.setattr(grounding, "locate_element_by_som_id", _fake_locate)
    monkeypatch.setattr(grounding, "observe_screen", _fake_obs)
    monkeypatch.setattr(grounding, "get_last_observation", lambda **_kw: {"ok": True, "elements": [], "elements_map": {}, "element_count": 0})
    monkeypatch.setattr(grounding.screen_stream, "capture", lambda *_a, **_kw: fake_frame)

    res = asyncio.run(grounding.locate_and_click("Track Row", action="hover", mode="drive"))
    assert res["ok"] is True
    assert captured and captured[0]["action"] == "hover"


def test_noca_ported_skills_and_verification_extraction(tmp_path: Path) -> None:
    reg = SkillRegistry(
        bundled_dir=BUNDLED_SKILLS_DIR,
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    ids = {s.id for s in reg.list_skills()}
    assert "os-linux-desktop-workflow" in ids
    assert "site-web-verification" in ids

    ver_checks = reg.extract_verification_checks(["os-linux-desktop-workflow", "site-web-verification"])
    assert "os-linux-desktop-workflow" in ver_checks
    assert "site-web-verification" in ver_checks
    assert ".crdownload" in ver_checks

    env = EnvironmentProfile(
        os_name="linux",
        distro_id="zorin",
        distro_pretty="Zorin OS 18.2",
        desktop="zorin:GNOME",
        session_type="x11",
        hot_corners_enabled=True,
        has_persistent_taskbar=False,
        shell_traits=["no_taskbar", "hot_corner"],
    )
    matched = reg.match_skills(
        env=env,
        wm_class="gnome-terminal",
        window_title="Terminal",
        instruction="Check the downloaded config file directory",
        limit=4,
    )
    assert "os-linux-desktop-workflow" in [d.id for d, _ in matched]


def test_end_of_task_assessor_modes() -> None:
    sim = asyncio.run(
        assess_task_completion(
            instruction="Open settings",
            mode="dry_run",
            steps=[{"command": 'click "Settings"', "op": "click", "verified": True}],
            final_frame=None,
            final_obs=None,
        )
    )
    assert sim.satisfied is True and sim.status == "satisfied" and sim.method == "simulated"

    empty = asyncio.run(
        assess_task_completion(
            instruction="Open settings",
            mode="drive",
            steps=[],
            final_frame=None,
            final_obs=None,
        )
    )
    assert empty.satisfied is False and empty.status == "unknown"

    unmet = asyncio.run(
        assess_task_completion(
            instruction="Click save",
            mode="drive",
            steps=[{"command": 'click "Save"', "op": "click", "verified": False, "verification": {"evidence": "no delta"}}],
            final_frame=None,
            final_obs=None,
            consecutive_failures=1,
        )
    )
    assert unmet.satisfied is False and unmet.status == "unmet" and len(unmet.gaps) == 1

    ok = asyncio.run(
        assess_task_completion(
            instruction="Open Spotify",
            mode="drive",
            steps=[
                {
                    "command": "open spotify",
                    "op": "open",
                    "verified": True,
                    "verification": {"page_changed": True, "evidence": "window changed to Spotify"},
                }
            ],
            final_frame=None,
            final_obs=None,
        )
    )
    assert ok.satisfied is True and ok.status == "satisfied"


def test_browser_controller_downloads_and_surfaces_api(tmp_path: Path) -> None:
    (tmp_path / "report.pdf").write_bytes(b"ok")
    (tmp_path / "movie.mp4.crdownload").write_bytes(b"partial")
    (tmp_path / "archive.zip.part").write_bytes(b"partial")
    completed = filter_completed_downloads(tmp_path, before_mtimes={})
    assert [Path(p).name for p in completed] == ["report.pdf"]

    surfaces = get_controller_surfaces_status()
    assert {"computer", "browser", "terminal"} <= set(surfaces.keys())

    ctrl = LightweightBrowserController(cdp_url="http://127.0.0.1:59999")
    st = ctrl.status()
    expected_mode = "browse_cli_local" if st["browse_cli"]["installed"] else "pixel_fallback"
    assert st["cdp_ready"] is False and st["mode"] == expected_mode

    client = TestClient(app)
    resp = client.get("/api/controllers")
    assert resp.status_code == 200 and resp.json()["ok"] is True
    assert "computer" in resp.json()["surfaces"]
    bresp = client.get("/api/browser/status")
    assert bresp.status_code == 200 and bresp.json()["surface"] == "browser"
