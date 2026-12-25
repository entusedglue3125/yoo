"""Wave 2 Track 2A verification tests for feedback loop, dry-run safety, grounding, verifier, parser, and privacy."""

from __future__ import annotations

import asyncio
import io
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image, ImageDraw

from yoo_brain.a11y import AccessibilityEngine
from yoo_brain.config import config_manager
from yoo_brain.engine import FreefallEngine
from yoo_brain.grounding import GroundedTarget, _lookup_shadow_grounder, hybrid_find
from yoo_brain.line_parser import StreamingLineParser, parse_command_line
from yoo_brain.screen import MonitorInfo, ScreenFrame
from yoo_brain.verifier import (
    _detect_image_mime,
    check_destination_mismatch,
    compute_inference_diff,
    verify_action_with_inference,
)


def _make_solid_jpeg(color: tuple[int, int, int], size: tuple[int, int] = (200, 200)) -> bytes:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_frame(jpeg_bytes: bytes, active_window: str = "Editor", width: int = 200, height: int = 200) -> ScreenFrame:
    return ScreenFrame(
        jpeg_bytes=jpeg_bytes,
        width=width,
        height=height,
        scaled_width=width,
        scaled_height=height,
        monitor=MonitorInfo(0, 0, width, height, 1.0),
        timestamp_ms=int(time.time() * 1000),
        changed=True,
        mad_score=0.0,
        active_window=active_window,
    )


def test_empty_omniparser_overlap_ratio_is_one() -> None:
    b_obs = {"active_window": "Editor", "elements": []}
    a_obs = {"active_window": "Editor", "elements": []}
    diff = compute_inference_diff(None, b_obs, None, a_obs)
    assert diff["overlap_ratio"] == 1.0
    assert diff["before_count"] == 0
    assert diff["after_count"] == 0
    assert diff["elements_changed"] is False


def test_dry_run_side_effect_free_and_safety_preview() -> None:
    async def _run() -> None:
        engine = FreefallEngine()
        orig_mode = config_manager.settings.execution_mode
        config_manager.settings.execution_mode = "dry_run"
        try:
            # 1. Research fast path is skipped in dry_run (zero HTTP research)
            with patch("yoo_brain.engine.is_research_intent", return_value=True), patch(
                "yoo_brain.engine.run_research_task", new_callable=AsyncMock
            ) as mock_research, patch.object(
                engine, "_capture_page_inference", new_callable=AsyncMock, return_value=(None, None)
            ), patch.object(
                engine, "decide", new_callable=AsyncMock, return_value={"should_act": True, "needs_screen": False, "summary": "ok"}
            ), patch.object(
                engine, "_stream_planner_chunks"
            ) as mock_stream:
                async def _fake_stream(*args, **kwargs):
                    yield 'done "preview"\n'
                mock_stream.side_effect = _fake_stream
                res = await engine.run_task("research all github repos", mode_override="dry_run")
                assert res["mode"] == "dry_run"
                mock_research.assert_not_called()

            # 2. fetch / note / guide do not mutate state or hit HTTP in dry_run
            with patch("yoo_brain.engine.fetch_url", new_callable=AsyncMock) as mock_fetch:
                fetch_res = await engine.execute_command(parse_command_line('fetch "https://example.com"'), mode="dry_run")
                assert fetch_res["ok"] is True
                assert fetch_res["mode"] == "dry_run"
                mock_fetch.assert_not_called()
                assert "https://example.com" not in engine._turn_notes

            note_res = await engine.execute_command(parse_command_line('note "k1" "secret"'), mode="dry_run")
            assert note_res["ok"] is True
            assert "k1" not in engine._turn_notes

            guide_len = len(engine._guide_history)
            guide_res = await engine.execute_command(parse_command_line('guide 100 100 "Look here"'), mode="dry_run")
            assert guide_res["ok"] is True
            assert len(engine._guide_history) == guide_len

            # 3. High-risk command surfaces would_require_confirmation in dry_run
            shell_res = await engine.execute_command(parse_command_line('shell "rm -rf /tmp/foo"'), mode="dry_run")
            assert shell_res["ok"] is True
            assert shell_res["would_require_confirmation"] is True
            assert shell_res["safety_preview"]["would_require_confirmation"] is True

            # 4. drag / copy_text / paste_at resolve targets in dry_run
            fake_start = GroundedTarget(True, 10, 20, {"left": 0, "top": 10, "width": 20, "height": 20}, 0.9, "src", "a11y", 200, 200)
            fake_end = GroundedTarget(True, 110, 120, {"left": 100, "top": 110, "width": 20, "height": 20}, 0.9, "dst", "a11y", 200, 200)
            with patch("yoo_brain.engine.hybrid_find", new_callable=AsyncMock, side_effect=[fake_start, fake_end]):
                drag_res = await engine.execute_command(parse_command_line('drag "src" "dst"'), mode="dry_run")
                assert drag_res["ok"] is True
                assert drag_res["target"]["x"] == 10
                assert drag_res["end_target"]["x"] == 110

            with patch("yoo_brain.engine.hybrid_find", new_callable=AsyncMock, return_value=fake_start):
                copy_res = await engine.execute_command(parse_command_line('copy_text "src"'), mode="dry_run")
                assert copy_res["ok"] is True
                assert copy_res["target"]["x"] == 10

            with patch("yoo_brain.engine.hybrid_find", new_callable=AsyncMock, return_value=fake_end):
                paste_res = await engine.execute_command(parse_command_line('paste_at "dst"'), mode="dry_run")
                assert paste_res["ok"] is True
                assert paste_res["target"]["x"] == 110
        finally:
            config_manager.settings.execution_mode = orig_mode

    asyncio.run(_run())


def test_hybrid_find_capture_error_returns_not_found_outside_demo() -> None:
    async def _run() -> None:
        orig_provider = config_manager.settings.provider_mode
        orig_planner = config_manager.settings.planner_model
        config_manager.settings.provider_mode = "gemini"
        config_manager.settings.planner_model = "gemini-2.5-flash"
        try:
            with patch("yoo_brain.grounding._lookup_shadow_grounder", return_value=None), patch(
                "yoo_brain.grounding.a11y_engine.find_element", return_value=None
            ), patch("yoo_brain.grounding.screen_stream.capture", side_effect=RuntimeError("no display")):
                res = await hybrid_find("Submit")
                assert res.found is False
                assert res.source == "capture_error"
        finally:
            config_manager.settings.provider_mode = orig_provider
            config_manager.settings.planner_model = orig_planner

    asyncio.run(_run())


def test_shadow_grounder_lookup_enforces_max_age_even_when_running() -> None:
    fake_snap = SimpleNamespace(
        timestamp_ms=(time.time() - 10.0) * 1000.0,
        elements=(SimpleNamespace(som_id=1, x=50, y=50, bbox={"left": 40, "top": 40, "width": 20, "height": 20}, label="Save", source="at-spi2"),),
        width=1920,
        height=1080,
        dpi_scale=1.0,
        offset_x=0,
        offset_y=0,
    )
    with patch("perception.shadow_grounder.shadow_grounder") as mock_sg:
        mock_sg.get_snapshot.return_value = fake_snap
        mock_sg.is_running.return_value = True
        mock_sg.lookup.return_value = fake_snap.elements[0]
        hit = _lookup_shadow_grounder("Save", max_age_ms=2000.0)
        assert hit is None


def test_parser_flush_enforces_window_changed_stale_guard() -> None:
    async def _run() -> None:
        engine = FreefallEngine()
        executed_cmds: list[str] = []

        async def _fake_stream(*args, **kwargs):
            yield 'click "Open"\n'
            yield 'type "should not run"'  # no trailing newline -> arrives via parser.flush()

        async def _fake_exec(cmd, mode, frame=None, skip_post_verify=False):
            executed_cmds.append(cmd.op)
            return {"ok": True}

        async def _fake_verify(*args, **kwargs):
            ver = SimpleNamespace(
                verified=True,
                page_changed=False,
                evidence="window changed",
                before_summary={"active_window": "AppA"},
                after_summary={"active_window": "AppB"},
                to_dict=lambda: {
                    "verified": True,
                    "page_changed": False,
                    "diff": {"window_changed": True, "before_count": 5, "after_count": 5, "overlap_ratio": 0.9},
                    "evidence": "window changed",
                },
            )
            return ver, None, None

        with patch.object(engine, "_capture_page_inference", new_callable=AsyncMock, return_value=(None, None)), patch.object(
            engine, "decide", new_callable=AsyncMock, return_value={"should_act": True, "needs_screen": False, "summary": "ok"}
        ), patch.object(engine, "_stream_planner_chunks", side_effect=_fake_stream), patch.object(
            engine, "execute_command", side_effect=_fake_exec
        ), patch.object(engine, "_verify_executed_step", side_effect=_fake_verify), patch(
            "yoo_brain.engine.is_research_intent", return_value=False
        ):
            # Force single pass by returning empty on second call
            calls = [0]
            orig_stream = _fake_stream

            async def _once_stream(*args, **kwargs):
                calls[0] += 1
                if calls[0] == 1:
                    async for c in orig_stream(*args, **kwargs):
                        yield c

            with patch.object(engine, "_stream_planner_chunks", side_effect=_once_stream):
                await engine.run_task("click open and type", mode_override="drive")

        assert executed_cmds == ["click"]

    asyncio.run(_run())


def test_stream_error_after_partial_output_suppresses_flush_and_resets_prev_som() -> None:
    async def _run() -> None:
        engine = FreefallEngine()
        engine._prev_som_snapshot = {"stale": True}
        executed_cmds: list[str] = []

        async def _failing_stream(*args, **kwargs):
            yield 'say "partial"\n'
            yield 'click "tail-no-newline"'
            engine._turn_stream_error = "TimeoutError: mid-stream drop"

        async def _fake_exec(cmd, mode, frame=None, skip_post_verify=False):
            executed_cmds.append(cmd.raw)
            return {"ok": True}

        with patch.object(engine, "_capture_page_inference", new_callable=AsyncMock, return_value=(None, None)), patch.object(
            engine, "decide", new_callable=AsyncMock, return_value={"should_act": True, "needs_screen": False, "summary": "ok"}
        ), patch.object(engine, "_stream_planner_chunks", side_effect=_failing_stream), patch.object(
            engine, "execute_command", side_effect=_fake_exec
        ), patch("yoo_brain.engine.is_research_intent", return_value=False):
            await engine.run_task("do partial", mode_override="dry_run")

        assert engine._prev_som_snapshot is None
        assert all("tail-no-newline" not in c for c in executed_cmds)

    asyncio.run(_run())


def test_verifier_png_mime_answer_unbacked_and_localized_mad() -> None:
    async def _run() -> None:
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        assert _detect_image_mime(png_bytes) == "image/png"
        assert _detect_image_mime(b"\xff\xd8\xff\xe0" + b"\x00" * 16) == "image/jpeg"

        # Unbacked answer even with method="research_synthesis" must NOT verify
        ver = await verify_action_with_inference(
            instruction="summarize repo",
            action_desc='answer "done"',
            op="answer",
            mode="drive",
            action_result={"ok": True, "method": "research_synthesis", "sources": [], "notes": {}},
            before_frame=None,
            before_obs=None,
            after_frame=None,
            after_obs=None,
        )
        assert ver.verified is False
        assert ver.method == "research_unbacked"

        # Localized MAD: small change inside target bbox should trigger pixel_changed=True
        base = _make_solid_jpeg((20, 20, 20), (200, 200))
        im = Image.open(io.BytesIO(base)).convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle((10, 10, 40, 40), fill=(240, 240, 240))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        after = buf.getvalue()

        f_before = _make_frame(base)
        f_after = _make_frame(after)
        diff = compute_inference_diff(
            f_before,
            {"active_window": "Editor", "elements": []},
            f_after,
            {"active_window": "Editor", "elements": []},
            target_bbox={"left": 10, "top": 10, "width": 30, "height": 30},
        )
        assert diff["local_mad_score"] is not None
        assert diff["local_mad_score"] > 10.0
        assert diff["pixel_changed"] is True

        # check_destination_mismatch tautology fix: unrelated instruction should return None
        assert check_destination_mismatch("open calculator", "GitHub") is None

    asyncio.run(_run())


def test_line_parser_quoted_multiline_and_open_query_join() -> None:
    parser = StreamingLineParser()
    assert parser.feed('type "line one\n') == []
    cmds = parser.feed('line two"\n')
    assert len(cmds) == 1
    assert cmds[0].op == "type"
    assert cmds[0].args["text"] == "line one\nline two"

    open_cmd = parse_command_line("open python asyncio tutorial")
    assert open_cmd is not None
    assert open_cmd.op == "open"
    assert open_cmd.args["url"] == "python asyncio tutorial"


def test_a11y_filters_excluded_apps() -> None:
    engine = AccessibilityEngine()
    orig_excl = list(config_manager.settings.excluded_apps)
    orig_priv = config_manager.settings.private_mode
    config_manager.settings.excluded_apps = ["1Password", "KeePass"]
    config_manager.settings.private_mode = False
    try:
        mock_bridge = MagicMock()
        mock_bridge.is_available.return_value = True
        mock_bridge.request.return_value = {
            "ok": True,
            "elements": [
                {"som_id": 1, "name": "Master Password", "role": "entry", "app_name": "1Password"},
                {"som_id": 2, "name": "Submit", "role": "push button", "app_name": "Firefox"},
            ],
        }
        engine._atspi = None
        engine._bridge = mock_bridge
        els = engine.snapshot_elements()
        assert len(els) == 1
        assert els[0]["app_name"] == "Firefox"
        passed_req = mock_bridge.request.call_args[0][0]
        assert "1password" in passed_req["excluded_apps"]
    finally:
        config_manager.settings.excluded_apps = orig_excl
        config_manager.settings.private_mode = orig_priv
