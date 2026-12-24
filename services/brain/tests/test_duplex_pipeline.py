"""Phase 6 verification tests for Yoo's full-duplex pipeline refactor.

Covers:
1. Transport (`transport/` + `yoo_brain/config.py`)
2. Shadow Grounder (`perception/shadow_grounder.py`)
3. Actuation & Epoch Barge-In (`actuation/` + `yoo_brain/line_parser.py`)
4. Safety Gate & `action_knowledge` (`safety/guard.py` + `yoo_brain/memory.py`)
5. Offline Ollama Fallback (`local/`) & Telemetry (`yoo_brain/telemetry.py`)
6. End-to-End Integration Smoke (zero OS calls, zero live API calls)
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from google.genai import types
from PIL import Image

from actuation import BatchActuator, EpochController, is_headless_cli_op
from local import (
    KeyframeScheduler,
    LocalOllamaClient,
    ReflexRouter,
    diff_ui_snapshots,
    should_send_keyframe,
)
from local.delta_diff import DEFAULT_KEYFRAME_DELAY_MS
from perception.shadow_grounder import (
    CaptureRectLike,
    ShadowGrounder,
    SoMElement,
    SoMSnapshot,
    VRAMThrottle,
    compute_frame_l1_diff,
    diff_snapshots,
    downsample_grayscale_160x90,
    global_to_local_coords,
    is_opaque_app,
    local_to_global_coords,
    render_som_overlay,
)
from safety.guard import TwoTierSafetyGuard
from transport import (
    DuplexLiveSession,
    HybridLiveSession,
    create_transport_session,
    get_genai_version,
    is_duplex_supported,
    mark_tools_non_blocking,
    resolve_transport_mode,
)
from transport import factory as transport_factory
from yoo_brain import config as config_mod
from yoo_brain import memory as memory_mod
from yoo_brain import telemetry
from yoo_brain.line_parser import LineParser, StreamingLineParser, parse_command_line


# ---------------------------------------------------------------------------
# Helpers & Fake Doubles (Zero live network / Zero OS input injection)
# ---------------------------------------------------------------------------


def _make_jpeg_bytes(width: int = 160, height: int = 90, color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _make_tool(name: str = "ui_act") -> types.Tool:
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=name,
                description="Execute batched UI ops",
                parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            )
        ]
    )


class _FakeDuplexRawSession:
    def __init__(self) -> None:
        self.audio_sent: list[tuple[bytes, str]] = []
        self.video_sent: list[tuple[bytes, str]] = []
        self.tool_responses: list[list[Any]] = []
        self.completed = False
        self.closed = False

    async def send_audio(self, data: bytes, mime_type: str = "audio/opus") -> None:
        self.audio_sent.append((data, mime_type))

    async def send_video(self, data: bytes, mime_type: str = "image/jpeg") -> None:
        self.video_sent.append((data, mime_type))

    async def send_tool_response(self, function_responses: list[Any]) -> None:
        self.tool_responses.append(function_responses)

    async def complete(self) -> None:
        self.completed = True

    async def close(self) -> None:
        self.closed = True


class _FakeDuplexClient:
    def __init__(self) -> None:
        self.create_kwargs: list[dict[str, Any]] = []
        self.raw_session = _FakeDuplexRawSession()

        async def _create(**kwargs: Any) -> _FakeDuplexRawSession:
            self.create_kwargs.append(kwargs)
            return self.raw_session

        self.aio = SimpleNamespace(interactions=SimpleNamespace(create=_create))


class _FakeHybridRawSession:
    def __init__(self) -> None:
        self.client_contents: list[tuple[Any, bool]] = []
        self.realtime_inputs: list[dict[str, Any]] = []
        self.tool_responses: list[list[Any]] = []
        self.closed = False

    async def send_client_content(self, *, turns: Any, turn_complete: bool = True) -> None:
        self.client_contents.append((turns, turn_complete))

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.realtime_inputs.append(kwargs)

    async def send_tool_response(self, function_responses: list[Any]) -> None:
        self.tool_responses.append(function_responses)

    async def close(self) -> None:
        self.closed = True


class _FakeHybridConnectCM:
    def __init__(self, raw_session: _FakeHybridRawSession) -> None:
        self.raw_session = raw_session
        self.entered = False
        self.exited = False

    async def __aenter__(self) -> _FakeHybridRawSession:
        self.entered = True
        return self.raw_session

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.exited = True
        await self.raw_session.close()


class _FakeHybridClient:
    def __init__(self) -> None:
        self.connect_calls: list[dict[str, Any]] = []
        self.raw_session = _FakeHybridRawSession()
        self.cm = _FakeHybridConnectCM(self.raw_session)

        def _connect(*, model: str, config: Any = None) -> _FakeHybridConnectCM:
            self.connect_calls.append({"model": model, "config": config})
            return self.cm

        self.aio = SimpleNamespace(live=SimpleNamespace(connect=_connect))


def _contains_emoji(text: str) -> bool:
    return bool(
        re.search(
            r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF]",
            text,
        )
    )


# ---------------------------------------------------------------------------
# 1. Transport (`transport/` + `config.py`)
# ---------------------------------------------------------------------------


class TestTransportLayer:
    def test_config_transport_mode_env_resolution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for mode in ("duplex", "hybrid", "legacy"):
            monkeypatch.setenv("YOO_TRANSPORT_MODE", mode)
            settings = config_mod.YooSettings(transport_mode=mode)
            assert settings.transport_mode == mode
        assert "duplex" in config_mod.TRANSPORT_MODES
        assert "hybrid" in config_mod.TRANSPORT_MODES
        assert "legacy" in config_mod.TRANSPORT_MODES

    def test_factory_resolution_and_fallbacks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Normal resolution with supported version & credentials
        assert resolve_transport_mode("legacy", execution_mode="drive", has_credentials=True) == "legacy"
        assert resolve_transport_mode("unknown_mode", execution_mode="drive", has_credentials=True) == "legacy"
        if is_duplex_supported():
            assert resolve_transport_mode("duplex", execution_mode="drive", has_credentials=True) == "duplex"
            assert resolve_transport_mode("duplex", execution_mode="guide", has_credentials=True) == "duplex"
            assert resolve_transport_mode("duplex", execution_mode="background", has_credentials=True) == "hybrid"
            assert resolve_transport_mode("hybrid", execution_mode="drive", has_credentials=True) == "hybrid"

        # Credential fallback -> legacy
        assert resolve_transport_mode("duplex", execution_mode="drive", has_credentials=False) == "legacy"
        assert resolve_transport_mode("hybrid", execution_mode="drive", has_credentials=False) == "legacy"
        assert (
            create_transport_session(requested_mode="duplex", has_credentials=False) is None
        )

        # Version fallback (< 3.11.0) -> legacy
        monkeypatch.setattr(transport_factory, "get_genai_version", lambda: "3.10.9")
        assert is_duplex_supported() is False
        assert resolve_transport_mode("duplex", execution_mode="drive", has_credentials=True) == "legacy"
        assert resolve_transport_mode("hybrid", execution_mode="drive", has_credentials=True) == "legacy"
        assert create_transport_session(requested_mode="duplex", has_credentials=True) is None

    def test_duplex_session_contract_and_lifecycle(self) -> None:
        async def _run() -> None:
            client = _FakeDuplexClient()
            wake_events: list[str] = []
            session = DuplexLiveSession(
                client=client,
                system_instruction="Be concise.",
                tools=[_make_tool("ui_act")],
                idle_timeout_seconds=15,
                on_wake_pause=lambda: wake_events.append("pause"),
                on_wake_resume=lambda: wake_events.append("resume"),
            )

            await session.open()
            assert session.is_open
            assert wake_events == ["pause"]

            assert len(client.create_kwargs) == 1
            kw = client.create_kwargs[0]
            assert kw["store"] is False
            assert kw["generation_config"]["thinking_level"] == "low"
            assert kw["generation_config"]["audio_config"]["standby_config"]["idle_timeout_seconds"] == 15

            # Diff-gated frames capped at 1 FPS
            frame = b"\xff\xd8\xff\xe0fakejpeg"
            assert await session.send_frame(frame, changed=False, now=10.0) is False
            assert await session.send_frame(frame, changed=True, now=10.0) is True
            assert await session.send_frame(frame, changed=True, now=10.4) is False
            assert await session.send_frame(frame, changed=True, now=11.05) is True
            assert len(client.raw_session.video_sent) == 2

            # Complete immediately stops idle billing and resumes wake-word listener
            await session.complete(reason="double_esc")
            assert session.completed is True
            assert session.close_reason == "double_esc"
            assert client.raw_session.completed is True
            assert wake_events == ["pause", "resume"]

            # Test idle_timeout and task_complete reasons on fresh sessions
            for reason in ("idle_timeout", "task_complete"):
                c2 = _FakeDuplexClient()
                s2 = DuplexLiveSession(client=c2, idle_timeout_seconds=15)
                await s2.open()
                await s2.complete(reason=reason)
                assert c2.raw_session.completed is True
                assert s2.close_reason == reason

        asyncio.run(_run())

    def test_hybrid_session_text_non_blocking_and_silent_scheduling(self) -> None:
        async def _run() -> None:
            client = _FakeHybridClient()
            tools = [_make_tool("ui_act")]
            marked = mark_tools_non_blocking(tools)
            decl = marked[0].function_declarations[0]
            assert decl.behavior == types.Behavior.NON_BLOCKING

            session = HybridLiveSession(
                client=client,
                system_instruction="Hybrid test",
                tools=tools,
            )
            await session.open()
            assert session.is_open

            # Mid-session discrete text input
            sent = await session.send_text("Click submit after loading", turn_complete=True)
            assert sent is True
            assert len(client.raw_session.client_contents) == 1
            turns, turn_complete = client.raw_session.client_contents[0]
            assert turn_complete is True
            assert turns.parts[0].text == "Click submit after loading"

            # SILENT scheduling for routine actions
            fr = types.FunctionResponse(id="c1", name="ui_act", response={"result": "ok"})
            assert await session.send_tool_response([fr], scheduling="SILENT") is True
            sent_fr = client.raw_session.tool_responses[0][0]
            assert sent_fr.scheduling == types.FunctionResponseScheduling.SILENT

            await session.close(reason="done")
            assert client.raw_session.closed is True

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Shadow Grounder (`perception/shadow_grounder.py`)
# ---------------------------------------------------------------------------


class TestShadowGrounder:
    def test_diff_gating_skips_identical_and_triggers_on_dirty(self) -> None:
        dirty_pushes: list[Any] = []
        grounder = ShadowGrounder(
            diff_threshold=2.0,
            a11y_fn=lambda app, title: [
                SoMElement(som_id=1, x=100, y=50, bbox={"left": 80, "top": 35, "width": 40, "height": 30}, role="button", label="OK")
            ],
            on_dirty_frame=dirty_pushes.append,
        )

        frame_a = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        frame_b = frame_a.copy()
        frame_c = np.full((1080, 1920, 3), 200, dtype=np.uint8)

        res1 = grounder.process_frame(frame_a, app_name="gnome-terminal", window_title="Terminal")
        assert res1.is_dirty is True
        assert grounder.frames_dirty == 1

        res2 = grounder.process_frame(frame_b, app_name="gnome-terminal", window_title="Terminal")
        assert res2.is_dirty is False
        assert res2.diff_score == 0.0
        assert grounder.frames_dropped == 1
        assert grounder.omniparser_skipped_clean == 1

        res3 = grounder.process_frame(frame_c, app_name="gnome-terminal", window_title="Terminal")
        assert res3.is_dirty is True
        assert res3.diff_score > 100.0
        assert grounder.frames_dirty == 2

        thumb_a = downsample_grayscale_160x90(frame_a)
        thumb_c = downsample_grayscale_160x90(frame_c)
        assert thumb_a.shape == (90, 160)
        assert compute_frame_l1_diff(thumb_a, thumb_a) == 0.0
        assert compute_frame_l1_diff(thumb_a, thumb_c) > 100.0

    def test_som_o1_lookup_p95_under_10ms_and_dual_monitor_dpi_roundtrip(self) -> None:
        elements = [
            SoMElement(
                som_id=i,
                x=100 + i,
                y=200 + (i % 50),
                bbox={"left": 90 + i, "top": 190 + (i % 50), "width": 40, "height": 24},
                role="button",
                label=f"Control {i}",
            )
            for i in range(1, 501)
        ]
        grounder = ShadowGrounder()
        grounder.push_snapshot(elements, width=2560, height=1440, dpi_scale=1.5, offset_x=1920, offset_y=-120)

        latencies_ms: list[float] = []
        for idx in range(1, 501):
            t0 = time.perf_counter()
            hit_int = grounder.lookup(idx)
            hit_str = grounder.lookup(str(idx))
            hit_lbl = grounder.lookup(f"control {idx}")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0 / 3.0)
            assert hit_int is not None and hit_int.som_id == idx
            assert hit_str is not None and hit_str.som_id == idx
            assert hit_lbl is not None and hit_lbl.som_id == idx

        ordered = sorted(latencies_ms)
        p95 = ordered[int(0.95 * (len(ordered) - 1))]
        assert p95 < 10.0, f"SoM lookup p95 {p95:.4f} ms exceeded 10 ms"

        # Dual-monitor offset + fractional DPI round-trip (<= 1 px)
        for lx, ly in ((0, 0), (150, 225), (960, 540), (1919, 1079)):
            gx, gy = local_to_global_coords(lx, ly, offset_x=1920, offset_y=-120, dpi_scale=1.5)
            rx, ry = global_to_local_coords(gx, gy, offset_x=1920, offset_y=-120, dpi_scale=1.5)
            assert abs(rx - lx) <= 1 and abs(ry - ly) <= 1

    def test_accessibility_first_and_vram_gated_omniparser(self) -> None:
        omni_calls = 0

        def _fake_omni(image_bytes: bytes, rect: Any) -> list[SoMElement]:
            nonlocal omni_calls
            omni_calls += 1
            return [
                SoMElement(
                    som_id=99,
                    x=400,
                    y=300,
                    bbox={"left": 380, "top": 285, "width": 40, "height": 30},
                    role="icon",
                    label="Canvas Icon",
                    source="omniparser_v2",
                )
            ]

        vram_usage = {"mb": 3000}
        throttle = VRAMThrottle(cooldown_s=1.0, vram_ceiling_mb=7900, vram_probe_fn=lambda: vram_usage["mb"])
        grounder = ShadowGrounder(
            vram_throttle=throttle,
            a11y_fn=lambda app, title: [
                SoMElement(som_id=1, x=10, y=10, bbox={"left": 0, "top": 0, "width": 20, "height": 20}, role="button", label="File")
            ],
            omniparser_fn=_fake_omni,
        )

        img_bytes = _make_jpeg_bytes()
        frame_a = np.full((180, 320, 3), 10, dtype=np.uint8)
        frame_b = np.full((180, 320, 3), 240, dtype=np.uint8)
        frame_c = np.full((180, 320, 3), 120, dtype=np.uint8)

        # Non-opaque native app -> OmniParser must NOT run
        assert not is_opaque_app("nautilus", "Home")
        grounder.process_frame(frame_a, image_bytes=img_bytes, app_name="nautilus", window_title="Home")
        assert omni_calls == 0
        assert grounder.omniparser_skipped_native == 1

        # Opaque app under VRAM ceiling -> OmniParser runs
        assert is_opaque_app("google-chrome", "Dashboard")
        grounder.process_frame(frame_b, image_bytes=img_bytes, app_name="google-chrome", window_title="Dashboard")
        assert omni_calls == 1
        assert grounder.lookup(99) is not None

        # Immediate second opaque dirty frame -> blocked by cooldown
        grounder.process_frame(frame_c, image_bytes=img_bytes, app_name="google-chrome", window_title="Dashboard")
        assert omni_calls == 1
        assert grounder.omniparser_skipped_vram == 1

        # High VRAM >= 7900 MB -> blocked even with cooldown=0
        high_vram = VRAMThrottle(cooldown_s=0.0, vram_ceiling_mb=7900, vram_probe_fn=lambda: 8000)
        allowed, reason = high_vram.try_acquire()
        assert allowed is False
        assert "vram_ceiling_exceeded" in reason

        # Lock busy -> blocked
        lock_throttle = VRAMThrottle(cooldown_s=0.0, vram_ceiling_mb=7900, vram_probe_fn=lambda: 1000)
        ok1, _ = lock_throttle.try_acquire()
        ok2, busy_reason = lock_throttle.try_acquire()
        lock_throttle.release()
        assert ok1 is True and ok2 is False and busy_reason == "vram_lock_busy"

    def test_render_som_overlay_and_diff_snapshots(self) -> None:
        base_bytes = _make_jpeg_bytes(320, 180, (15, 25, 45))
        snap1 = SoMSnapshot(
            frame_id=1,
            timestamp_ms=1000,
            elements=(
                SoMElement(som_id=1, x=80, y=60, bbox={"left": 60, "top": 45, "width": 40, "height": 30}, role="button", label="Run"),
                SoMElement(som_id=2, x=200, y=60, bbox={"left": 180, "top": 45, "width": 40, "height": 30}, role="button", label="Stop"),
            ),
            width=320,
            height=180,
        )
        snap2 = SoMSnapshot(
            frame_id=2,
            timestamp_ms=2000,
            elements=(
                SoMElement(som_id=1, x=80, y=60, bbox={"left": 60, "top": 45, "width": 40, "height": 30}, role="button", label="Pause"),
                SoMElement(som_id=3, x=260, y=60, bbox={"left": 240, "top": 45, "width": 40, "height": 30}, role="text", label="Done"),
            ),
            width=320,
            height=180,
        )
        overlay = render_som_overlay(base_bytes, snap1)
        assert isinstance(overlay, bytes) and len(overlay) > 100
        assert overlay != base_bytes

        delta = diff_snapshots(snap1, snap2)
        assert '~ [1] button "Run" -> "Pause"' in delta
        assert '+ [3] text "Done"' in delta
        assert '- [2] button "Stop"' in delta


# ---------------------------------------------------------------------------
# 3. Actuation & Epoch Barge-In (`actuation/` + `yoo_brain/line_parser.py`)
# ---------------------------------------------------------------------------


class TestActuationAndEpoch:
    def test_line_parser_micro_macros_and_batch(self) -> None:
        assert LineParser is StreamingLineParser

        c1 = parse_command_line("click_id:42")
        assert c1 is not None and c1.op == "click_id" and c1.args["som_id"] == 42

        c2 = parse_command_line("fill_and_submit:7|hello world|true")
        assert c2 is not None and c2.op == "fill_and_submit"
        assert c2.args["som_id"] == 7 and c2.args["text"] == "hello world" and c2.args["submit"] is True

        c3 = parse_command_line("scroll_until:Footer|down|4")
        assert c3 is not None and c3.op == "scroll_until"
        assert c3.args["target"] == "Footer" and c3.args["direction"] == "down" and c3.args["max_scrolls"] == 4

        c4 = parse_command_line('ui_act:["click_id:1", "fill_and_submit:2|abc|false"]')
        assert c4 is not None and c4.op == "ui_act" and len(c4.args["ops"]) == 2

    def test_batch_actuator_som_dpi_silent_headless_and_dry_run(self) -> None:
        async def _run() -> None:
            injected: list[dict[str, Any]] = []

            async def _fake_inject(payload: dict[str, Any]) -> dict[str, Any]:
                injected.append(payload)
                return {"ok": True}

            grounder = ShadowGrounder()
            grounder.push_snapshot(
                [
                    SoMElement(
                        som_id=10,
                        x=100,
                        y=50,
                        bbox={"left": 80, "top": 40, "width": 40, "height": 20},
                        role="button",
                        label="Next",
                    )
                ]
            )

            actuator = BatchActuator(
                grounder=grounder,
                injector=_fake_inject,
                epoch_ctrl=EpochController(),
                dry_run=False,
                default_dpi_scale=1.5,
                offset_x=1920,
                offset_y=-120,
            )

            assert is_headless_cli_op("web_fetch https://example.com") is True
            assert is_headless_cli_op("click_id:10") is False

            res = await actuator.ui_act(["click_id:10", "web_fetch https://example.com"])
            assert res["status"] == "ok"
            assert res["scheduling"] == "SILENT"
            assert len(injected) == 1
            assert injected[0] == {"action": "click", "x": 2070, "y": -45, "button": "left"}
            assert res["completed_ops"][1]["routed"] == "headless_cli"

            # dry_run=True guarantees zero OS input injections
            injected.clear()
            dry_res = await actuator.ui_act(["click_id:10", "fill_and_submit:10|test|true"], dry_run=True)
            assert dry_res["status"] == "ok"
            assert dry_res["dry_run"] is True
            assert injected == []
            assert len(dry_res["planned_ops"]) >= 4

        asyncio.run(_run())

    @pytest.mark.parametrize(
        "trigger_name",
        ["voice_barge_in", "manual_mouse_move", "double_esc"],
    )
    def test_epoch_aborts_mid_batch_on_barge_in_triggers(self, trigger_name: str) -> None:
        async def _run() -> None:
            epoch_ctrl = EpochController()
            injected: list[dict[str, Any]] = []

            async def _barge_after_first(payload: dict[str, Any]) -> dict[str, Any]:
                injected.append(payload)
                if len(injected) == 1:
                    if trigger_name == "voice_barge_in":
                        epoch_ctrl.on_voice_barge_in()
                    elif trigger_name == "manual_mouse_move":
                        epoch_ctrl.on_manual_mouse_move()
                    else:
                        epoch_ctrl.on_double_esc()
                return {"ok": True}

            grounder = ShadowGrounder()
            grounder.push_snapshot(
                [
                    SoMElement(som_id=1, x=10, y=10, bbox={"left": 0, "top": 0, "width": 20, "height": 20}, role="button", label="A"),
                    SoMElement(som_id=2, x=50, y=10, bbox={"left": 40, "top": 0, "width": 20, "height": 20}, role="button", label="B"),
                    SoMElement(som_id=3, x=90, y=10, bbox={"left": 80, "top": 0, "width": 20, "height": 20}, role="button", label="C"),
                ]
            )

            actuator = BatchActuator(grounder=grounder, injector=_barge_after_first, epoch_ctrl=epoch_ctrl)
            res = await actuator.ui_act(["click_id:1", "click_id:2", "click_id:3"])
            assert res["status"] == "cancelled_by_barge_in"
            assert res["reason"] == trigger_name
            assert res["aborted_at_index"] == 1
            assert len(injected) == 1

        asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Safety Gate & `action_knowledge` (`safety/guard.py` + `yoo_brain/memory.py`)
# ---------------------------------------------------------------------------


class TestSafetyAndActionKnowledge:
    def test_tier1_blocks_password_excluded_destructive_and_memory_under_5ms(self) -> None:
        ms = memory_mod.memory_store
        v0 = ms.knowledge_version
        ms.upsert_action_knowledge(
            kind="forbidden",
            pattern="export_secrets",
            app_name="terminal",
            target_label="Export Secrets",
            action_op="click_id",
            reason="Blocked by contrastive memory.",
            confidence=0.95,
        )
        assert ms.knowledge_version > v0

        guard = TwoTierSafetyGuard(memory_store=ms, excluded_apps=["1password", "keepassxc"])

        # Password flags
        for kwargs in (
            {"is_password": True},
            {"role": "ROLE_PASSWORD_TEXT"},
            {"role": "IsPassword"},
        ):
            v = guard.check_tier1(op="type", target="Password", **kwargs)
            assert v.allowed is False
            assert v.latency_ms < 5.0

        # Excluded apps
        v_excl = guard.check_tier1(op="click_id", target="Copy", app_name="1Password")
        assert v_excl.allowed is False
        assert v_excl.matched_rule == "excluded_app:1password"
        assert v_excl.latency_ms < 5.0

        # Destructive semantic verbs
        for text in ("delete account", "rm -rf /tmp/foo", "pay now", "drop table users"):
            v_sem = guard.check_tier1(op="click_id", target=text)
            assert v_sem.allowed is False, f"Expected block for {text!r}"
            assert v_sem.escalate_tier2 is True
            assert v_sem.latency_ms < 5.0

        # SQLite action_knowledge forbidden entry
        v_mem = guard.check_tier1(op="click_id", target="Export Secrets", app_name="terminal", text="export_secrets")
        assert v_mem.allowed is False
        assert v_mem.matched_rule is not None and v_mem.matched_rule.startswith("action_knowledge:")
        assert v_mem.latency_ms < 5.0

    def test_tier2_notch_escalation_no_emoji_and_resolve(self) -> None:
        async def _run() -> None:
            emitted: list[dict[str, Any]] = []

            async def _on_event(payload: dict[str, Any]) -> None:
                emitted.append(payload)

            guard = TwoTierSafetyGuard(memory_store=memory_mod.memory_store, event_callback=_on_event)
            verdict = guard.check_tier1(op="click_id", target="Delete Project")
            assert verdict.allowed is False and verdict.escalate_tier2 is True

            task = asyncio.create_task(
                guard.escalate_tier2(verdict=verdict, op="click_id", target="Delete Project", window_title="GitHub")
            )
            await asyncio.sleep(0.02)
            assert len(emitted) == 1
            ev = emitted[0]
            assert ev["event"] == "tier2_safety_confirm"
            assert not _contains_emoji(json.dumps(ev))

            assert guard.resolve_confirmation(ev["id"], approved=True, source="notch_ui") is True
            outcome = await task
            assert outcome["approved"] is True
            assert outcome["source"] == "notch_ui"

        asyncio.run(_run())

    def test_action_knowledge_fts5_redaction_and_incremental_refresh(self) -> None:
        ms = memory_mod.memory_store
        guard = TwoTierSafetyGuard(memory_store=ms)

        ms.upsert_action_knowledge(
            kind="playbook",
            pattern="open settings panel",
            app_name="vscode",
            target_label="Settings",
            action_op="hotkey ctrl+,",
            reason="Fast settings shortcut with API_KEY=supersecretvalue123456",
            confidence=0.92,
        )
        hits = ms.search_action_knowledge("settings")
        assert len(hits) >= 1
        assert "supersecretvalue123456" not in json.dumps(hits)

        # Adding a new forbidden entry incrementally refreshes guard index
        ms.upsert_action_knowledge(
            kind="forbidden",
            pattern="nuke_prod_db",
            reason="Never nuke production database",
            confidence=0.99,
        )
        v = guard.check_tier1(op="shell", target="nuke_prod_db")
        assert v.allowed is False
        assert v.matched_rule is not None and v.matched_rule.startswith("action_knowledge:")


# ---------------------------------------------------------------------------
# 5. Offline Ollama Fallback (`local/`) & Telemetry (`yoo_brain/telemetry.py`)
# ---------------------------------------------------------------------------


class TestOfflineOllamaAndTelemetry:
    def test_diff_ui_snapshots_minimal_delta_and_empty_unchanged(self) -> None:
        prev = {
            "elements": [
                {"id": 1, "role": "button", "label": "Save"},
                {"id": 2, "role": "spinner", "label": ""},
            ]
        }
        same = {
            "elements": [
                {"id": 1, "role": "button", "label": "Save"},
                {"id": 2, "role": "spinner", "label": ""},
            ]
        }
        curr = {
            "elements": [
                {"id": 1, "role": "button", "label": "Saved"},
                {"id": 3, "role": "text", "label": "Ready"},
            ]
        }
        assert diff_ui_snapshots(prev, same) == ""
        delta = diff_ui_snapshots(prev, curr)
        assert '~ [1] Button "Save" -> "Saved"' in delta
        assert "- [2] Spinner" in delta
        assert '+ [3] Text "Ready"' in delta

    def test_diff_ui_snapshots_uses_som_snapshot_som_id(self) -> None:
        """Integration check: ShadowGrounder SoMSnapshot uses `som_id` rather than `id`."""
        prev = SoMSnapshot(
            frame_id=1,
            timestamp_ms=1,
            elements=(
                SoMElement(som_id=10, x=1, y=1, bbox={"left": 0, "top": 0, "width": 10, "height": 10}, role="button", label="First"),
                SoMElement(som_id=20, x=2, y=2, bbox={"left": 0, "top": 0, "width": 10, "height": 10}, role="button", label="Second"),
            ),
        )
        curr = SoMSnapshot(
            frame_id=2,
            timestamp_ms=2,
            elements=(
                SoMElement(som_id=20, x=2, y=2, bbox={"left": 0, "top": 0, "width": 10, "height": 10}, role="button", label="Second"),
            ),
        )
        delta = diff_ui_snapshots(prev, curr)
        assert delta == '- [10] Button "First"', f"Expected single removal by som_id, got:\n{delta}"

    def test_keyframe_scheduler_strictly_150ms_after_settle(self) -> None:
        assert DEFAULT_KEYFRAME_DELAY_MS == 150.0
        assert should_send_keyframe(None, 1.0) is False
        assert should_send_keyframe(1.0, 1.149) is False
        assert should_send_keyframe(1.0, 1.150) is True

        sched = KeyframeScheduler(delay_ms=150.0)
        sched.mark_settled(2.0)
        assert sched.consume_if_due(2.14) is False
        assert sched.consume_if_due(2.15) is True
        # Single-shot: must not re-fire
        assert sched.consume_if_due(2.50) is False

    def test_reflex_router_deterministic_under_20ms_and_playbook(self) -> None:
        ms = memory_mod.memory_store
        ms.upsert_action_knowledge(
            kind="playbook",
            pattern="open command palette",
            action_op="hotkey ctrl+shift+p",
            target_label="command_palette",
            confidence=0.95,
        )
        router = ReflexRouter(memory_store=ms, min_confidence=0.8)

        for cmd in ("scroll down", "switch workspace 2", "mute", "close tab", "volume up"):
            m = router.route(cmd)
            assert m is not None, f"ReflexRouter missed {cmd!r}"
            assert m.latency_ms < 20.0
            assert m.source == "builtin_regex"

        pb = router.route("open command palette")
        assert pb is not None
        assert pb.source == "action_knowledge"
        assert pb.ops == ["hotkey ctrl+shift+p"]
        assert pb.latency_ms < 20.0

    def test_local_ollama_keep_alive_and_keyframe_gating(self) -> None:
        async def _run() -> None:
            calls: list[dict[str, Any]] = []

            async def _fake_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
                calls.append(payload)
                return {"response": '{"ops": ["click_id:1"]}'}

            client = LocalOllamaClient(model="qwen3.5:9b", keep_alive=-1, transport_fn=_fake_post)

            # Reflex bypasses HTTP Ollama
            reflex_res = await client.infer("scroll down")
            assert reflex_res.source == "reflex"
            assert calls == []

            # Non-keyframe request omits image
            prev = {"elements": [{"id": 1, "role": "button", "label": "Go"}]}
            curr = {"elements": [{"id": 1, "role": "button", "label": "Go Now"}]}
            r1 = await client.infer(
                "click go now",
                prev_snapshot=prev,
                curr_snapshot=curr,
                image_b64="ZmFrZQ==",
                last_actuation_settle_ts=10.0,
                now_ts=10.05,
            )
            assert r1.source == "ollama"
            assert r1.sent_keyframe is False
            assert calls[0]["keep_alive"] == -1
            assert "images" not in calls[0]

            # Post-settle (>= 150ms) attaches image
            r2 = await client.infer(
                "verify state",
                prev_snapshot=prev,
                curr_snapshot=curr,
                image_b64="ZmFrZQ==",
                last_actuation_settle_ts=10.0,
                now_ts=10.20,
            )
            assert r2.sent_keyframe is True
            assert calls[1]["keep_alive"] == -1
            assert calls[1]["images"] == ["ZmFrZQ=="]

        asyncio.run(_run())

    def test_telemetry_rolling_stats_accuracy(self) -> None:
        telemetry.reset()
        for stage in telemetry.STANDARD_STAGES:
            for val in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
                telemetry.record_stage(stage, val)

        stats = telemetry.get_rolling_stats()
        for stage in telemetry.STANDARD_STAGES:
            assert stage in stats
            assert stats[stage]["count"] == 10.0
            assert stats[stage]["p50_ms"] == 5.5
            assert stats[stage]["p95_ms"] == 9.55
            assert stats[stage]["max_ms"] == 10.0


# ---------------------------------------------------------------------------
# 6. End-to-End Integration Smoke
# ---------------------------------------------------------------------------


class TestEndToEndPipeline:
    def test_grounder_to_batch_actuator_with_safety_epoch_and_telemetry(self) -> None:
        async def _run() -> None:
            telemetry.reset()
            injected: list[dict[str, Any]] = []

            async def _fake_inject(payload: dict[str, Any]) -> dict[str, Any]:
                injected.append(payload)
                return {"ok": True}

            grounder = ShadowGrounder(
                a11y_fn=lambda app, title: [
                    SoMElement(
                        som_id=1,
                        x=120,
                        y=80,
                        bbox={"left": 100, "top": 60, "width": 40, "height": 40},
                        role="button",
                        label="Save Draft",
                    ),
                    SoMElement(
                        som_id=2,
                        x=240,
                        y=80,
                        bbox={"left": 210, "top": 60, "width": 60, "height": 40},
                        role="button",
                        label="Delete Account",
                    ),
                ]
            )
            frame = np.full((180, 320, 3), 30, dtype=np.uint8)
            grounder.process_frame(frame, app_name="notes", window_title="Draft")

            guard = TwoTierSafetyGuard(memory_store=memory_mod.memory_store)
            epoch_ctrl = EpochController()
            actuator = BatchActuator(
                grounder=grounder,
                injector=_fake_inject,
                safety_guard=guard,
                epoch_ctrl=epoch_ctrl,
                dry_run=False,
            )

            # Safe action succeeds
            ok_res = await actuator.ui_act(["click_id:1"])
            assert ok_res["status"] == "ok"
            assert len(injected) == 1

            # High-stakes target label ("Delete Account") MUST be blocked by Tier 1 safety gate
            blocked_res = await actuator.ui_act(["click_id:2"])
            assert blocked_res["status"] == "blocked_by_safety", (
                f"Expected Delete Account to be blocked by Tier 1 guard, got: {blocked_res}"
            )
            assert len(injected) == 1

            stats = telemetry.get_rolling_stats()
            for required_stage in (
                "capture_diff_ms",
                "ground_lookup_ms",
                "tier1_guard_ms",
                "actuate_ms",
                "e2e_turn_ms",
            ):
                assert required_stage in stats, f"Missing telemetry stage {required_stage}"

        asyncio.run(_run())
