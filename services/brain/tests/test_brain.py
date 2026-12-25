"""Unit and integration tests for Yoo Freefall Brain, Safety Gate, LineParser, ScreenStream, and MCP."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from yoo_brain.actuation import execute_gui_action
from yoo_brain.config import ConfigManager, ConfigUpdateRequest, mask_api_key
from yoo_brain.line_parser import StreamingLineParser, parse_command_line
from yoo_brain.mcp_server import mcp_app
from yoo_brain.perception import match_element_from_observation
from yoo_brain.safety import classify_action_risk, safety_controller
from yoo_brain.screen import MonitorInfo, compute_thumbnail_mad, norm_to_physical
from yoo_brain.server import app
from yoo_brain.ui_tars import parse_ui_tars_action
from yoo_brain.wake_word import detect_wake_word_in_transcript


def test_mask_api_key() -> None:
    assert mask_api_key("") == ""
    assert mask_api_key("short") == "*****"
    assert mask_api_key("AIzaSyTestKey1234567890") == "AIzaSy...7890"


def test_config_manager_persistence_and_hot_reload(tmp_path: Path) -> None:
    env_file = tmp_path / ".yoo" / ".env"
    mgr = ConfigManager(env_path=env_file, use_keyring=False)
    assert not mgr.to_public().has_api_key
    assert mgr.settings.execution_mode == "dry_run"

    updated = mgr.update(
        ConfigUpdateRequest(
            gemini_api_key="AIzaSyDummyKey00009999",
            execution_mode="guide",
            private_mode=True,
            voice_name="Kore",
            excluded_apps=["1password", "bank"],
        )
    )
    assert updated.has_api_key is True
    assert updated.masked_api_key == "AIzaSy...9999"
    assert updated.execution_mode == "guide"
    assert updated.private_mode is True
    assert updated.voice_name == "Kore"
    assert updated.excluded_apps == ["1password", "bank"]
    assert mgr.get_client() is not None

    reloaded = ConfigManager(env_path=env_file, use_keyring=False)
    assert reloaded.settings.execution_mode == "guide"
    assert reloaded.settings.private_mode is True
    assert reloaded.settings.excluded_apps == ["1password", "bank"]


def test_streaming_line_parser() -> None:
    parser = StreamingLineParser()
    assert parser.feed('click 272 85 "Submit"\nfind "Search') == [
        parse_command_line('click 272 85 "Submit"')
    ]
    cmds = parser.feed(' box"\n- type "hello world"\npress ctrl+c\nscroll 0 -300\n')
    assert [c.op for c in cmds] == ["find", "type", "press", "scroll"]
    assert cmds[0].args["target"] == "Search box"
    assert cmds[1].args["text"] == "hello world"
    assert cmds[2].args["keys"] == ["ctrl", "c"]
    assert cmds[3].args == {"dx": 0, "dy": -10}  # intentionally hard-clamped to [-10, 10] notches

    assert parser.feed("```bash\n# comment\nshell \"echo ok\"") == []
    flushed = parser.flush()
    assert len(flushed) == 1
    assert flushed[0].op == "shell"
    assert flushed[0].args["command"] == "echo ok"


def test_safety_gate_classification() -> None:
    assert classify_action_risk("shell", 'shell "rm -rf /tmp/foo"').category == "delete_file"
    assert classify_action_risk("click", 'click "Send email"', "Send email").category == "send_message"
    assert classify_action_risk("click", 'click "Pay now"', "Pay now").category == "payment"
    assert classify_action_risk("type", 'type "secret"', "password field").category == "password_entry"
    assert classify_action_risk("shell", 'shell "sudo apt update"').category == "destructive_shell"
    assert classify_action_risk("click", 'click "Search"', "Search").requires_confirmation is False


def test_norm_to_physical_and_changed_frame_mad() -> None:
    mon = MonitorInfo(left=100, top=50, width=1920, height=1080, scale_factor=1.0)
    cx, cy, bbox = norm_to_physical([500, 500, 600, 600], mon)
    assert bbox == {"left": 1060, "top": 590, "width": 192, "height": 108}
    assert (cx, cy) == (1156, 644)

    img_a = Image.new("L", (64, 36), color=40)
    img_b = Image.new("L", (64, 36), color=40)
    img_c = Image.new("L", (64, 36), color=180)
    assert compute_thumbnail_mad(None, img_a) == 255.0
    assert compute_thumbnail_mad(img_a, img_b) == 0.0
    assert compute_thumbnail_mad(img_a, img_c) == 140.0


def test_fastapi_endpoints_and_demo_command() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    assert set(cfg.json()["available_execution_modes"]) == {"dry_run", "background", "drive", "guide"}

    orig_mode = cfg.json()["execution_mode"]
    orig_provider = cfg.json()["provider_mode"]

    try:
        switched = client.post("/api/mode", json={"execution_mode": "dry_run", "provider_mode": "demo"})
        assert switched.status_code == 200
        assert switched.json()["provider_mode"] == "demo"

        cmd_res = client.post("/api/command", json={"instruction": "Open Settings"})
        assert cmd_res.status_code == 200
        assert cmd_res.json()["ok"] is True
        assert cmd_res.json()["mode"] == "dry_run"
        assert cmd_res.json()["demo"] is True

        demo_res = client.post("/api/demo-reticle")
        assert demo_res.status_code == 200
        assert demo_res.json()["ok"] is True

        kill_res = client.post("/api/kill-switch")
        assert kill_res.status_code == 200
        assert kill_res.json()["ok"] is True
    finally:
        safety_controller.reset()
        client.post("/api/mode", json={"execution_mode": orig_mode, "provider_mode": orig_provider})


def test_mcp_tools_registered() -> None:
    tool_names = {t.name for t in mcp_app._tool_manager.list_tools()}
    assert {
        "yoo_find",
        "yoo_act",
        "yoo_screenshot",
        "yoo_set_mode",
        "yoo_locate_and_click",
        "yoo_observe_screen",
        "yoo_execute_gui_action",
    }.issubset(tool_names)


def test_wake_word_transcript_matching() -> None:
    matched, conf, trailing = detect_wake_word_in_transcript("Yoo open terminal", sensitivity=0.55)
    assert matched is True
    assert conf >= 0.9
    assert trailing == "open terminal"

    matched2, _, trailing2 = detect_wake_word_in_transcript("Hey Yoo, check my downloads", sensitivity=0.55)
    assert matched2 is True
    assert trailing2 == "check my downloads"

    matched3, _, _ = detect_wake_word_in_transcript("Hello world", sensitivity=0.55)
    assert matched3 is False

    matched4, _, trailing4 = detect_wake_word_in_transcript("you open settings", sensitivity=0.3)
    assert matched4 is True
    assert trailing4 == "open settings"


def test_wake_word_config_and_private_pause(tmp_path: Path) -> None:
    env_file = tmp_path / ".yoo" / ".env"
    mgr = ConfigManager(env_path=env_file, use_keyring=False)
    updated = mgr.update(
        ConfigUpdateRequest(
            planner_model="gemini-4-hydrogen",
            wake_word_enabled=False,
            wake_word_sensitivity=0.7,
            auto_sleep_seconds=20,
            hover_delay_ms=250,
        )
    )
    assert updated.planner_model == "gemini-4-hydrogen"
    assert updated.wake_word_enabled is False
    assert updated.wake_word_sensitivity == 0.7
    assert updated.auto_sleep_seconds == 20
    assert updated.hover_delay_ms == 250
    assert "gemini-4-hydrogen" in updated.available_planner_models

    client = TestClient(app)
    ww_status = client.get("/api/wake-word/status")
    assert ww_status.status_code == 200
    assert "backend" in ww_status.json()

    trig = client.post("/api/wake-word/trigger", json={"trailing_text": "open calculator"})
    assert trig.status_code == 200
    assert trig.json()["trailing_text"] == "open calculator"

    orig_private = client.get("/api/config").json()["private_mode"]
    try:
        client.post("/api/mode", json={"private_mode": True})
        prev = client.get("/api/screen/preview")
        assert prev.status_code == 200
        assert prev.json()["paused"] is True
        assert prev.json()["private_mode"] is True
    finally:
        client.post("/api/mode", json={"private_mode": orig_private})


def test_ui_tars_action_parser() -> None:
    click_act = parse_ui_tars_action(
        "Thought: Click Submit\nAction: click(start_box='(500,250)')",
        screen_width=1920,
        screen_height=1080,
    )
    assert click_act["ok"] is True
    assert click_act["action"] == "click"
    assert click_act["x"] == 960
    assert click_act["y"] == 270

    drag_act = parse_ui_tars_action(
        "Action: drag(start_box='(100,100)', end_box='(900,500)')",
        screen_width=1000,
        screen_height=1000,
    )
    assert drag_act["ok"] is True
    assert drag_act["action"] == "drag"
    assert (drag_act["x"], drag_act["y"], drag_act["end_x"], drag_act["end_y"]) == (100, 100, 900, 500)

    type_act = parse_ui_tars_action("Action: type(content='hello world')")
    assert type_act["ok"] is True
    assert type_act["action"] == "type_text"
    assert type_act["text"] == "hello world"

    hk_act = parse_ui_tars_action("Action: hotkey(key='ctrl c')")
    assert hk_act["ok"] is True
    assert hk_act["keys"] == ["ctrl", "c"]

    scr_act = parse_ui_tars_action("Action: scroll(start_box='(500,500)', direction='down')")
    assert scr_act["ok"] is True
    assert scr_act["dy"] < 0


def test_match_element_from_observation() -> None:
    obs = {
        "elements": [
            {"id": 1, "type": "icon", "label": "Settings gear", "confidence": 0.9, "center": {"x": 50, "y": 50}},
            {"id": 2, "type": "text", "label": "Save Changes", "confidence": 0.95, "center": {"x": 300, "y": 400}},
        ]
    }
    by_id = match_element_from_observation("#2", obs)
    assert by_id is not None and by_id["label"] == "Save Changes"

    by_text = match_element_from_observation("settings", obs)
    assert by_text is not None and by_text["id"] == 1

    assert match_element_from_observation("nonexistent", obs) is None


def test_execute_gui_action_dry_run_and_api() -> None:
    import asyncio

    safety_controller.reset()
    res = asyncio.run(execute_gui_action({"action": "move", "x": 120, "y": 140, "dry_run": True}))
    assert res["ok"] is True
    assert res["dry_run"] is True

    client = TestClient(app)
    api_res = client.post("/api/gui-action", json={"action": "move", "x": 120, "y": 140, "dry_run": True})
    assert api_res.status_code == 200
    assert api_res.json()["ok"] is True
    assert api_res.json()["dry_run"] is True


def test_segment_cursor_tracking_and_hotkey_text_normalization() -> None:
    import asyncio

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        safety_controller.reset()
        safety_controller.record_pointer(100, 100)
        safety_controller.set_drive_cursor_expectation(True, (1800, 100))

        # Smooth-move intermediate points along line (100,100) -> (1800,100) must NOT trigger takeover
        for ix, iy in ((350, 100), (950, 103), (1500, 98)):
            safety_controller.check_mouse_movement(ix, iy, loop)
        await asyncio.sleep(0.02)
        assert safety_controller.human_takeover is False

        # Genuine human deviation (>55px off path) MUST trigger takeover
        safety_controller.check_mouse_movement(950, 320, loop)
        await asyncio.sleep(0.02)
        assert safety_controller.human_takeover is True

        safety_controller.clear_human_takeover()
        assert safety_controller.human_takeover is False
        safety_controller.set_drive_cursor_expectation(False, None)

        hk_res = await execute_gui_action({"action": "hotkey", "text": "ctrl+c", "dry_run": True})
        assert hk_res["ok"] is True

    asyncio.run(_run())


def test_non_monitor_mic_selection() -> None:
    from yoo_brain.wake_word import WakeWordService

    class _FakeSD:
        @staticmethod
        def query_devices():
            return [
                {"name": "Monitor of Built-in Audio Analog Stereo", "max_input_channels": 2},
                {"name": "Loopback PCM", "max_input_channels": 2},
                {"name": "Built-in Audio Analog Stereo", "max_input_channels": 2},
                {"name": "Yoo Microphone (Echo-Cancelled)", "max_input_channels": 1},
            ]

    assert WakeWordService._select_non_monitor_sd_device(_FakeSD()) == 3


def test_drag_copy_paste_scroll_parser_and_waypoints() -> None:
    import asyncio

    c1 = parse_command_line("scroll down 4")
    assert c1 is not None and c1.op == "scroll" and c1.args["dy"] == -4

    c2 = parse_command_line("scroll 960 540 up 3")
    assert c2 is not None and c2.op == "scroll" and c2.args == {"x": 960, "y": 540, "dx": 0, "dy": 3}

    c3 = parse_command_line("drag 100 200 400 500")
    assert c3 is not None and c3.op == "drag" and c3.args == {"x": 100, "y": 200, "end_x": 400, "end_y": 500}

    c4 = parse_command_line('drag "#12" "#45"')
    assert c4 is not None and c4.op == "drag" and c4.args == {"start_target": "#12", "end_target": "#45"}

    c5 = parse_command_line("copy_text 120 300 680 390")
    assert c5 is not None and c5.op == "copy_text" and c5.args == {"x": 120, "y": 300, "end_x": 680, "end_y": 390}

    c6 = parse_command_line('paste_at "#22"')
    assert c6 is not None and c6.op == "paste_at" and c6.args == {"target": "#22"}

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        safety_controller.reset()
        safety_controller.set_drive_cursor_expectation(
            True,
            (800, 300),
            start_pos=(100, 100),
            waypoints=[(100, 100), (400, 300), (800, 300)],
        )
        for px, py in ((250, 200), (400, 300), (600, 300)):
            safety_controller.check_mouse_movement(px, py, loop)
        await asyncio.sleep(0.02)
        assert safety_controller.human_takeover is False

        safety_controller.check_mouse_movement(600, 500, loop)
        await asyncio.sleep(0.02)
        assert safety_controller.human_takeover is True
        safety_controller.set_drive_cursor_expectation(False, None)
        safety_controller.reset()

        scr = await execute_gui_action({"action": "scroll", "dx": 0, "dy": -3, "dry_run": True})
        assert scr["ok"] is True

    asyncio.run(_run())


def test_local_box_to_global_offsets_and_dpi_scaling() -> None:
    from yoo_brain.dpi import CaptureRect, local_box_to_global

    # Positive secondary display offset
    rect_pos = CaptureRect(
        target_id="display:1",
        kind="display",
        label="Display 1",
        left=1920,
        top=0,
        width=1920,
        height=1080,
        scale_x=1.0,
        scale_y=1.0,
    )
    gx, gy, bbox = local_box_to_global([100, 200, 300, 400], rect_pos)
    assert (gx, gy) == (2120, 300)
    assert bbox == {"left": 2020, "top": 200, "width": 200, "height": 200}

    # Negative display offset (left/above primary monitor)
    rect_neg = CaptureRect(
        target_id="display:2",
        kind="display",
        label="Display 2",
        left=-1920,
        top=-1080,
        width=1920,
        height=1080,
        scale_x=1.0,
        scale_y=1.0,
    )
    gx2, gy2, bbox2 = local_box_to_global([20, 40, 120, 140], rect_neg)
    assert (gx2, gy2) == (-1850, -990)
    assert bbox2 == {"left": -1900, "top": -1040, "width": 100, "height": 100}

    # HiDPI / downscale factor (scale_x=1.5, scale_y=1.5)
    rect_scaled = CaptureRect(
        target_id="display:3",
        kind="display",
        label="Display 3",
        left=-1280,
        top=0,
        width=1280,
        height=720,
        scale_x=1.5,
        scale_y=1.5,
    )
    gx3, gy3, bbox3 = local_box_to_global([150, 300, 450, 600], rect_scaled)
    assert (gx3, gy3) == (-1080, 300)
    assert bbox3 == {"left": -1180, "top": 200, "width": 200, "height": 200}


def test_targets_api_and_selection() -> None:
    client = TestClient(app)
    res = client.get("/api/targets")
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    displays = data["displays"]
    assert len(displays) >= 1
    # Never expose the combined 3840x1080 multi-monitor virtual desktop
    assert all(d["width"] != 3840 for d in displays)

    orig_target = data["selected_target_id"]
    try:
        sel = client.post("/api/targets/select", json={"target_id": displays[0]["id"]})
        assert sel.status_code == 200
        sel_data = sel.json()
        assert sel_data["ok"] is True
        assert sel_data["active_rect"]["target_id"] == displays[0]["id"]

        bad = client.post("/api/targets/select", json={"target_id": "display:9999"})
        assert bad.status_code == 400
    finally:
        client.post("/api/targets/select", json={"target_id": orig_target})


def test_locate_element_by_som_id_negative_offset() -> None:
    import asyncio
    import time

    from yoo_brain import perception
    from yoo_brain.dpi import CaptureRect, local_box_to_global
    from yoo_brain.grounding import locate_element_by_som_id

    rect = CaptureRect(
        target_id="display:2",
        kind="display",
        label="Display 2",
        left=-1920,
        top=-1080,
        width=1920,
        height=1080,
        scale_x=1.0,
        scale_y=1.0,
    )
    gx, gy, gbbox = local_box_to_global([100, 200, 300, 400], rect)
    el = {
        "id": 0,
        "type": "button",
        "label": "Submit",
        "ocr_text": "Submit",
        "icon_description": "",
        "confidence": 0.96,
        "bbox_xyxy": [100, 200, 300, 400],
        "bbox": gbbox,
        "center": {"x": gx, "y": gy},
    }

    old_obs = perception._LAST_OBSERVATION
    old_ts = perception._LAST_OBSERVED_AT
    try:
        perception._LAST_OBSERVATION = {
            "ok": True,
            "width": 1920,
            "height": 1080,
            "capture_rect": rect.to_dict(),
            "elements": [el],
            "elements_map": {"0": el},
        }
        perception._LAST_OBSERVED_AT = time.monotonic()

        target = asyncio.run(locate_element_by_som_id("#0", use_cached_obs=True))
        assert target.found is True
        assert target.element_id == 0
        assert (target.x, target.y) == (-1720, -780)
        assert target.capture_rect is not None
        assert target.capture_rect["left"] == -1920
    finally:
        perception._LAST_OBSERVATION = old_obs
        perception._LAST_OBSERVED_AT = old_ts


def test_calibration_api_zero_drift(monkeypatch) -> None:
    from yoo_brain import server

    async def _fake_exec(payload):
        tx = int(payload["x"])
        ty = int(payload["y"])
        return {"ok": True, "action": "move", "dry_run": True, "cursor_after": [tx, ty]}

    async def _fake_pos():
        return {"ok": True, "x": 100, "y": 100}

    monkeypatch.setattr(server, "execute_gui_action", _fake_exec)
    monkeypatch.setattr(server, "get_cursor_position", _fake_pos)

    client = TestClient(app)
    res = client.post("/api/calibration/test")
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert len(data["points"]) == 5
    assert data["zero_drift"] is True
    assert data["max_drift_px"] == 0


def test_done_command_and_inference_diff_verification() -> None:
    import asyncio
    from io import BytesIO

    from yoo_brain.config import config_manager
    from yoo_brain.screen import ScreenFrame
    from yoo_brain.verifier import compute_inference_diff, verify_action_with_inference

    done_cmd = parse_command_line('done "Finished task"')
    assert done_cmd is not None and done_cmd.op == "done" and done_cmd.args["summary"] == "Finished task"
    done_bare = parse_command_line("done")
    assert done_bare is not None and done_bare.op == "done"

    def _make_frame(win: str, shade: int) -> ScreenFrame:
        buf = BytesIO()
        Image.new("RGB", (64, 36), color=(shade, shade, shade)).save(buf, format="JPEG")
        return ScreenFrame(
            jpeg_bytes=buf.getvalue(),
            width=1920,
            height=1080,
            scaled_width=1920,
            scaled_height=1080,
            monitor=MonitorInfo(0, 0, 1920, 1080, 1.0),
            timestamp_ms=1000,
            changed=shade != 40,
            mad_score=0.0,
            redacted_count=0,
            active_window=win,
        )

    obs_before = {
        "active_window": "YouTube - Brave",
        "element_count": 2,
        "elements": [
            {"id": 0, "type": "button", "label": "Search", "ocr_text": "Search", "center": {"x": 500, "y": 80}},
            {"id": 1, "type": "icon", "label": "First video thumbnail", "ocr_text": "", "icon_description": "First video", "center": {"x": 320, "y": 340}},
        ],
        "elements_map": {
            "0": {"id": 0, "type": "button", "label": "Search", "center": {"x": 500, "y": 80}},
            "1": {"id": 1, "type": "icon", "label": "First video thumbnail", "center": {"x": 320, "y": 340}},
        },
    }
    obs_after_same = dict(obs_before)
    obs_after_changed = {
        "active_window": "Lo-fi Mix - YouTube - Brave",
        "element_count": 2,
        "elements": [
            {"id": 0, "type": "button", "label": "Pause", "ocr_text": "Pause", "center": {"x": 200, "y": 600}},
            {"id": 1, "type": "button", "label": "Subscribe", "ocr_text": "Subscribe", "center": {"x": 880, "y": 720}},
        ],
        "elements_map": {},
    }

    f_before = _make_frame("YouTube - Brave", 40)
    f_after_same = _make_frame("YouTube - Brave", 40)
    f_after_changed = _make_frame("Lo-fi Mix - YouTube - Brave", 150)

    diff_same = compute_inference_diff(f_before, obs_before, f_after_same, obs_after_same, target_label="First video", element_id=1)
    assert diff_same["window_changed"] is False
    assert diff_same["elements_changed"] is False
    assert diff_same["mad_score"] == 0.0

    diff_changed = compute_inference_diff(f_before, obs_before, f_after_changed, obs_after_changed, target_label="First video", element_id=1)
    assert diff_changed["window_changed"] is True
    assert diff_changed["elements_changed"] is True
    assert diff_changed["added_count"] == 2
    assert diff_changed["removed_count"] == 2

    orig_provider = config_manager.settings.provider_mode
    try:
        config_manager.update(ConfigUpdateRequest(provider_mode="demo"))

        ver_fail = asyncio.run(
            verify_action_with_inference(
                instruction="Play first video",
                action_desc='click "#1"',
                op="click",
                mode="drive",
                action_result={"ok": True},
                before_frame=f_before,
                before_obs=obs_before,
                after_frame=f_after_same,
                after_obs=obs_after_same,
                target_label="First video thumbnail",
                element_id=1,
            )
        )
        assert ver_fail.verified is False
        assert ver_fail.should_retry is True
        assert ver_fail.before_summary["target_considered"]["element_id"] == 1
        assert bool(ver_fail.correction_hint) is True

        ver_ok = asyncio.run(
            verify_action_with_inference(
                instruction="Play first video",
                action_desc='click "#1"',
                op="click",
                mode="drive",
                action_result={"ok": True},
                before_frame=f_before,
                before_obs=obs_before,
                after_frame=f_after_changed,
                after_obs=obs_after_changed,
                target_label="First video thumbnail",
                element_id=1,
            )
        )
        assert ver_ok.verified is True
        assert ver_ok.page_changed is True
        assert ver_ok.after_summary["active_window"] == "Lo-fi Mix - YouTube - Brave"
    finally:
        config_manager.update(ConfigUpdateRequest(provider_mode=orig_provider))


def test_engine_feedback_loop_retries_and_replans_on_after_inference() -> None:
    import asyncio
    from io import BytesIO

    from yoo_brain.engine import FreefallEngine
    from yoo_brain.screen import ScreenFrame

    def _frame(win: str, shade: int) -> ScreenFrame:
        buf = BytesIO()
        Image.new("RGB", (64, 36), color=(shade, shade, shade)).save(buf, format="JPEG")
        return ScreenFrame(
            jpeg_bytes=buf.getvalue(),
            width=1920,
            height=1080,
            scaled_width=1920,
            scaled_height=1080,
            monitor=MonitorInfo(0, 0, 1920, 1080, 1.0),
            timestamp_ms=1000,
            changed=shade != 30,
            mad_score=0.0,
            redacted_count=0,
            active_window=win,
        )

    f1 = _frame("Feed", 30)
    f2 = _frame("Feed", 30)
    f3 = _frame("Player", 170)

    obs1 = {"ok": True, "active_window": "Feed", "element_count": 1, "elements": [{"id": 0, "type": "button", "label": "Video", "center": {"x": 100, "y": 100}}], "elements_map": {}}
    obs2 = {"ok": True, "active_window": "Feed", "element_count": 1, "elements": [{"id": 0, "type": "button", "label": "Video", "center": {"x": 100, "y": 100}}], "elements_map": {}}
    obs3 = {"ok": True, "active_window": "Player", "element_count": 1, "elements": [{"id": 0, "type": "button", "label": "Pause", "center": {"x": 200, "y": 200}}], "elements_map": {}}

    eng = FreefallEngine()
    capture_seq = [(f1, obs1), (f2, obs2), (f3, obs3)]
    planner_histories: list[Any] = []
    exec_cmds: list[str] = []

    async def fake_capture(*, mode: str, include_omni: bool = True, emit_preview: bool = True):
        return capture_seq.pop(0) if capture_seq else (f3, obs3)

    async def fake_decide(instruction: str, frame: Any):
        return {"should_act": True, "needs_screen": True, "summary": "Test loop"}

    async def fake_stream(instruction, mode, frame, dropped, include_screen=True, observation=None, step_history=None, **_kwargs):
        planner_histories.append((observation.get("active_window") if observation else None, list(step_history or [])))
        if not step_history:
            # First pass emits stale multi-step batch; step 1 will fail check so step 2 MUST be discarded
            yield 'click "#0"\nclick "#99"\n'
        else:
            # Second pass sees failure feedback + correction_hint + updated screen inference
            yield 'click 120 120 "Video"\ndone "Played video"\n'

    async def fake_exec(cmd, mode, frame=None, skip_post_verify=False):
        exec_cmds.append(cmd.raw)
        return {"ok": True}

    eng._capture_page_inference = fake_capture  # type: ignore[method-assign]
    eng.decide = fake_decide  # type: ignore[method-assign]
    eng._stream_planner_chunks = fake_stream  # type: ignore[method-assign]
    eng.execute_command = fake_exec  # type: ignore[method-assign]

    from yoo_brain.config import config_manager

    orig_provider = config_manager.settings.provider_mode
    try:
        config_manager.update(ConfigUpdateRequest(provider_mode="demo"))
        res = asyncio.run(eng.run_task("Open the first video", mode_override="drive"))
        assert res["ok"] is True
        assert res["verified"] is True
        # Stale "#99" was invalidated and NEVER executed after step 1 failed verification
        assert exec_cmds == ['click "#0"', 'click 120 120 "Video"', 'done "Played video"']
        assert len(planner_histories) == 2
        assert planner_histories[1][0] == "Feed"
        assert planner_histories[1][1][0]["verified"] is False
        assert res["steps"][0]["verified"] is False
        assert res["steps"][1]["verified"] is True
        assert res["steps"][1]["after_inference"]["active_window"] == "Player"
    finally:
        config_manager.update(ConfigUpdateRequest(provider_mode=orig_provider))


def test_wake_word_phonetic_and_short_utterance_trigger() -> None:
    import numpy as np
    from yoo_brain.wake_word import WakeWordService

    # Standalone phonetic "You." or "Hey you, open settings" should match at default 0.55
    matched, _, trailing = detect_wake_word_in_transcript("You.", sensitivity=0.55)
    assert matched is True
    assert trailing == ""

    matched2, _, trailing2 = detect_wake_word_in_transcript("Hey you, open settings", sensitivity=0.55)
    assert matched2 is True
    assert trailing2 == "open settings"

    # Normal conversational sentence containing "you" mid-sentence must NOT false-trigger
    matched3, _, _ = detect_wake_word_in_transcript("Can you tell me the time", sensitivity=0.55)
    assert matched3 is False

    # Short quiet speech burst (~224ms = 7 chunks at 0.36 VAD prob + 6 silence chunks) must arm trigger
    svc = WakeWordService()
    svc._vad.speech_prob = lambda _chunk: 0.36  # type: ignore[method-assign]
    speech = np.full(512, 0.02, dtype=np.float32)
    silence = np.zeros(512, dtype=np.float32)
    for _ in range(7):
        svc._process_chunk(speech)
    svc._vad.speech_prob = lambda _chunk: 0.05  # type: ignore[method-assign]
    for _ in range(6):
        svc._process_chunk(silence)
    assert svc._wake_signal.is_set() is True
