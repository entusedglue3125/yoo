"""Wave 1 Track 1B remediation tests: Rust daemon, actuation safety, DPI contract, ui_tars, batch_executor, browser_controller."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from actuation.batch_executor import BatchActuator
from actuation.epoch import EpochController
from yoo_brain.actuation import execute_gui_action, find_actuate_binary
from yoo_brain.browser_controller import LightweightBrowserController, get_controller_surfaces_status
from yoo_brain.dpi import CaptureRect, clamp_to_rect, local_box_to_global, logical_to_physical_xy
from yoo_brain.ui_tars import _scale_box_to_xy, parse_ui_tars_action


@dataclass
class _DummyClearance:
    allowed: bool
    reason: str = "test"


# ---------------------------------------------------------------------------
# 1. DPI scaling & negative-origin dual-monitor canonical physical-pixel tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scale,left,top,width,height,box,expected_x,expected_y",
    [
        (1.0, 0, 0, 1920, 1080, (100, 200, 200, 300), 150, 250),
        (1.25, 0, 0, 1920, 1080, (125, 250, 250, 375), 150, 250),
        (1.5, 0, 0, 1920, 1080, (150, 300, 300, 450), 150, 250),
        (2.0, 0, 0, 1920, 1080, (200, 400, 400, 600), 150, 250),
        # Negative-origin left monitor (-1920, 0) + primary right monitor (0, 0)
        (1.0, -1920, 0, 1920, 1080, (100, 100, 200, 200), -1770, 150),
        (1.5, -1920, 0, 1920, 1080, (300, 150, 600, 300), -1620, 150),
        (2.0, -1920, 0, 1920, 1080, (400, 200, 800, 400), -1620, 150),
        # Bounds clamping inside negative-origin monitor
        (1.0, -1920, 0, 1920, 1080, (-50, -20, -10, -5), -1920, 0),
        (1.0, -1920, 0, 1920, 1080, (5000, 5000, 5100, 5100), -1, 1079),
    ],
)
def test_local_box_to_global_scaling_and_negative_origins(
    scale: float,
    left: int,
    top: int,
    width: int,
    height: int,
    box: tuple[int, int, int, int],
    expected_x: int,
    expected_y: int,
) -> None:
    rect = CaptureRect(
        target_id="display:test",
        kind="display",
        label="Test",
        left=left,
        top=top,
        width=width,
        height=height,
        scale_x=scale,
        scale_y=scale,
        dpi_scale=scale,
    )
    gx, gy, bbox = local_box_to_global(box, rect, clamp=True)
    assert (gx, gy) == (expected_x, expected_y)
    assert left <= gx <= left + width - 1
    assert top <= gy <= top + height - 1
    assert bbox["width"] >= 1 and bbox["height"] >= 1


def test_clamp_to_rect_negative_origin() -> None:
    rect = CaptureRect("display:left", "display", "Left", left=-1920, top=-100, width=1920, height=1080)
    assert clamp_to_rect(-2000, -500, rect) == (-1920, -100)
    assert clamp_to_rect(50, 2000, rect) == (-1, 979)


def test_batch_transform_matches_dpi_contract() -> None:
    actuator = BatchActuator(default_dpi_scale=1.5, offset_x=-1920, offset_y=0)
    # Global physical coordinates pass through untouched
    assert actuator._apply_transform(-500, 300, {"is_global": True}) == (-500, 300)
    # Explicit local image scale_x/scale_y divides (matches dpi.local_box_to_global)
    assert actuator._apply_transform(300, 150, {"scale_x": 1.5, "scale_y": 1.5, "offset_x": -1920, "offset_y": 0}) == (
        -1720,
        100,
    )
    # Logical coords with dpi_scale multiply (matches dpi.logical_to_physical_xy)
    assert actuator._apply_transform(100, 200, {"dpi_scale": 1.5, "offset_x": -1920, "offset_y": 0}) == (
        logical_to_physical_xy(100, 200, dpi_scale=1.5, offset_x=-1920, offset_y=0)
    )


# ---------------------------------------------------------------------------
# 2. ui_tars integer (1, 1) vs float (1.0, 1.0) disambiguation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "box_str,expected_x,expected_y",
    [
        ("(1, 1)", 2, 1),          # integer 0..1000 space, NOT bottom-right (1919, 1079)!
        ("(0, 0)", 0, 0),          # top-left in 0..1000 space
        ("(500, 500)", 960, 540),  # center in 0..1000 space
        ("(1.0, 1.0)", 1919, 1079),  # explicit float normalized 0..1 bottom-right
        ("(0.5, 0.5)", 960, 540),    # explicit float normalized 0..1 center
        ("(0.0, 0.0)", 0, 0),        # explicit float normalized 0..1 top-left
        ("<point>1 1</point>", 2, 1),
    ],
)
def test_ui_tars_coord_disambiguation(box_str: str, expected_x: int, expected_y: int) -> None:
    coords = _scale_box_to_xy(box_str, screen_width=1920, screen_height=1080)
    assert coords == (expected_x, expected_y)


def test_parse_ui_tars_action_integer_one_one() -> None:
    res = parse_ui_tars_action("Thought: top corner\nAction: click(start_box='(1, 1)')", 1920, 1080)
    assert res["ok"] is True
    assert res["x"] == 2
    assert res["y"] == 1


# ---------------------------------------------------------------------------
# 3. execute_gui_action fails fast without SafetyClearance on non-dry-run
# ---------------------------------------------------------------------------


def test_execute_gui_action_requires_clearance_for_live() -> None:
    res_none = asyncio.run(execute_gui_action({"action": "click", "x": 10, "y": 20, "dry_run": False}))
    assert res_none["ok"] is False
    assert res_none["injected"] is False
    assert "SafetyClearance" in res_none["error"]

    res_denied = asyncio.run(
        execute_gui_action(
            {"action": "click", "x": 10, "y": 20, "dry_run": False},
            clearance=_DummyClearance(allowed=False),
        )
    )
    assert res_denied["ok"] is False
    assert res_denied["injected"] is False
    assert "SafetyClearance" in res_denied["error"]


def test_execute_gui_action_dry_run_allowed_without_clearance() -> None:
    res = asyncio.run(execute_gui_action({"action": "click", "x": 10, "y": 20, "dry_run": True}))
    assert res["ok"] is True
    assert res["dry_run"] is True
    assert res["injected"] is False


# ---------------------------------------------------------------------------
# 4. batch_executor fill_and_submit partial completed_ops & drag distinct IDs
# ---------------------------------------------------------------------------


class _DummyGrounder:
    def __init__(self, items: dict[Any, dict[str, Any]]) -> None:
        self._items = items
        self.queries: list[Any] = []

    def lookup(self, query: Any) -> dict[str, Any] | None:
        self.queries.append(query)
        return self._items.get(query)


def test_fill_and_submit_records_partial_completed_ops_on_abort() -> None:
    ep = EpochController()
    grounder = _DummyGrounder({7: {"x": 100, "y": 200, "label": "Search", "is_global": True}})
    calls: list[dict[str, Any]] = []

    async def _injector(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload)
        if payload["action"] == "click":
            ep.on_voice_barge_in("mid_abort_after_click")
        return {"ok": True}

    act = BatchActuator(grounder=grounder, injector=_injector, epoch_ctrl=ep)
    res = asyncio.run(act.ui_act("fill_and_submit:7|hello|true"))
    assert res["status"] == "cancelled_by_barge_in"
    assert len(calls) == 1
    assert len(res["completed_ops"]) == 1
    assert res["completed_ops"][0]["partial"] is True
    assert res["completed_ops"][0]["sub_op"] == "click"


def test_fill_and_submit_records_click_and_type_before_submit_abort() -> None:
    ep = EpochController()
    grounder = _DummyGrounder({7: {"x": 100, "y": 200, "label": "Search", "is_global": True}})
    calls: list[dict[str, Any]] = []

    async def _injector(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload)
        if payload["action"] == "type_text":
            ep.on_voice_barge_in("mid_abort_after_type")
        return {"ok": True}

    act = BatchActuator(grounder=grounder, injector=_injector, epoch_ctrl=ep)
    res = asyncio.run(act.ui_act("fill_and_submit:7|hello|true"))
    assert res["status"] == "cancelled_by_barge_in"
    assert [c["action"] for c in calls] == ["click", "type_text"]
    assert len(res["completed_ops"]) == 1
    assert res["completed_ops"][0]["partial"] is True
    assert res["completed_ops"][0]["sub_op"] == "click+type"


def test_drag_uses_distinct_start_and_end_keys() -> None:
    grounder = _DummyGrounder(
        {
            "src": {"x": 10, "y": 20, "is_global": True},
            "dst": {"x": 300, "y": 400, "is_global": True},
        }
    )
    act = BatchActuator(grounder=grounder, dry_run=True)

    async def _run() -> dict[str, Any]:
        s_res = await act._resolve_coords_or_error(
            {"start_id": "src", "end_id": "dst"}, key_id="start_id", key_target="start_target"
        )
        e_res = await act._resolve_coords_or_error(
            {"start_id": "src", "end_id": "dst"}, key_id="end_id", key_target="end_target"
        )
        return {"start": s_res, "end": e_res}

    out = asyncio.run(_run())
    assert out["start"][:2] == (10, 20)
    assert out["end"][:2] == (300, 400)
    assert grounder.queries == ["src", "dst"]


# ---------------------------------------------------------------------------
# 5. epoch.py logs callback exceptions
# ---------------------------------------------------------------------------


def test_epoch_logs_callback_exception(caplog: pytest.LogCaptureFixture) -> None:
    ep = EpochController()

    def _boom(_epoch: int, _reason: str) -> None:
        raise RuntimeError("callback boom")

    ep.register_cancel_callback(_boom)
    with caplog.at_level(logging.ERROR, logger="actuation.epoch"):
        ep.bump("test_reason")
    assert any("callback boom" in rec.message or rec.exc_info for rec in caplog.records)


# ---------------------------------------------------------------------------
# 6. browser_controller status & active tab detection
# ---------------------------------------------------------------------------


def test_browser_controller_selects_visible_tab() -> None:
    class _FakePage:
        def __init__(self, name: str, visible: bool) -> None:
            self.name = name
            self._visible = visible

        def evaluate(self, _js: str) -> bool:
            return self._visible

    pages = [_FakePage("bg1", False), _FakePage("active", True), _FakePage("bg2", False)]
    selected = LightweightBrowserController._select_active_page(pages)
    assert selected is not None and selected.name == "active"

    all_hidden = [_FakePage("a", False), _FakePage("b", False)]
    assert LightweightBrowserController._select_active_page(all_hidden).name == "b"


def test_controller_surfaces_reports_real_backend_kind() -> None:
    status = get_controller_surfaces_status()
    assert "backend_kind" in status["computer"]
    assert status["computer"]["backend"] != "yo-actuate (enigo-x11rb + xcap)"


# ---------------------------------------------------------------------------
# 7. Real Rust `yo-actuate daemon` NDJSON round-trip
# ---------------------------------------------------------------------------


def test_rust_daemon_roundtrip() -> None:
    bin_path = find_actuate_binary()
    assert bin_path is not None, "yo-actuate release binary must be built"

    help_proc = subprocess.run([str(bin_path), "daemon", "--help"], text=True, capture_output=True, timeout=3.0)
    assert help_proc.returncode == 0
    assert "yo-actuate daemon" in help_proc.stdout.lower()

    payload = "\n".join(
        [
            json.dumps({"cmd": "ping"}),
            json.dumps({"cmd": "act", "payload": {"action": "click", "x": 120, "y": 240, "dry_run": True}}),
            json.dumps({"op": "act", "action": "move", "x": 10, "y": 20, "dry_run": True}),
            json.dumps({"cmd": "quit"}),
        ]
    ) + "\n"

    proc = subprocess.run(
        [str(bin_path), "daemon"],
        input=payload,
        text=True,
        capture_output=True,
        timeout=5.0,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 4

    assert lines[0] == {"ok": True, "pong": True, "backend": "yo-actuate"}
    assert lines[1]["ok"] is True and lines[1]["dry_run"] is True and lines[1]["injected"] is False
    assert lines[2]["ok"] is True and lines[2]["dry_run"] is True and lines[2]["injected"] is False
    assert lines[3] == {"ok": True, "bye": True}
