"""Unit tests for controlled scroll units, clamps, page/px specs, and scroll_until settle stopping."""

from __future__ import annotations

import asyncio

from actuation.batch_executor import BatchActuator, is_headless_cli_op
from actuation.epoch import EpochController
from yoo_brain.actuation import execute_gui_action, normalize_scroll_payload
from yoo_brain.safety import safety_controller
from yoo_brain.line_parser import (
    DEFAULT_SCROLL_NOTCHES,
    MAX_SCROLL_NOTCHES,
    parse_command_line,
    parse_scroll_amount,
)


def test_default_scroll_is_three_notches() -> None:
    assert DEFAULT_SCROLL_NOTCHES == 3
    assert MAX_SCROLL_NOTCHES == 10

    c_down = parse_command_line("scroll down")
    assert c_down is not None and c_down.op == "scroll"
    assert c_down.args == {"dx": 0, "dy": -3}

    c_xy = parse_command_line("scroll 960 540 up")
    assert c_xy is not None and c_xy.op == "scroll"
    assert c_xy.args == {"x": 960, "y": 540, "dx": 0, "dy": 3}

    c_left = parse_command_line("scroll left")
    assert c_left is not None and c_left.args == {"dx": -3, "dy": 0}


def test_scroll_hard_clamp_max_ten_notches() -> None:
    c1 = parse_command_line("scroll down 50")
    assert c1 is not None and c1.args["dy"] == -10

    c2 = parse_command_line("scroll 0 -300")
    assert c2 is not None and c2.args["dy"] == -10

    c3 = parse_command_line("scroll 960 540 up 99")
    assert c3 is not None and c3.args == {"x": 960, "y": 540, "dx": 0, "dy": 10}

    norm = normalize_scroll_payload({"action": "scroll", "dx": 42, "dy": -999})
    assert norm["dx"] == 10
    assert norm["dy"] == -10
    assert norm["unit"] == "notches"


def test_scroll_amount_specs_half_page_pageN_and_px() -> None:
    # Default viewport_height = 900px, pixels_per_notch = 100px
    c_half = parse_command_line("scroll down half")
    assert c_half is not None and c_half.args["dy"] == -4
    assert c_half.args["amount_spec"] == "half"
    assert c_half.args["direction"] == "down"

    c_page = parse_command_line("scroll down page")
    assert c_page is not None and c_page.args["dy"] == -9
    assert c_page.args["amount_spec"] == "page"

    c_page_frac = parse_command_line("scroll 500 400 up page0.5")
    assert c_page_frac is not None and c_page_frac.args["dy"] == 4
    assert c_page_frac.args["x"] == 500 and c_page_frac.args["y"] == 400
    assert c_page_frac.args["amount_spec"] == "page0.5"

    c_page_big = parse_command_line("scroll down page2")
    assert c_page_big is not None and c_page_big.args["dy"] == -10  # clamped

    c_px = parse_command_line("scroll down 250px")
    assert c_px is not None and c_px.args["dy"] == -2
    assert c_px.args["amount_spec"] == "250px"

    c_px_big = parse_command_line("scroll up 1500px")
    assert c_px_big is not None and c_px_big.args["dy"] == 10  # clamped

    # Re-computation using real active window height
    assert parse_scroll_amount("half", viewport_height=1200) == 6
    norm_vh = normalize_scroll_payload(
        {"action": "scroll", "dx": 0, "dy": -4, "amount_spec": "half", "direction": "down"},
        viewport_height=1200,
    )
    assert norm_vh["dy"] == -6
    assert norm_vh["unit"] == "notches"


def test_scroll_until_small_steps_settle_and_stop_on_unchanged() -> None:
    cmd = parse_command_line("scroll_until:Footer|down|6")
    assert cmd is not None and cmd.args["step"] == 3

    cmd_step = parse_command_line("scroll_until:Footer|down|6|2")
    assert cmd_step is not None and cmd_step.args["step"] == 2

    # Case A: stops early when page stops moving (async_wait_for_settle returns False)
    async def _run_unchanged() -> None:
        scroll_payloads: list[dict] = []
        settle_calls: list[float] = []

        class StaticGrounder:
            def lookup(self, query):
                return None

            def get_snapshot(self):
                return {"frame_id": 1, "elements": []}

            async def async_wait_for_settle(self, timeout_ms: float = 150.0) -> bool:
                settle_calls.append(timeout_ms)
                return False

        async def _inject(payload: dict) -> dict:
            scroll_payloads.append(payload)
            return {"ok": True}

        ba = BatchActuator(grounder=StaticGrounder(), injector=_inject, epoch_ctrl=EpochController())
        res = await ba.ui_act(["scroll_until:Footer|down|6"])
        op = res["completed_ops"][0]
        assert op["scrolls_done"] == 1
        assert op["step_notches"] == 3
        assert op["stopped_reason"] == "page_unchanged"
        assert settle_calls == [150.0]
        assert scroll_payloads == [{"action": "scroll", "dx": 0, "dy": -3, "unit": "notches"}]

    asyncio.run(_run_unchanged())

    # Case B: stops immediately when target appears after 1 scroll
    async def _run_found() -> None:
        state = {"frame_id": 1, "calls": 0}

        class MovingGrounder:
            def lookup(self, query):
                state["calls"] += 1
                if state["calls"] >= 2:
                    return {"som_id": 7, "x": 100, "y": 200, "label": "Footer"}
                return None

            def get_snapshot(self):
                return {"frame_id": state["frame_id"], "elements": []}

            async def async_wait_for_settle(self, timeout_ms: float = 150.0) -> bool:
                state["frame_id"] += 1
                return True

        scroll_payloads: list[dict] = []

        async def _inject(payload: dict) -> dict:
            scroll_payloads.append(payload)
            return {"ok": True}

        ba = BatchActuator(grounder=MovingGrounder(), injector=_inject, epoch_ctrl=EpochController())
        res = await ba.ui_act(["scroll_until:Footer|down|5|2"])
        op = res["completed_ops"][0]
        assert op["found"] is True and op["ok"] is True
        assert op["scrolls_done"] == 1
        assert op["step_notches"] == 2
        assert op["stopped_reason"] == "target_found"
        assert scroll_payloads == [{"action": "scroll", "dx": 0, "dy": -2, "unit": "notches"}]

    asyncio.run(_run_found())


def test_scroll_dry_run_zero_injection() -> None:
    safety_controller.reset()

    async def _run() -> None:
        res = await execute_gui_action(
            {"action": "scroll", "dx": 0, "dy": -50, "dry_run": True}
        )
        assert res["ok"] is True
        assert res["dry_run"] is True
        assert res["injected"] is False
        assert res["planned_action"]["dy"] == -10
        assert res["planned_action"]["unit"] == "notches"

        injected: list[dict] = []

        async def _inject(payload: dict) -> dict:
            injected.append(payload)
            return {"ok": True}

        ba = BatchActuator(injector=_inject, epoch_ctrl=EpochController(), dry_run=True)
        batch_res = await ba.ui_act(["scroll down half", "scroll_until:Footer|down|4"])
        assert batch_res["status"] == "ok" and batch_res["dry_run"] is True
        assert len(injected) == 0
        assert batch_res["planned_ops"][0]["planned_action"]["dy"] == -4

    asyncio.run(_run())


def test_research_parser_ops_fetch_note_answer_are_headless() -> None:
    c_fetch = parse_command_line('fetch "https://api.github.com/users/entusedglue3125/repos"')
    assert c_fetch is not None and c_fetch.op == "fetch"
    assert c_fetch.args == {"url": "https://api.github.com/users/entusedglue3125/repos"}
    assert is_headless_cli_op(c_fetch) is True
    assert is_headless_cli_op(c_fetch.raw) is True

    c_note = parse_command_line('note "repo:yoo" "Best project with full-duplex voice pipeline"')
    assert c_note is not None and c_note.op == "note"
    assert c_note.args == {"key": "repo:yoo", "text": "Best project with full-duplex voice pipeline"}
    assert is_headless_cli_op(c_note) is True

    c_answer = parse_command_line('answer "Top pick: Yoo — lowest latency and cleanest architecture."')
    assert c_answer is not None and c_answer.op == "answer"
    assert c_answer.args == {"text": "Top pick: Yoo — lowest latency and cleanest architecture."}
    assert is_headless_cli_op(c_answer) is True
