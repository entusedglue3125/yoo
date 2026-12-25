"""Unit tests for headless research tools in live_bridge.py."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from google.genai import types

from transport.duplex import normalize_interaction_tools
from yoo_brain import live_bridge


def test_live_tools_include_non_blocking_research_tools():
    by_name = {fd.name: fd for fd in live_bridge.LIVE_TOOLS.function_declarations}
    assert "yoo_web_fetch" in by_name
    assert "yoo_research" in by_name
    nb_by_name = {fd.name: fd for fd in live_bridge.LIVE_TOOLS_NON_BLOCKING.function_declarations}
    assert nb_by_name["yoo_web_fetch"].behavior == types.Behavior.NON_BLOCKING
    assert nb_by_name["yoo_research"].behavior == types.Behavior.NON_BLOCKING
    assert "yoo_web_fetch" in live_bridge._ROUTINE_SILENT_TOOLS
    assert "yoo_research" in live_bridge._ROUTINE_SILENT_TOOLS

    normalized = {t["name"]: t for t in normalize_interaction_tools([live_bridge.LIVE_TOOLS])}
    assert "yoo_web_fetch" in normalized
    assert "yoo_research" in normalized
    assert "behavior" not in normalized["yoo_web_fetch"]
    assert "behavior" not in normalized["yoo_research"]

    fr = live_bridge._build_function_response("c1", "yoo_research", {"ok": True})
    assert fr.scheduling == types.FunctionResponseScheduling.SILENT


@pytest.mark.asyncio
async def test_dispatch_yoo_web_fetch():
    fake_fetch = AsyncMock(return_value={"ok": True, "url": "https://example.com", "content": "hello"})
    emitted: list[dict] = []

    async def fake_emit(ev):
        emitted.append(ev)

    with (
        patch("yoo_brain.browser_controller.fetch_url", fake_fetch),
        patch.object(live_bridge.event_hub, "emit", fake_emit),
    ):
        res = await live_bridge._dispatch_live_tool(
            "yoo_web_fetch",
            {"url": "https://example.com", "format": "markdown", "max_chars": 2000},
        )

    assert res["ok"] is True
    assert res["content"] == "hello"
    fake_fetch.assert_awaited_once_with("https://example.com", format="markdown", max_chars=2000)
    assert emitted and emitted[0]["type"] == "action_step"


@pytest.mark.asyncio
async def test_dispatch_yoo_research_streams_progress():
    emitted: list[dict] = []

    async def fake_emit(ev):
        emitted.append(ev)

    async def fake_run_research(goal, progress_cb=None):
        assert goal == "compare my repos"
        if progress_cb is not None:
            await progress_cb("[1/2] Read README: alpha")
            await progress_cb("[2/2] Read README: beta")
        return {"ok": True, "verified": True, "method": "research_synthesis", "answer": "alpha wins"}

    with (
        patch.object(live_bridge.freefall_engine, "run_research", fake_run_research, create=True),
        patch.object(live_bridge.event_hub, "emit", fake_emit),
    ):
        res = await live_bridge._dispatch_live_tool("yoo_research", {"goal": "compare my repos"})

    assert res["ok"] is True
    assert res["answer"] == "alpha wins"
    msgs = [e["message"] for e in emitted if e["type"] == "action_step"]
    assert msgs == ["[1/2] Read README: alpha", "[2/2] Read README: beta"]


@pytest.mark.asyncio
async def test_dispatch_yoo_research_unavailable_graceful():
    with patch.object(live_bridge.freefall_engine, "run_research", None, create=True):
        res = await live_bridge._dispatch_live_tool("yoo_research", {"goal": "anything"})
    assert res["ok"] is False
    assert res["status"] == "unavailable"


@pytest.mark.asyncio
async def test_yoo_research_pending_and_deferred_delivery():
    class FakeWS:
        async def send_text(self, _):
            pass

        async def send_bytes(self, _):
            pass

    responses = []
    follow_ups = []
    emitted = []

    class FakeSession:
        async def send_tool_response(self, function_responses):
            responses.extend(function_responses)

        async def send_client_content(self, turns, turn_complete=True):
            follow_ups.append((turns, turn_complete))

    async def slow_research(_name, _args):
        await asyncio.sleep(0.08)
        return {"ok": True, "verified": True, "answer": "Top pick: alpha"}

    async def fake_emit(ev):
        emitted.append(ev)

    bridge = live_bridge.LiveSessionBridge(FakeWS())  # type: ignore[arg-type]
    fc = SimpleNamespace(id="call-42", name="yoo_research", args={"goal": "best project"})

    with (
        patch.object(live_bridge, "TOOL_CALL_TIMEOUT_SECONDS", 0.02),
        patch.object(live_bridge, "_dispatch_live_tool", slow_research),
        patch.object(live_bridge.event_hub, "emit", fake_emit),
    ):
        await bridge._run_tool_calls(FakeSession(), [fc])
        assert len(responses) == 1
        payload = responses[0].response["result"]
        assert payload["status"] == "pending"
        assert payload["ok"] is True
        assert payload["confirm_id"].startswith("pending-call-42-")
        assert responses[0].scheduling == types.FunctionResponseScheduling.SILENT

        # Wait for deferred follow-up task to deliver the final answer.
        await asyncio.sleep(0.12)

    assert len(follow_ups) == 1
    assert "Top pick: alpha" in follow_ups[0][0].parts[0].text
    assert any(e.get("stage") == "verify" and "Deferred tool resolved" in e.get("message", "") for e in emitted)
