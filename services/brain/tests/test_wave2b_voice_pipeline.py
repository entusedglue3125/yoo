"""Unit tests for Wave 2 Track 2B voice pipeline, full-duplex barge-in, cancellation, and audio fixes."""

from __future__ import annotations

import asyncio
import json
import subprocess
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from google.genai import types

from transport.duplex import DuplexLiveSession
from transport.hybrid import HybridLiveSession
from yoo_brain.live_bridge import (
    LIVE_TOOLS,
    LIVE_TOOLS_NON_BLOCKING,
    LiveSessionBridge,
)
from yoo_brain.wake_word import BLOCK_SAMPLES, WakeWordService


class _FakeWebSocket:
    def __init__(self, messages: list[dict[str, Any]] | None = None) -> None:
        self._messages = list(messages or [])
        self.sent_json: list[dict[str, Any]] = []
        self.sent_bytes: list[bytes] = []
        self.closed = False
        self.close_code: int | None = None

    async def accept(self) -> None:
        return None

    async def receive(self) -> dict[str, Any]:
        if self._messages:
            return self._messages.pop(0)
        return {"type": "websocket.disconnect"}

    async def send_text(self, text: str) -> None:
        self.sent_json.append(json.loads(text))

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_code = code


class _FakeLiveSession:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self._responses = list(responses or [])
        self._yielded_once = False
        self.realtime_inputs: list[dict[str, Any]] = []
        self.tool_responses: list[Any] = []
        self.silence_frames = 0
        self.closed = False

    async def receive(self):
        if self._yielded_once:
            return
        self._yielded_once = True
        for r in self._responses:
            yield r

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.realtime_inputs.append(kwargs)

    async def send_silence_frame(self) -> None:
        self.silence_frames += 1

    async def send_tool_response(self, *, function_responses: list[Any]) -> None:
        self.tool_responses.append(function_responses)

    async def close(self) -> None:
        self.closed = True


class TestFullDuplexAndMicDucking:
    def test_mic_ducking_disabled_by_default_across_transports(self, monkeypatch: Any) -> None:
        monkeypatch.delenv("YOO_ENABLE_MIC_DUCKING", raising=False)
        ws = _FakeWebSocket()
        bridge = LiveSessionBridge(ws)  # type: ignore[arg-type]
        duplex = DuplexLiveSession(client=SimpleNamespace())
        hybrid = HybridLiveSession(client=SimpleNamespace())

        for obj in (bridge, duplex, hybrid):
            assert obj.should_duck_mic() is False
            obj.set_playback_active(True)
            assert obj.should_duck_mic() is False
            obj.set_playback_active(False)
            assert obj.should_duck_mic() is False

    def test_mic_ducking_works_when_explicitly_opted_in(self) -> None:
        ws = _FakeWebSocket()
        bridge = LiveSessionBridge(ws, enable_mic_ducking=True)  # type: ignore[arg-type]
        duplex = DuplexLiveSession(client=SimpleNamespace(), enable_mic_ducking=True)
        hybrid = HybridLiveSession(client=SimpleNamespace(), enable_mic_ducking=True)

        duplex.set_playback_active(True, now=10.0)
        assert duplex.should_duck_mic(now=10.1) is True
        duplex.set_playback_active(False, now=10.2)
        assert duplex.should_duck_mic(now=10.3) is True
        assert duplex.should_duck_mic(now=11.0) is False

        hybrid.set_playback_active(True, now=10.0)
        assert hybrid.should_duck_mic(now=10.1) is True
        hybrid.set_playback_active(False, now=10.2)
        assert hybrid.should_duck_mic(now=11.0) is False

        bridge.set_playback_active(True)
        assert bridge.should_duck_mic() is True
        bridge.set_playback_active(False)
        assert bridge.should_duck_mic() is True  # hangover window active

    def test_interrupted_clears_playback_active(self) -> None:
        interrupted_resp = SimpleNamespace(
            tool_call_cancellation=None,
            tool_call=None,
            server_content=SimpleNamespace(
                interrupted=True,
                input_transcription=None,
                output_transcription=None,
                model_turn=None,
                turn_complete=False,
            ),
        )
        ws = _FakeWebSocket()
        bridge = LiveSessionBridge(ws, enable_mic_ducking=True)  # type: ignore[arg-type]
        session = _FakeLiveSession(responses=[interrupted_resp])
        bridge._gemini_session = session
        bridge.set_playback_active(True)
        assert bridge.is_playback_active is True

        asyncio.run(bridge._gemini_to_client(session))

        assert bridge.is_playback_active is False
        types_sent = [m["type"] for m in ws.sent_json]
        assert "interrupted" in types_sent
        assert any(m.get("type") == "notch_state" and m.get("state") == "listening" for m in ws.sent_json)

    def test_silence_pump_skips_during_active_playback(self) -> None:
        async def _run() -> None:
            ws = _FakeWebSocket()
            bridge = LiveSessionBridge(ws)  # type: ignore[arg-type]
            session = _FakeLiveSession()
            bridge.set_playback_active(True)

            task = asyncio.create_task(bridge._silence_pump_loop(session))
            await asyncio.sleep(0.25)
            bridge._closed = True
            await task
            assert session.silence_frames == 0

        asyncio.run(_run())


class TestCancellationAndTerminalEvents:
    def test_kill_switch_emits_terminal_event_before_closing(self) -> None:
        async def _run() -> None:
            ws = _FakeWebSocket()
            bridge = LiveSessionBridge(ws)  # type: ignore[arg-type]
            session = _FakeLiveSession()
            bridge._gemini_session = session

            await bridge._on_kill_switch()

            assert bridge._closed is True
            assert ws.closed is True
            assert session.closed is True
            assert any(m.get("type") == "killed" for m in ws.sent_json)

        asyncio.run(_run())

    def test_auto_sleep_emits_terminal_event_before_closing(self) -> None:
        async def _run() -> None:
            ws = _FakeWebSocket()
            bridge = LiveSessionBridge(ws)  # type: ignore[arg-type]
            session = _FakeLiveSession()
            bridge._last_activity = 0.0  # force idle timeout immediately

            with patch("yoo_brain.live_bridge.config_manager") as mock_cfg:
                mock_cfg.settings = SimpleNamespace(auto_sleep_seconds=5)
                await bridge._auto_sleep_loop(session)

            assert bridge._closed is True
            assert session.closed is True
            assert any(m.get("type") == "auto_sleep" for m in ws.sent_json)

        asyncio.run(_run())

    def test_send_json_force_delivers_after_closed(self) -> None:
        async def _run() -> None:
            ws = _FakeWebSocket()
            bridge = LiveSessionBridge(ws)  # type: ignore[arg-type]
            bridge._closed = True

            await bridge.send_json({"type": "notch_state", "state": "dropped"})
            await bridge.send_json({"type": "notch_state", "state": "idle"}, force=True)

            assert ws.sent_json == [{"type": "notch_state", "state": "idle"}]

        asyncio.run(_run())

    def test_tool_cancellation_cancels_inner_task_and_drains_queue(self) -> None:
        async def _run() -> None:
            ws = _FakeWebSocket()
            bridge = LiveSessionBridge(ws)  # type: ignore[arg-type]
            session = _FakeLiveSession()
            started = asyncio.Event()
            inner_cancelled = False

            async def _slow_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
                nonlocal inner_cancelled
                started.set()
                try:
                    await asyncio.sleep(10.0)
                except asyncio.CancelledError:
                    inner_cancelled = True
                    raise
                return {"ok": True}

            fc1 = SimpleNamespace(id="c1", name="yoo_shell", args={"command": "sleep 10"})
            fc2 = SimpleNamespace(id="c2", name="yoo_shell", args={"command": "echo queued"})
            await bridge._tool_queue.put([fc1])
            await bridge._tool_queue.put([fc2])

            with patch("yoo_brain.live_bridge._dispatch_live_tool", side_effect=_slow_tool):
                worker = asyncio.create_task(bridge._tool_worker_loop(session))
                await asyncio.wait_for(started.wait(), timeout=2.0)

                assert bridge._active_inner_tool_task is not None
                assert not bridge._active_inner_tool_task.done()
                assert bridge._tool_queue.qsize() == 1

                bridge._cancel_active_tools(reason="test_cancel")
                await asyncio.sleep(0.05)

                assert inner_cancelled is True
                assert bridge._tool_queue.empty()

                bridge._closed = True
                worker.cancel()
                try:
                    await worker
                except asyncio.CancelledError:
                    pass

        asyncio.run(_run())


class TestAudioAndProtocolCorrectness:
    def test_odd_byte_pcm_chunk_does_not_raise(self) -> None:
        async def _run() -> None:
            # 5 bytes: 2 int16 samples + 1 trailing odd byte
            odd_pcm = np.array([1000, -1000], dtype=np.int16).tobytes() + b"\x7f"
            ws = _FakeWebSocket(
                messages=[
                    {"type": "websocket.receive", "bytes": odd_pcm},
                    {"type": "websocket.receive", "bytes": b"\x01"},  # single odd byte
                    {"type": "websocket.disconnect"},
                ]
            )
            bridge = LiveSessionBridge(ws)  # type: ignore[arg-type]
            session = _FakeLiveSession()

            await bridge._client_to_gemini(session)

            assert len(session.realtime_inputs) == 2
            first_blob = session.realtime_inputs[0]["audio"]
            assert len(first_blob.data) == 4  # truncated to even length

        asyncio.run(_run())

    def test_pipewire_bytearray_reassembly_preserves_exact_samples(self) -> None:
        expected_samples = np.linspace(-0.5, 0.5, BLOCK_SAMPLES * 2, dtype=np.float32)
        raw_bytes = expected_samples.tobytes()
        # Split into irregular odd/short reads
        read_slices = [
            raw_bytes[:17],
            raw_bytes[17:500],
            raw_bytes[500:2051],
            raw_bytes[2051:3000],
            raw_bytes[3000:],
            b"",
        ]
        slice_iter = iter(read_slices)

        class _FakeStdout:
            def read(self, n: int) -> bytes:
                return next(slice_iter, b"")

        poll_count = 0

        class _FakeProc:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.stdout = _FakeStdout()

            def poll(self) -> int | None:
                nonlocal poll_count
                poll_count += 1
                return 0 if poll_count > len(read_slices) + 2 else None

            def terminate(self) -> None:
                return None

            def wait(self, timeout: float = 1.0) -> int:
                return 0

        captured: list[np.ndarray] = []
        service = WakeWordService()
        service._process_chunk = lambda chunk: captured.append(chunk)  # type: ignore[method-assign]

        with (
            patch.object(WakeWordService, "_has_pipewire_aec_source", return_value=True),
            patch("yoo_brain.wake_word.subprocess.Popen", _FakeProc),
        ):
            service._open_stream()
            assert service._pw_thread is not None
            service._pw_thread.join(timeout=2.0)

        assert len(captured) == 2
        reassembled = np.concatenate(captured)
        assert np.allclose(reassembled, expected_samples, atol=0.0)

    def test_hybrid_build_live_config_attaches_thinking_level_on_explicit_config(self) -> None:
        explicit = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            system_instruction="Explicit test",
        )
        assert getattr(explicit, "thinking_config", None) is None

        hybrid = HybridLiveSession(
            client=SimpleNamespace(),
            config=explicit,
            thinking_level="LOW",
        )
        built = hybrid._build_live_config()
        assert built.thinking_config is not None
        assert built.thinking_config.thinking_level == types.ThinkingLevel.LOW

    def test_duplex_send_tool_response_forwards_scheduling(self) -> None:
        async def _run() -> None:
            captured: dict[str, Any] = {}

            class _RawSession:
                async def send_tool_response(
                    self,
                    *,
                    function_responses: list[Any],
                    scheduling: str | None = None,
                ) -> None:
                    captured["responses"] = function_responses
                    captured["scheduling"] = scheduling

            duplex = DuplexLiveSession(client=SimpleNamespace())
            duplex._session = _RawSession()
            fr = types.FunctionResponse(id="1", name="yoo_act", response={"result": {"ok": True}})

            ok = await duplex.send_tool_response([fr], scheduling="SILENT")
            assert ok is True
            assert captured["scheduling"] == "SILENT"
            assert captured["responses"][0].scheduling == types.FunctionResponseScheduling.SILENT

        asyncio.run(_run())

    def test_live_tools_not_mutated_in_place(self) -> None:
        raw_decls = LIVE_TOOLS.function_declarations or []
        nb_decls = LIVE_TOOLS_NON_BLOCKING.function_declarations or []
        assert len(raw_decls) == len(nb_decls)
        assert all(getattr(d, "behavior", None) is None for d in raw_decls)
        if hasattr(types, "Behavior"):
            assert all(d.behavior == types.Behavior.NON_BLOCKING for d in nb_decls)
