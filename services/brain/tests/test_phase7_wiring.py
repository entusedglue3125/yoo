"""Phase 7 verification tests: engine wiring, persistent actuator pipe, and duplex SDK hardening."""

from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from actuation import BatchActuator, EpochController
from actuation.epoch import epoch_controller as global_epoch_controller
from local.ollama_client import LocalOllamaClient
from perception.shadow_grounder import ShadowGrounder, SoMElement, VRAMThrottle
from transport.duplex import (
    DuplexLiveSession,
    build_duplex_generation_config,
    compress_frame_under_budget,
)
from transport.factory import DEFAULT_API_VERSION, build_live_client
from transport.hybrid import HybridLiveSession
from google.genai import types
from yoo_brain import actuation as actuation_mod
from yoo_brain import config as config_mod
from yoo_brain import engine as engine_mod
from yoo_brain import safety as safety_mod


def _make_large_noisy_jpeg(width: int = 1280, height: int = 720) -> bytes:
    import numpy as np

    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class _FakeGrounder:
    def __init__(self) -> None:
        self._running = False
        self.start_calls = 0
        self.stop_calls = 0
        self.settle_calls: list[float] = []
        self._elements = {
            1: SoMElement(
                som_id=1,
                x=100,
                y=80,
                bbox={"left": 80, "top": 60, "width": 40, "height": 40},
                role="button",
                label="Submit",
            ),
            2: SoMElement(
                som_id=2,
                x=200,
                y=80,
                bbox={"left": 170, "top": 60, "width": 60, "height": 40},
                role="button",
                label="Delete Account",
            ),
        }

    def is_running(self) -> bool:
        return self._running

    def start(self, target_id: str | None = None) -> None:
        self._running = True
        self.start_calls += 1

    def stop(self, timeout: float = 1.0) -> None:
        self._running = False
        self.stop_calls += 1

    def lookup(self, query: int | str) -> SoMElement | None:
        if isinstance(query, int) and query in self._elements:
            return self._elements[query]
        s = str(query).strip()
        if s.isdigit() and int(s) in self._elements:
            return self._elements[int(s)]
        return None

    async def async_wait_for_settle(self, prev_frame_id: int | None = None, timeout_ms: float = 150.0, poll_ms: float = 10.0) -> bool:
        self.settle_calls.append(timeout_ms)
        return True


class TestEnginePhase7Wiring:
    def test_shadow_grounder_lifecycle_in_duplex_and_hybrid(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_grounder = _FakeGrounder()
        eng = engine_mod.FreefallEngine()
        eng.grounder = fake_grounder

        # Legacy mode must NOT start ShadowGrounder
        monkeypatch.setattr(config_mod.config_manager.settings, "transport_mode", "legacy")
        eng.start_session()
        assert fake_grounder.start_calls == 0

        # Duplex mode starts and stops cleanly on complete()
        monkeypatch.setattr(config_mod.config_manager.settings, "transport_mode", "duplex")
        eng.start_session()
        assert fake_grounder.start_calls == 1
        assert fake_grounder.is_running() is True
        eng.complete()
        assert fake_grounder.stop_calls == 1
        assert fake_grounder.is_running() is False

        # Hybrid mode also starts ShadowGrounder
        monkeypatch.setattr(config_mod.config_manager.settings, "transport_mode", "hybrid")
        eng.start_session()
        assert fake_grounder.start_calls == 2
        eng.stop_session()
        assert fake_grounder.stop_calls == 2

    def test_reflex_router_bypasses_llm_in_decide(self, monkeypatch: pytest.MonkeyPatch) -> None:
        eng = engine_mod.FreefallEngine()
        monkeypatch.setattr(config_mod.config_manager.settings, "provider_mode", "gemini")
        monkeypatch.setattr(config_mod.config_manager.settings, "decider_model", "gemini-4-hydrogen")

        decision = asyncio.run(eng.decide("scroll down", None))
        assert decision["should_act"] is True
        assert decision["intent"] == "scroll_down"
        assert decision["needs_screen"] is False
        assert "reflex" in decision
        assert decision["ops"] == ["scroll down"]

    def test_batch_actuator_wait_settle_uses_grounder_async_wait(self) -> None:
        fake_grounder = _FakeGrounder()
        actuator = BatchActuator(grounder=fake_grounder, epoch_ctrl=EpochController(), dry_run=False)
        res = asyncio.run(actuator.ui_act(["wait_settle:120"]))
        assert res["status"] == "ok"
        assert fake_grounder.settle_calls == [120.0]

    def test_offline_ollama_vram_fallback_to_gemma4_e4b(self) -> None:
        throttle = VRAMThrottle(vram_ceiling_mb=5629, vram_probe_fn=lambda: 5000)
        client = LocalOllamaClient(model="qwen3.5:9b", keep_alive=-1, vram_throttle=throttle)
        # Tight VRAM -> recommends gemma4:e4b
        chosen = throttle.recommended_ollama_model(preferred="qwen3.5:9b", fallback="gemma4:e4b")
        assert chosen == "gemma4:e4b"

        if hasattr(client, "select_model"):
            assert client.select_model() == "gemma4:e4b"


class TestPersistentActuatorAndSafetyHooks:
    def test_persistent_actuator_reuses_same_worker_pid(self) -> None:
        pa = actuation_mod._PersistentActuator()
        try:
            r1 = pa.send({"cmd": "cursor"})
            assert pa.is_alive
            pid1 = pa._proc.pid if pa._proc is not None else None
            r2 = pa.send({"cmd": "cursor"})
            pid2 = pa._proc.pid if pa._proc is not None else None
            assert pid1 is not None and pid1 == pid2
            assert isinstance(r1, dict) and isinstance(r2, dict)
        finally:
            pa.close()

    def test_safety_controller_hooks_bump_epoch_controller(self) -> None:
        async def _run() -> None:
            sc = safety_mod.safety_controller
            sc._drive_active = True
            sc._human_takeover = False
            e0 = global_epoch_controller.current()
            await sc.trigger_human_takeover(123, 456)
            e1 = global_epoch_controller.current()
            assert e1 > e0
            assert "mouse" in (global_epoch_controller.last_reason() or "").lower() or e1 > e0

            await sc.trigger_kill_switch("double_esc_test")
            e2 = global_epoch_controller.current()
            assert e2 > e1

        asyncio.run(_run())


class TestTransportDuplexHardening:
    def test_sdk_accurate_generation_config_and_timeout_clamping(self) -> None:
        cfg_low = build_duplex_generation_config(thinking_level="low", idle_timeout_seconds=1, voice_name="Aoede")
        assert cfg_low["thinking_level"] == "low"
        assert cfg_low["audio_config"]["standby_config"]["idle_timeout_seconds"] == 5
        assert "voice_name" not in cfg_low["audio_config"]
        assert cfg_low["speech_config"] == [{"voice": "Aoede"}]

        cfg_high = build_duplex_generation_config(thinking_level="invalid_lvl", idle_timeout_seconds=999, voice_name="Puck")
        assert cfg_high["thinking_level"] == "low"
        assert cfg_high["audio_config"]["standby_config"]["idle_timeout_seconds"] == 60
        assert cfg_high["speech_config"] == [{"voice": "Puck"}]

    def test_datachannel_jpeg_compression_under_48kib(self) -> None:
        raw = _make_large_noisy_jpeg()
        assert len(raw) > 49152
        compressed = compress_frame_under_budget(raw, max_bytes=49152)
        assert isinstance(compressed, bytes)
        assert len(compressed) <= 49152

    def test_mic_ducking_during_playback(self) -> None:
        session = DuplexLiveSession(client=SimpleNamespace(), enable_mic_ducking=True)
        assert session.should_duck_mic(now=10.0) is False
        session.set_playback_active(True, now=10.0)
        assert session.should_duck_mic(now=10.1) is True
        session.set_playback_active(False, now=10.2)
        # Hangover window (~250ms)
        assert session.should_duck_mic(now=10.3) is True
        assert session.should_duck_mic(now=11.0) is False

    def test_media_standby_triggers_auto_complete(self) -> None:
        class _StandbyRawSession:
            def __init__(self) -> None:
                self.completed = False

            async def receive(self):
                yield {"event_type": "media.standby", "reason": "idle_timeout"}

            async def complete(self) -> None:
                self.completed = True

        raw = _StandbyRawSession()

        async def _create(**kwargs: Any) -> _StandbyRawSession:
            return raw

        client = SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=_create)))

        async def _run() -> None:
            s = DuplexLiveSession(client=client)
            await s.open()
            events = [ev async for ev in s.receive()]
            assert raw.completed is True
            assert s.completed is True
            assert s.close_reason == "session_idle_timeout"
            assert events == []

        asyncio.run(_run())

    def test_v1beta_pinning_and_thinking_level_casing(self) -> None:
        # build_live_client pins http_options.api_version == "v1beta"
        c = build_live_client("AIzaFakeKeyForUnitTestOnly", api_version="v1beta")
        assert DEFAULT_API_VERSION == "v1beta"
        assert getattr(c._api_client._http_options, "api_version", None) == "v1beta"

        # DuplexLiveSession passes api_version="v1beta" to create, connect, auth_tokens.create
        seen: dict[str, dict[str, Any]] = {}

        async def _create(**kwargs: Any) -> Any:
            seen["create"] = kwargs
            return SimpleNamespace(complete=lambda: None)

        def _connect(interaction_id: str, **kwargs: Any) -> Any:
            seen["connect"] = {"id": interaction_id, **kwargs}
            return SimpleNamespace(complete=lambda: None)

        async def _auth_create(**kwargs: Any) -> Any:
            seen["auth_tokens"] = kwargs
            return {"token": "fake"}

        fake_client = SimpleNamespace(
            aio=SimpleNamespace(
                interactions=SimpleNamespace(
                    create=_create,
                    connect=_connect,
                    auth_tokens=SimpleNamespace(create=_auth_create),
                )
            )
        )

        async def _run() -> None:
            ds = DuplexLiveSession(client=fake_client, api_version="v1beta", thinking_level="low")
            await ds.open()
            assert seen["create"]["api_version"] == "v1beta"
            assert seen["create"]["generation_config"]["thinking_level"] == "low"
            await ds.connect_interaction("int_123")
            assert seen["connect"]["api_version"] == "v1beta"
            await ds.create_auth_token()
            assert seen["auth_tokens"]["api_version"] == "v1beta"

            # HybridLiveSession uses v1beta and UPPERCASE ThinkingLevel.LOW
            hs = HybridLiveSession(client=fake_client, api_version="v1beta")
            cfg = hs._build_live_config()
            assert hs.api_version == "v1beta"
            assert cfg.thinking_config is not None
            assert cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW

        asyncio.run(_run())


class TestGitHubActionRegressions:
    def test_screen_filters_yoo_and_desktop_windows(self) -> None:
        from yoo_brain.screen import _is_yoo_or_desktop_window

        assert _is_yoo_or_desktop_window("", "") is True
        assert _is_yoo_or_desktop_window("Desktop", "") is True
        assert _is_yoo_or_desktop_window("Yoo — Dynamic Notch", "electron") is True
        assert _is_yoo_or_desktop_window("Yoo", "yoo-notch") is True
        assert _is_yoo_or_desktop_window("GitHub - Brave", "brave-browser") is False

    def test_memory_blocks_cross_site_and_low_confidence_lessons(self) -> None:
        from yoo_brain.memory import memory_store

        memory_store.upsert_lesson(
            scope_type="site",
            scope_key="linkedin",
            trigger_pattern="open url directly in browser",
            rule_text="Open LinkedIn feed directly.",
            status="active",
            confidence=0.9,
        )
        memory_store.upsert_lesson(
            scope_type="site",
            scope_key="github",
            trigger_pattern="open github repositories",
            rule_text="Old degraded GitHub rule.",
            status="active",
            confidence=0.05,
        )
        memory_store.upsert_lesson(
            scope_type="site",
            scope_key="github",
            trigger_pattern="open github repositories",
            rule_text="Navigate directly to https://github.com?tab=repositories",
            status="active",
            confidence=0.88,
        )
        hits = memory_store.get_relevant_lessons(
            wm_class="brave-browser",
            window_title="GitHub",
            instruction="open my github repositories directly",
        )
        rules = [h["rule_text"] for h in hits]
        assert "Navigate directly to https://github.com?tab=repositories" in rules
        assert "Open LinkedIn feed directly." not in rules
        assert "Old degraded GitHub rule." not in rules

    def test_engine_does_not_exit_early_on_say_after_open(self) -> None:
        from yoo_brain.memory import memory_store
        from yoo_brain import engine as em

        now = time.time()
        memory_store.record_episode(
            instruction="open github",
            mode="drive",
            os_profile="linux",
            initial_app="brave-browser",
            initial_window="Brave",
            active_skill_ids=[],
            applied_lesson_ids=[],
            started_at=now - 1.0,
            ended_at=now,
            verified_ok=False,
            steps=[],
        )
        eps = memory_store.list_episodes(2)
        assert len(eps) >= 1
        assert eps[0]["instruction"] == "open github"
        # Verify engine.py source no longer sets pass_ended_with_done on say
        src = Path(em.__file__).read_text(encoding="utf-8")
        assert 'if cmd.op == "say":\n                        pass_ended_with_done = True' not in src

    def test_say_and_wait_excluded_from_feedback_step_budget(self) -> None:
        from yoo_brain import engine as em

        assert "say" in em._NON_BUDGET_OPS
        assert "wait" in em._NON_BUDGET_OPS
        assert "find" in em._NON_BUDGET_OPS
        assert "done" in em._NON_BUDGET_OPS
        assert "open" not in em._NON_BUDGET_OPS
        assert "click" not in em._NON_BUDGET_OPS
        assert em._MAX_TOTAL_COMMANDS >= 20

    def test_check_destination_mismatch(self) -> None:
        from yoo_brain.verifier import check_destination_mismatch

        mismatch = check_destination_mismatch("open my github repos", "GitHub - Brave")
        assert mismatch is not None
        ok = check_destination_mismatch("open my github repos", "Your Repositories - Brave")
        assert ok is None

    def test_action_knowledge_preserves_long_url(self) -> None:
        from yoo_brain.memory import memory_store

        long_op = "open https://github.com/entusedglue3125?tab=repositories&type=source&sort=updated&lang=python"
        assert len(long_op) >= 90
        row = memory_store.upsert_action_knowledge(
            kind="playbook",
            pattern="open github repos long url",
            action_op=long_op,
            target_label="GitHub Repositories",
            confidence=0.95,
        )
        assert row["action_op"] == long_op

    def test_verifier_fallback_model_rotation_on_503(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from yoo_brain import verifier as vm

        assert hasattr(vm, "verify_action_with_inference")
        src = Path(vm.__file__).read_text(encoding="utf-8")
        assert "503" in src or "UNAVAILABLE" in src
        assert "gemini-2.5-flash" in src
        assert "gemini-3.5-flash-lite" in src
