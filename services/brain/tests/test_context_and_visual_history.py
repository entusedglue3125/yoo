"""Tests for RollingContextWindow, VisualHistoryStore, and ScreenStream hook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from yoo_brain.context_window import (
    ContextConfig,
    FrameRef,
    RollingContextWindow,
    estimate_text_tokens,
)
from yoo_brain.dpi import CaptureRect
from yoo_brain.screen import ScreenStream
from yoo_brain.visual_history import VisualHistoryStore


def _make_fake_grab(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)):
    img = Image.new("RGB", size, color)
    raw = img.convert("RGBA").tobytes("raw", "BGRA")
    return SimpleNamespace(size=size, bgra=raw)


def _dummy_rect() -> CaptureRect:
    return CaptureRect(
        target_id="primary",
        kind="display",
        label="Primary",
        left=0,
        top=0,
        width=32,
        height=32,
    )


def test_estimate_text_tokens_cjk_aware() -> None:
    assert estimate_text_tokens("") == 0
    latin = estimate_text_tokens("a" * 40)
    cjk = estimate_text_tokens("中" * 40)
    assert cjk > latin * 3


def test_pinned_prefix_respects_budget_cap_and_tail_guard() -> None:
    cfg = ContextConfig(
        max_tokens=1000,
        reserve_output_tokens=200,  # input_budget = 800, 45% cap = 360
        pin_prefix_tokens=900,
        image_token_estimate=100,
    )
    win = RollingContextWindow("sys", cfg)
    fr = FrameRef.from_bytes(1, b"img", token_estimate=100)
    win.append_user("anchor", frame=fr, pinned=True)
    win.append_assistant("ok anchor")
    win.append_user("second " * 20)
    win.append_assistant("reply second")
    # Only 4 turns total -> max_pin_idx = 2 (never pins past len - 2)
    assert win._pinned_prefix_end_index() == 2

    for i in range(4):
        win.append_user(f"turn {i} " * 5)
        win.append_assistant(f"resp {i}")
    # Even with more turns, pin budget is capped at 45% of 800 = 360
    pin_end = win._pinned_prefix_end_index()
    pinned_tok = estimate_text_tokens("sys") + sum(
        win._turn_tokens(t) for t in win._turns[:pin_end]
    )
    assert pin_end >= 2
    assert pinned_tok <= int(win.input_budget * 0.45)


def test_hysteresis_compaction_and_strict_alternation() -> None:
    cfg = ContextConfig(
        max_tokens=1000,
        reserve_output_tokens=200,  # input_budget = 800; high=720, target=520
        pin_prefix_tokens=200,
        evict_high_ratio=0.90,
        evict_target_ratio=0.65,
        image_token_estimate=100,
    )
    win = RollingContextWindow("system", cfg)
    anchor_fr = FrameRef.from_bytes(1, b"anchor", token_estimate=100)
    win.append_user("initial anchor", frame=anchor_fr, pinned=True)
    win.append_assistant("anchor ack")

    # Add turns while staying under 90% (720) -> zero eviction
    evicted_any = False
    for i in range(3):
        evicted_any = evicted_any or win.append_user(f"msg {i}", frame=FrameRef.from_bytes(i + 2, b"x", token_estimate=100))
        win.append_assistant(f"ans {i}")
    assert not evicted_any
    assert win.stats()["eviction_events"] == 0

    # Push past 90% -> triggers hysteresis block compaction back toward 65%
    triggered = False
    for i in range(3, 12):
        if win.append_user(f"msg {i}", frame=FrameRef.from_bytes(i + 2, b"x", token_estimate=100)):
            triggered = True
            break
        win.append_assistant(f"ans {i}")
    assert triggered
    st = win.stats()
    assert st["eviction_events"] == 1
    assert st["has_compaction_summary"] is True
    assert st["initial_frame_pinned"] is True
    # Verify strict user/assistant alternation after system message
    msgs = win.messages()
    assert msgs[0]["role"] == "system"
    roles = [m["role"] for m in msgs[1:]]
    for a, b in zip(roles, roles[1:]):
        assert a != b


def test_idle_rollover() -> None:
    cfg = ContextConfig(
        max_tokens=1000,
        reserve_output_tokens=200,  # budget=800, idle=680, high=720, target=520
        pin_prefix_tokens=150,
        rollover_idle_ratio=0.85,
        evict_high_ratio=0.90,
        evict_target_ratio=0.65,
        image_token_estimate=100,
    )
    win = RollingContextWindow("sys", cfg)
    win.append_user("a", pinned=True)
    win.append_assistant("b")
    for i in range(6):
        win.append_user(f"u{i}", frame=FrameRef.from_bytes(i + 1, b"x", token_estimate=100))
        win.append_assistant(f"a{i}")
    assert win.should_idle_rollover() is True
    assert win.stats()["eviction_events"] == 0
    assert win.rollover_for_prefill() is True
    assert win.stats()["eviction_events"] == 1
    assert win.should_idle_rollover() is False


def test_prune_old_images_replaces_with_archived_marker() -> None:
    win = RollingContextWindow("sys")
    for seq in range(1, 5):
        win.append_user(f"frame {seq}", frame=FrameRef.from_bytes(seq, b"jpegdata"))
        win.append_assistant(f"seen {seq}")

    pruned = win.prune_old_images(keep_recent_frames=2)
    assert pruned == 2
    msgs = win.messages()
    # Turn 1 & 2 user messages should now be text-only with archived markers
    assert isinstance(msgs[1]["content"], str)
    assert "[archived img seq=1 in history.txt]" in msgs[1]["content"]
    assert isinstance(msgs[3]["content"], str)
    assert "[archived img seq=2 in history.txt]" in msgs[3]["content"]
    # Turn 3 & 4 user messages keep inline base64 image parts
    assert isinstance(msgs[5]["content"], list)
    assert isinstance(msgs[7]["content"], list)


def test_messages_with_ephemeral_user_does_not_mutate_state() -> None:
    win = RollingContextWindow("sys")
    win.append_user("hello")
    before = win.stats()
    probe = win.messages_with_ephemeral_user("silent check", frame=FrameRef.from_bytes(9, b"p"))
    after = win.stats()
    assert before == after
    assert len(probe) == 4  # system + hello + (interrupted) + silent check
    assert probe[-1]["role"] == "user"
    assert probe[-2]["role"] == "assistant"


def test_record_usage_and_cache_hit_ratio() -> None:
    win = RollingContextWindow("sys")
    assert win.cache_hit_ratio is None
    win.record_usage({"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 750}})
    assert win.cache_hit_ratio == 0.75
    win.record_usage({"prompt_tokens": 2000, "prompt_cache_hit_tokens": 1000})
    assert win.cache_hit_ratio == 0.5


def test_screen_stream_saves_only_when_changed(tmp_path: Path) -> None:
    store = VisualHistoryStore(tmp_path, session_id="s1")
    stream = ScreenStream(change_threshold=5.0, visual_history=store)

    class _FakeMSS:
        def __init__(self, frame_obj):
            self._frame_obj = frame_obj

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def grab(self, _box):
            return self._frame_obj

    red = _make_fake_grab((255, 0, 0))
    blue = _make_fake_grab((0, 0, 255))

    with (
        patch("yoo_brain.screen.target_manager.get_capture_rect", return_value=_dummy_rect()),
        patch("yoo_brain.screen._find_excluded_window_rects", return_value=[]),
        patch("yoo_brain.screen.get_active_window_info", return_value=("Editor", "code")),
    ):
        with patch("yoo_brain.screen.mss.MSS", return_value=_FakeMSS(red)):
            f1 = stream.capture()
        with patch("yoo_brain.screen.mss.MSS", return_value=_FakeMSS(red)):
            f2 = stream.capture()
        with patch("yoo_brain.screen.mss.MSS", return_value=_FakeMSS(blue)):
            f3 = stream.capture()

    assert f1.changed is True
    assert f2.changed is False
    assert f3.changed is True
    saved_frames = list(store.frames_dir.glob("*.jpg"))
    assert len(saved_frames) == 2

    # Default ScreenStream (visual_history=None) still works untouched
    plain_stream = ScreenStream(change_threshold=5.0)
    with (
        patch("yoo_brain.screen.target_manager.get_capture_rect", return_value=_dummy_rect()),
        patch("yoo_brain.screen._find_excluded_window_rects", return_value=[]),
        patch("yoo_brain.screen.get_active_window_info", return_value=("Editor", "code")),
        patch("yoo_brain.screen.mss.MSS", return_value=_FakeMSS(red)),
    ):
        fp = plain_stream.capture()
    assert fp.changed is True


def test_visual_history_recall_modes_and_sampling(tmp_path: Path) -> None:
    store = VisualHistoryStore(tmp_path, session_id="recall")
    base_ts = datetime(2026, 12, 24, 10, 0, 0).timestamp()
    for i in range(1, 9):
        t = base_ts + i * 30  # 10:00:30 .. 10:04:00
        store.save_frame(f"img-{i}".encode(), width=100, height=50, label="screen", ts=t)
        if i == 4:
            store.log_user_input("open arxiv paper", source="voice", ts=t + 1)

    # last 5m with even sampling capped at max_frames=3
    r_last = store.recall_window("last 5m", max_frames=3)
    assert r_last.total_matched_frames == 8
    assert len(r_last.frames) == 3
    assert [f.seq for f in r_last.frames] == [1, 5, 8]

    # HH:MM:SS-HH:MM:SS window
    r_time = store.recall_window("10:01:00-10:02:30", max_frames=5)
    assert [f.seq for f in r_time.frames] == [2, 3, 4, 5]

    # seq X-Y
    r_seq = store.recall_window("seq 3-6", max_frames=5)
    assert [f.seq for f in r_seq.frames] == [3, 4, 5, 6]

    # turns X-Y (entries include session headerless timestamped blocks)
    r_turns = store.recall_window("turns 1-3", max_frames=5)
    assert len(r_turns.lines) == 3

    # keyword search pulls matching line + neighbor screenshot
    r_kw = store.recall_window("arxiv", max_frames=5)
    assert any("arxiv" in ln for ln in r_kw.lines)
    assert any(f.seq == 4 for f in r_kw.frames)


def test_visual_history_rejects_path_traversal(tmp_path: Path) -> None:
    outside = tmp_path / "secret.jpg"
    outside.write_bytes(b"SECRET")
    store = VisualHistoryStore(tmp_path, session_id="safe")
    store._append_line(
        "[2026-12-24 12:00:00.000] [SCREENSHOT:evil] seq=99 size=10x10 file=../../secret.jpg"
    )
    res = store.recall_window("seq 99-99", max_frames=5)
    assert res.frames == []
    assert res.total_matched_frames == 0
