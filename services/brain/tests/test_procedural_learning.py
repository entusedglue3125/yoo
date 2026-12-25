"""Comprehensive tests for Yoo's 4-stage non-parametric procedural learning pipeline."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import statistics
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from local.reflex_router import (
    ReflexRouter,
    compile_trigger_template,
    is_browser_context,
    is_safe_url,
)
from safety.guard import TwoTierSafetyGuard
from yoo_brain.learner import (
    consolidate_skills,
    curate_knowledge_delta,
    detect_personal_alias_ambiguity,
    record_takeover_delta,
    reflect_on_episode,
    should_reflect,
    teach_rule,
    validate_learned_rule,
)
from yoo_brain.memory import MemoryStore
from yoo_brain.skills import SkillRegistry


def _make_store(tmp_path: Path, aliases_path: Path | None = None) -> MemoryStore:
    return MemoryStore(db_path=tmp_path / "memory.db", aliases_path=aliases_path or (tmp_path / "aliases.json"))


def test_additive_migration_preserves_rows_and_quarantines_truncated_48(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_memory.db"
    truncated_op = "open https://github.com/example-user/very-long-r"
    assert len(truncated_op) == 48
    short_op = "open https://example.com"

    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE action_knowledge (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                pattern TEXT NOT NULL,
                app_name TEXT DEFAULT '',
                target_label TEXT DEFAULT '',
                action_op TEXT DEFAULT '',
                outcome TEXT DEFAULT '',
                confidence REAL NOT NULL DEFAULT 0.8,
                reason TEXT DEFAULT '',
                updated_at REAL NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO action_knowledge VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("legacy_trunc", "reflex", "open long repo", "github.com", "", truncated_op, "active", 0.9, "old", time.time()),
        )
        conn.execute(
            "INSERT INTO action_knowledge VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("legacy_ok", "reflex", "open example", "", "", short_op, "active", 0.9, "ok", time.time()),
        )

    store = MemoryStore(db_path=db_path, aliases_path=tmp_path / "none.json")
    trunc_row = store.get_action_knowledge("legacy_trunc")
    ok_row = store.get_action_knowledge("legacy_ok")

    assert trunc_row is not None
    assert ok_row is not None
    assert trunc_row["status"] == "needs_review"
    assert ok_row["status"] == "active"

    # Legacy truncated row must NOT be returned as active reflex
    reflex_ids = {r["id"] for r in store.list_reflex_playbooks(min_confidence=0.5)}
    assert "legacy_trunc" not in reflex_ids
    assert "legacy_ok" in reflex_ids

    # Changelog records the quarantine demotion
    changelog = store.list_knowledge_changelog(rule_id="legacy_trunc")
    assert any(c["action"] == "DEMOTE" for c in changelog)


def test_full_urls_and_multistep_ops_roundtrip_without_truncation(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    long_url = "https://github.com/fixture-user/super-extraordinarily-long-repository-name-with-subpath/tree/main/docs"
    ops = [
        f"open {long_url}",
        "wait 300",
        "scroll down 2",
    ]
    entry = store.upsert_action_knowledge(
        kind="reflex",
        pattern="open docs tree",
        ops=ops,
        scope_type="web",
        status="active",
        source="user_taught",
        confidence=0.95,
    )
    loaded = store.get_action_knowledge(entry["id"])
    assert loaded is not None
    assert loaded["ops"] == ops
    assert len(loaded["ops"][0]) > 48
    assert loaded["scope_type"] == "web"


def test_scope_precedence_app_over_web_over_global(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.upsert_action_knowledge(
        kind="reflex",
        pattern="open dashboard",
        ops=["open https://global.example.com"],
        scope_type="global",
        status="active",
        confidence=0.95,
    )
    store.upsert_action_knowledge(
        kind="reflex",
        pattern="open dashboard",
        ops=["open https://web.example.com"],
        scope_type="web",
        status="active",
        confidence=0.9,
    )
    store.upsert_action_knowledge(
        kind="reflex",
        pattern="open dashboard",
        ops=["open https://app.example.com"],
        scope_type="app",
        app_name="brave-browser",
        status="active",
        confidence=0.85,
    )
    router = ReflexRouter(memory_store=store, min_confidence=0.8)

    # Exact app match wins over web and global
    m_app = router.route("open dashboard", app_name="brave-browser", window_title="Brave")
    assert m_app is not None
    assert m_app.ops == ["open https://app.example.com"]
    assert m_app.scope_type == "app"

    # Web scope fires inside any browser even when app_name isn't github.com
    m_web = router.route("open dashboard", app_name="firefox", window_title="Mozilla Firefox")
    assert m_web is not None
    assert m_web.ops == ["open https://web.example.com"]
    assert m_web.scope_type == "web"

    # Non-browser ambiguous context skips web scope and falls through to global
    m_global = router.route("open dashboard", app_name="gnome-terminal", window_title="Terminal")
    assert m_global is not None
    assert m_global.ops == ["open https://global.example.com"]
    assert m_global.scope_type == "global"
    assert is_browser_context("firefox", "Mozilla Firefox") is True
    assert is_browser_context("code", "Visual Studio Code") is False


def test_safe_slot_compiler_and_security_rejections(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.upsert_user_alias(
        alias_key="my_github_profile",
        value="https://github.com/fixture_user",
        alias_type="profile",
        source="user_taught",
    )
    store.upsert_action_knowledge(
        kind="reflex",
        pattern="open my {repo} repo",
        trigger_template="open my {repo} repo",
        ops=["open {my_github_profile}/{repo}"],
        scope_type="web",
        status="active",
        source="user_taught",
        confidence=0.95,
    )
    router = ReflexRouter(memory_store=store, min_confidence=0.8)

    match = router.route("open my AuraStage repo", app_name="gnome-terminal", window_title="Terminal")
    assert match is not None
    assert match.ops == ["open https://github.com/fixture_user/AuraStage"]
    assert match.slots == {"repo": "AuraStage"}

    # Unsafe schemes and path traversal / shell injection must be rejected
    assert is_safe_url("javascript:alert(1)") is False
    assert is_safe_url("file:///etc/passwd") is False
    assert is_safe_url("https://github.com/fixture_user/AuraStage") is True
    assert router.route("open my ../../etc/passwd repo") is None
    assert router.route("open my foo;rm -rf / repo") is None

    # Literal regex metacharacters are escaped (no arbitrary regex execution)
    rx, slots = compile_trigger_template("open c++ {repo} repo")
    assert slots == ("repo",)
    assert rx.match("open c++ demo repo") is not None
    assert rx.match("open cxxxxx demo repo") is None


def test_pahf_pre_action_clarification_and_aliases_file_seed(tmp_path: Path) -> None:
    seed_file = tmp_path / "aliases.json"
    seed_file.write_text(
        json.dumps({"my_portfolio": "https://portfolio.example.com"}),
        encoding="utf-8",
    )
    store = _make_store(tmp_path, aliases_path=seed_file)
    assert store.get_user_alias("my_portfolio")["value"] == "https://portfolio.example.com"

    # Ambiguous / unresolved personal reference emits concise monochrome clarification
    clar = detect_personal_alias_ambiguity("open my github page", store=store)
    assert clar is not None
    assert clar["type"] == "clarification_request"
    assert clar["alias_key"] == "my_github_profile"

    # Once user supplies answer, ambiguity disappears
    store.upsert_user_alias(
        alias_key="my_github_profile",
        value="https://github.com/fixture_user",
        alias_type="profile",
        source="user_taught",
    )
    assert detect_personal_alias_ambiguity("open my github page", store=store) is None


def test_takeover_capture_skips_excluded_apps_passwords_and_pixels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _make_store(tmp_path)
    monkeypatch.setenv("YOO_EXCLUDED_APPS", "keepassxc,secretvault")

    res_ex = record_takeover_delta(
        instruction="copy item",
        attempted_action="click 120 340",
        app_name="KeePassXC",
        window_title="Passwords - KeePassXC",
        store=store,
    )
    assert res_ex["skipped"] is True
    assert res_ex["reason"] == "excluded_app"

    res_pw = record_takeover_delta(
        instruction="enter credentials",
        attempted_action="type secret",
        app_name="firefox",
        window_title="Login Password - Example",
        store=store,
    )
    assert res_pw["skipped"] is True
    assert res_pw["reason"] == "password_context"

    res_ok = record_takeover_delta(
        instruction="open my docs",
        attempted_action="click 450 670",
        app_name="firefox",
        window_title="Mozilla Firefox",
        user_url="https://docs.example.com/guide",
        store=store,
    )
    assert res_ok["ok"] is True
    entry = res_ok["entry"]
    assert entry is not None
    assert "450" not in entry["reason"]
    assert "670" not in entry["reason"]
    assert entry["ops"] == ["open https://docs.example.com/guide"]

    safe_ok, safe_reason = validate_learned_rule(rule_text="click 120 340 on button", ops=["click 120 340"])
    assert safe_ok is False
    assert safe_reason == "contains_raw_pixel_coordinates"


def test_slow_success_quarantine_promote_demote_and_changelog(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    registry = SkillRegistry(
        bundled_dir=tmp_path / "bundled",
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    ep = store.record_episode(
        instruction="open fixture docs page",
        mode="drive",
        os_profile="linux",
        initial_app="firefox",
        initial_window="Mozilla Firefox",
        active_skill_ids=[],
        applied_lesson_ids=[],
        started_at=100.0,
        ended_at=109.0,
        verified_ok=True,
        steps=[
            {"command": "open https://docs.example.com/start", "op": "open", "verified": True},
            {"command": "wait 300", "op": "wait", "verified": True},
            {"command": "open https://docs.example.com/guide", "op": "open", "verified": True},
        ],
    )
    assert should_reflect(ep) is True

    ref = asyncio.run(reflect_on_episode(ep["id"], store=store, registry=registry))
    assert ref["ok"] is True
    assert ref["signal"] == "self_slow_success"
    rule = ref["knowledge"]
    assert rule["status"] == "candidate"  # NOT immediately active

    # Not routed while candidate
    router = ReflexRouter(memory_store=store, min_confidence=0.6)
    assert router.route("open fixture docs page", app_name="firefox") is None

    # 2 verified hits promote candidate -> active
    store.record_knowledge_outcome(rule["id"], succeeded=True)
    mid = store.get_action_knowledge(rule["id"])
    assert mid["status"] == "candidate"
    store.record_knowledge_outcome(rule["id"], succeeded=True)
    promoted = store.get_action_knowledge(rule["id"])
    assert promoted["status"] == "active"
    assert promoted["helpful_count"] == 2

    # Repeated failures auto-demote to disabled
    for _ in range(3):
        store.record_knowledge_outcome(rule["id"], succeeded=False)
    demoted = store.get_action_knowledge(rule["id"])
    assert demoted["status"] == "disabled"
    assert demoted["harmful_count"] == 3

    actions = {c["action"] for c in store.list_knowledge_changelog(rule_id=rule["id"])}
    assert {"ADD", "PROMOTE", "DEMOTE"}.issubset(actions)


def test_deterministic_ace_curator_supersedes_without_context_collapse(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    unrelated = curate_knowledge_delta(
        op_type="ADD",
        payload={
            "kind": "reflex",
            "pattern": "open mail",
            "trigger_template": "open mail",
            "ops": ["open https://mail.example.com"],
            "scope_type": "web",
            "status": "active",
            "source": "user_taught",
        },
        store=store,
    )["entry"]
    old_rule = curate_knowledge_delta(
        op_type="ADD",
        payload={
            "kind": "reflex",
            "pattern": "open tracker",
            "trigger_template": "open tracker",
            "ops": ["open https://old.tracker.example.com"],
            "scope_type": "web",
            "status": "active",
            "source": "user_taught",
        },
        store=store,
    )["entry"]
    new_rule = curate_knowledge_delta(
        op_type="SUPERSEDE",
        payload={
            "kind": "reflex",
            "pattern": "open tracker",
            "trigger_template": "open tracker",
            "ops": ["open https://new.tracker.example.com"],
            "scope_type": "web",
            "status": "active",
            "source": "user_taught",
        },
        store=store,
    )["entry"]

    assert store.get_action_knowledge(old_rule["id"])["status"] == "disabled"
    assert new_rule["supersedes_id"] == old_rule["id"]
    assert store.get_action_knowledge(unrelated["id"])["status"] == "active"

    # Rollback restores old_rule and disables new_rule
    rb = store.rollback_knowledge(new_rule["id"], reason="wrong url")
    assert rb is not None
    assert store.get_action_knowledge(new_rule["id"])["status"] == "disabled"
    assert store.get_action_knowledge(old_rule["id"])["status"] == "active"


def test_tier1_safety_guard_blocks_unsafe_learned_reflex(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    guard = TwoTierSafetyGuard(memory_store=store)
    verdict = guard.check_tier1("shell", text="rm -rf /")
    assert verdict.allowed is False
    # teach_rule also rejects destructive commands deterministically
    res = teach_rule(
        scope_key="terminal",
        rule_text="run rm -rf / to clean disk",
        right_action="shell rm -rf /",
        store=store,
        persist_to_skill_md=False,
    )
    assert res["ok"] is False
    assert res["blocked"] is True


def test_trace2skill_consolidation_proposes_diffs_without_overwriting(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    registry = SkillRegistry(
        bundled_dir=tmp_path / "bundled",
        installed_dir=tmp_path / "installed",
        learned_dir=tmp_path / "learned",
    )
    store.record_episode(
        instruction="open repo issues on github.com",
        mode="drive",
        os_profile="linux",
        initial_app="firefox",
        initial_window="github.com",
        active_skill_ids=[],
        applied_lesson_ids=[],
        started_at=1.0,
        ended_at=10.0,
        verified_ok=False,
        steps=[{"command": "click issues", "op": "click", "verified": False}],
    )
    out = consolidate_skills(store=store, registry=registry, limit=20)
    assert out["ok"] is True
    assert out["proposal_count"] >= 1
    assert all(p["applied"] is False for p in out["proposals"])
    assert not list((tmp_path / "learned").glob("*.md"))


def test_reflex_router_latency_benchmark(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    store.upsert_user_alias(
        alias_key="my_github_profile",
        value="https://github.com/fixture_user",
        alias_type="profile",
        source="user_taught",
    )
    for idx in range(25):
        store.upsert_action_knowledge(
            kind="reflex",
            pattern=f"open fixture_{idx} {{repo}} repo",
            trigger_template=f"open fixture_{idx} {{repo}} repo",
            ops=[f"open {{my_github_profile}}/{{repo}}"],
            scope_type="web",
            status="active",
            source="user_taught",
            confidence=0.95,
        )
    router = ReflexRouter(memory_store=store, min_confidence=0.8)
    samples: list[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        m = router.route("open fixture_12 AuraStage repo", app_name="firefox", window_title="Firefox")
        samples.append((time.perf_counter() - t0) * 1000.0)
        assert m is not None
    samples.sort()
    p50 = statistics.median(samples)
    p95 = samples[int(len(samples) * 0.95)]
    print(f"\n[ReflexRouter benchmark] p50={p50:.3f}ms p95={p95:.3f}ms")
    assert p95 < 20.0
