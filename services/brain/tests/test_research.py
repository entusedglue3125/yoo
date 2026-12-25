"""Tests for parallel headless multi-step research runner, scratchpad notes, and verifier."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from yoo_brain.engine import FreefallEngine
from yoo_brain.line_parser import ParsedCommand
from yoo_brain.research import (
    is_github_research_intent,
    is_research_intent,
    resolve_github_username,
    run_research_task,
)
from yoo_brain.verifier import assess_task_completion, verify_action_with_inference


def test_research_intent_detection() -> None:
    assert is_research_intent("go into each of my repositories, read each README properly and tell me which is my best project")
    assert is_github_research_intent("read each README and compare my repos")
    assert is_research_intent("which is my best project on github?")
    assert not is_research_intent("open my github repos")
    assert not is_research_intent("scroll down")
    assert not is_research_intent("click save")


def test_resolve_github_username_sources(tmp_path: Path, monkeypatch) -> None:
    assert resolve_github_username("check github.com/octocat repos") == "octocat"
    assert resolve_github_username("check my repos", active_window="https://github.com/alice/demo - Brave") == "alice"

    skills_dir = tmp_path / "skills" / "learned"
    skills_dir.mkdir(parents=True)
    (skills_dir / "learned-site-github.md").write_text(
        '- Direct URL: https://github.com/entusedglue3125?tab=repositories\n',
        encoding="utf-8",
    )
    assert resolve_github_username("best project?", skills_dir=tmp_path / "skills") == "entusedglue3125"

    monkeypatch.setenv("YOO_GITHUB_USER", "envuser")
    assert resolve_github_username("best project?", skills_dir=tmp_path / "empty") == "envuser"


def test_run_research_parallel_skips_forks_and_archived() -> None:
    repos_payload = [
        {
            "name": "robotics-brain",
            "html_url": "https://github.com/demo/robotics-brain",
            "stargazers_count": 12,
            "language": "Python",
            "description": "Autonomous ROS2 navigation stack",
            "pushed_at": "2026-12-01T00:00:00Z",
            "default_branch": "main",
            "fork": False,
            "archived": False,
        },
        {
            "name": "rst-project",
            "html_url": "https://github.com/demo/rst-project",
            "stargazers_count": 2,
            "language": "Rust",
            "description": "Fast CLI tool",
            "pushed_at": "2026-11-01T00:00:00Z",
            "default_branch": "master",
            "fork": False,
            "archived": False,
        },
        {
            "name": "some-fork",
            "fork": True,
            "archived": False,
            "default_branch": "main",
        },
        {
            "name": "old-archived",
            "fork": False,
            "archived": True,
            "default_branch": "main",
        },
    ]

    in_flight = 0
    max_in_flight = 0
    progress_events: list[str] = []

    async def fake_fetcher(url: str, **kwargs):
        nonlocal in_flight, max_in_flight
        if "api.github.com/users/demo/repos" in url:
            return {"ok": True, "status_code": 200, "content": json.dumps(repos_payload)}
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0.03)
            if "robotics-brain/HEAD/README.md" in url:
                return {"ok": True, "status_code": 200, "content": "# Robotics Brain\n" + ("A" * 5000)}
            if "rst-project/HEAD/README.rst" in url:
                return {"ok": True, "status_code": 200, "content": "RST Project\n===========\nFast Rust CLI."}
            return {"ok": False, "status_code": 404, "error": "Not found"}
        finally:
            in_flight -= 1

    async def fake_llm(prompt: str) -> str:
        assert "robotics-brain" in prompt and "rst-project" in prompt
        assert "some-fork" not in prompt and "old-archived" not in prompt
        assert "Skipped 1 fork(s) and 1 archived repo(s)" in prompt
        return "Top pick: robotics-brain — strongest README and ROS2 architecture."

    res = asyncio.run(
        run_research_task(
            "read each README and tell me which is my best project",
            github_user="demo",
            fetcher=fake_fetcher,
            llm=fake_llm,
            progress_cb=lambda msg: progress_events.append(msg),
        )
    )

    assert res["ok"] is True
    assert res["verified"] is True
    assert res["method"] == "research_synthesis"
    assert res["skipped_forks"] == 1
    assert res["skipped_archived"] == 1
    assert set(res["notes"].keys()) == {"robotics-brain", "rst-project"}
    # README capped ~4 KB
    assert len(res["notes"]["robotics-brain"]["readme_excerpt"].encode("utf-8")) <= 4120
    # README.rst fallback worked
    assert "Fast Rust CLI" in res["notes"]["rst-project"]["readme_excerpt"]
    # Parallel execution occurred
    assert max_in_flight >= 2
    assert any("Read README: robotics-brain" in p for p in progress_events)
    assert "robotics-brain" in res["answer"]


def test_run_research_rate_limit_fallback() -> None:
    async def rate_limited_fetcher(url: str, **kwargs):
        return {"ok": False, "status_code": 403, "error": "API rate limit exceeded"}

    res = asyncio.run(
        run_research_task(
            "compare my repos",
            github_user="demo",
            fetcher=rate_limited_fetcher,
        )
    )
    assert res["ok"] is False
    assert res["verified"] is False
    assert res["fallback_to_browser"] is True
    assert "rate limit" in res["error"].lower()


def test_engine_scratchpad_survives_past_six_steps_and_verifier_accepts_answer() -> None:
    from yoo_brain.safety import safety_controller

    safety_controller.reset()
    eng = FreefallEngine()
    for i in range(1, 9):
        asyncio.run(
            eng.execute_command(
                ParsedCommand(raw=f'note "repo-{i}" "summary-{i}"', op="note", args={"key": f"repo-{i}", "text": f"summary-{i}"}),
                mode="drive",
            )
        )
    assert len(eng._turn_notes) == 8
    assert eng._turn_notes["repo-1"] == "summary-1"

    eng._turn_sources.append("https://api.github.com/users/demo/repos")
    ans_res = asyncio.run(
        eng.execute_command(
            ParsedCommand(raw='answer "Top pick is repo-1"', op="answer", args={"text": "Top pick is repo-1"}),
            mode="drive",
        )
    )
    assert ans_res["ok"] is True
    assert ans_res["done"] is True
    assert ans_res["method"] == "research_synthesis"
    assert len(ans_res["notes"]) == 8

    ver = asyncio.run(
        verify_action_with_inference(
            instruction="which is my best project",
            action_desc='answer "Top pick is repo-1"',
            op="answer",
            mode="drive",
            action_result=ans_res,
            before_frame=None,
            before_obs=None,
            after_frame=None,
            after_obs=None,
        )
    )
    assert ver.verified is True
    assert ver.method == "research_synthesis"

    assessment = asyncio.run(
        assess_task_completion(
            instruction="which is my best project",
            mode="drive",
            steps=[{"command": "answer", "op": "answer", "verified": True, "result": ans_res, "verification": ver.to_dict()}],
            final_frame=None,
            final_obs=None,
        )
    )
    assert assessment.satisfied is True
    assert assessment.method == "research_synthesis"


def test_engine_run_task_routes_research_before_gui_loop() -> None:
    eng = FreefallEngine()
    fake_res = {
        "ok": True,
        "verified": True,
        "method": "research_synthesis",
        "answer": "Top pick: demo-proj",
        "sources": ["https://api.github.com/users/demo/repos"],
        "notes": {"demo-proj": {"stars": 5}},
        "count": 1,
    }
    with (
        patch.object(eng, "run_research", AsyncMock(return_value=fake_res)) as mock_research,
        patch.object(eng, "_capture_page_inference", AsyncMock()) as mock_capture,
    ):
        out = asyncio.run(
            eng.run_task(
                "go into each of my repositories, read each README properly and tell me which is my best project",
                mode_override="drive",
            )
        )
    assert mock_research.await_count == 1
    assert mock_capture.await_count == 0
    assert out["ok"] is True
    assert out["verified"] is True
    assert out["source"] == "research_synthesis"
    assert out["answer"] == "Top pick: demo-proj"
