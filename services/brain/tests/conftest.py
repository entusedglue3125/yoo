"""Global pytest isolation fixtures: prevent tests from touching live ~/.yoo/ state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from yoo_brain import config as config_mod
from yoo_brain import grounding as grounding_mod
from yoo_brain import memory as memory_mod
from yoo_brain import perception as perception_mod
from yoo_brain import server as server_mod
from yoo_brain import skills as skills_mod


@pytest.fixture(autouse=True)
def _isolate_yoo_user_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect ~/.yoo/.env, ~/.yoo/memory.db, and ~/.yoo/skills/{installed,learned}/ to tmp_path."""
    yoo_dir = tmp_path / ".yoo"
    env_path = yoo_dir / ".env"
    db_path = yoo_dir / "memory.db"
    installed_dir = yoo_dir / "skills" / "installed"
    learned_dir = yoo_dir / "skills" / "learned"
    yoo_dir.mkdir(parents=True, exist_ok=True)

    # Redirect module-level path constants across all brain modules that imported them
    for mod in (config_mod, memory_mod, skills_mod, server_mod, perception_mod, grounding_mod):
        if hasattr(mod, "YOO_DIR"):
            monkeypatch.setattr(mod, "YOO_DIR", yoo_dir)
    monkeypatch.setattr(config_mod, "ENV_FILE_PATH", env_path)
    monkeypatch.setattr(memory_mod, "MEMORY_DB_PATH", db_path)
    monkeypatch.setattr(skills_mod, "INSTALLED_SKILLS_DIR", installed_dir)
    monkeypatch.setattr(skills_mod, "LEARNED_SKILLS_DIR", learned_dir)

    # Isolate the live config_manager singleton in place (catches all modules holding a reference)
    cm = config_mod.config_manager
    monkeypatch.setattr(cm, "env_path", env_path)
    monkeypatch.setattr(cm, "use_keyring", False)
    monkeypatch.setattr(cm, "settings", config_mod.YooSettings())
    monkeypatch.setattr(cm, "_client", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # Isolate the live memory_store singleton in place and initialize a fresh temp SQLite DB
    ms = memory_mod.memory_store
    monkeypatch.setattr(ms, "db_path", db_path)
    ms._init_db()

    # Isolate the live skill_registry singleton in place
    sr = skills_mod.skill_registry
    monkeypatch.setattr(sr, "installed_dir", installed_dir)
    monkeypatch.setattr(sr, "learned_dir", learned_dir)
