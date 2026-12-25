"""Local SQLite persistent memory for episodes, step traces, learned lessons, and skill state."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

from yoo_brain.config import YOO_DIR, config_manager
from yoo_brain.environment import extract_domain_hint
from yoo_brain.safety import classify_action_risk

MEMORY_DB_PATH = YOO_DIR / "memory.db"
ALIASES_FILE_PATH = YOO_DIR / "aliases.json"
MAX_EPISODES = 500
_PASSWORD_HINT_RE = re.compile(r"\b(password|passwd|passcode|pin|secret|api[_\s-]?key|token|otp|cvv)\b", re.IGNORECASE)
_VALID_KNOWLEDGE_STATUSES = frozenset({"active", "candidate", "disabled", "needs_review"})
_VALID_SCOPE_TYPES = frozenset({"global", "web", "app"})
_VALID_KNOWLEDGE_SOURCES = frozenset(
    {"user_taught", "user_takeover", "self_error", "self_slow_success", "legacy", "reflection"}
)
_PROMOTION_CONFIRMATIONS = 2
_AUTO_DEMOTE_HARMFUL_COUNT = 3
_AUTO_DEMOTE_CONFIDENCE = 0.45
_LESSON_STOP_WORDS = frozenset(
    {
        "open",
        "directly",
        "url",
        "my",
        "the",
        "to",
        "on",
        "in",
        "use",
        "click",
        "go",
        "browser",
        "page",
        "tab",
        "app",
        "window",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "your",
        "when",
        "then",
        "you",
        "want",
        "please",
        "now",
        "just",
    }
)
_SECRET_KV_RE = re.compile(
    r"(\b(?:password|passwd|passcode|pin|secret|api[_\s-]?key|access[_\s-]?token|auth[_\s-]?token|token|otp|cvv)\b\s*[:=]\s*)([^\s,;'\"]+)",
    re.IGNORECASE,
)


def _redact_inline_secrets(text: str) -> str:
    """Redact inline key=value / key:value secrets from free-text knowledge fields."""
    if not text:
        return text
    return _SECRET_KV_RE.sub(r"\1[REDACTED_SECRET]", text)


def _redact_command_if_sensitive(command: str, op: str, target_label: str, active_window: str) -> str:
    """Prevent storing raw passwords or text typed into excluded apps inside memory.db."""
    lower_win = (active_window or "").lower()
    excluded = [a.lower() for a in config_manager.settings.excluded_apps if a.strip()]
    if op == "type":
        if any(app in lower_win for app in excluded):
            return 'type "[REDACTED_EXCLUDED_APP]"'
        if _PASSWORD_HINT_RE.search(target_label or "") or _PASSWORD_HINT_RE.search(lower_win):
            return 'type "[REDACTED_PASSWORD]"'
        decision = classify_action_risk(op, command, target_label)
        if decision.category == "password_entry":
            return 'type "[REDACTED_PASSWORD]"'
    return command[:500]


def _normalize_scope_key(scope_key: str) -> str:
    return re.sub(r"\s+", " ", (scope_key or "").strip().lower())[:80]


def _normalize_rule_sig(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()[:160]


class MemoryStore:
    """Thread-safe SQLite store backing Yoo's learning loop and skill library toggles."""

    def __init__(self, db_path: Path = MEMORY_DB_PATH, aliases_path: Path | None = None) -> None:
        self.db_path = db_path
        self.aliases_path = aliases_path if aliases_path is not None else ALIASES_FILE_PATH
        self._lock = threading.RLock()
        self._has_fts5 = False
        self._has_knowledge_fts5 = False
        self._has_aliases_fts5 = False
        self._knowledge_version = 0
        self._knowledge_listeners: list[Callable[[int], None]] = []
        self._init_db()
        if self.aliases_path and self.aliases_path.is_file():
            try:
                self.load_aliases_file(self.aliases_path)
            except Exception:
                pass

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS episodes (
                        id TEXT PRIMARY KEY,
                        instruction TEXT NOT NULL,
                        mode TEXT NOT NULL,
                        os_profile TEXT DEFAULT '',
                        initial_app TEXT DEFAULT '',
                        initial_window TEXT DEFAULT '',
                        active_skill_ids TEXT DEFAULT '[]',
                        applied_lesson_ids TEXT DEFAULT '[]',
                        started_at REAL NOT NULL,
                        ended_at REAL NOT NULL,
                        verified_ok INTEGER NOT NULL DEFAULT 0,
                        step_count INTEGER NOT NULL DEFAULT 0,
                        had_retries INTEGER NOT NULL DEFAULT 0,
                        user_feedback TEXT DEFAULT '',
                        correction_note TEXT DEFAULT '',
                        summary TEXT DEFAULT ''
                    );

                    CREATE TABLE IF NOT EXISTS episode_steps (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                        seq INTEGER NOT NULL,
                        command TEXT NOT NULL,
                        op TEXT NOT NULL,
                        target_label TEXT DEFAULT '',
                        verified INTEGER NOT NULL DEFAULT 0,
                        method TEXT DEFAULT '',
                        evidence TEXT DEFAULT '',
                        correction_hint TEXT DEFAULT '',
                        window_before TEXT DEFAULT '',
                        window_after TEXT DEFAULT '',
                        added_elements_json TEXT DEFAULT '[]',
                        removed_elements_json TEXT DEFAULT '[]',
                        latency_ms INTEGER DEFAULT 0
                    );

                    CREATE TABLE IF NOT EXISTS lessons (
                        id TEXT PRIMARY KEY,
                        scope_type TEXT NOT NULL,
                        scope_key TEXT NOT NULL,
                        trigger_pattern TEXT DEFAULT '',
                        wrong_action TEXT DEFAULT '',
                        right_action TEXT DEFAULT '',
                        rule_text TEXT NOT NULL,
                        rule_sig TEXT NOT NULL,
                        confidence REAL NOT NULL DEFAULT 0.6,
                        evidence_count INTEGER NOT NULL DEFAULT 1,
                        failure_count INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'candidate',
                        source TEXT NOT NULL DEFAULT 'reflection',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_lessons_scope ON lessons(scope_type, scope_key, status);
                    CREATE INDEX IF NOT EXISTS idx_episodes_started ON episodes(started_at DESC);

                    CREATE TABLE IF NOT EXISTS skill_state (
                        skill_id TEXT PRIMARY KEY,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        source_url TEXT DEFAULT '',
                        checksum TEXT DEFAULT '',
                        installed_at REAL NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS action_knowledge (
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

                    CREATE INDEX IF NOT EXISTS idx_action_knowledge_kind ON action_knowledge(kind, confidence DESC);
                    CREATE INDEX IF NOT EXISTS idx_action_knowledge_app ON action_knowledge(app_name, kind);

                    CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    INSERT OR IGNORE INTO metadata(key, value) VALUES ('knowledge_version', '0');

                    CREATE TABLE IF NOT EXISTS user_aliases (
                        alias_key TEXT PRIMARY KEY,
                        alias_type TEXT NOT NULL DEFAULT 'entity',
                        value TEXT NOT NULL,
                        scope_type TEXT NOT NULL DEFAULT 'global',
                        confidence REAL NOT NULL DEFAULT 0.9,
                        source TEXT NOT NULL DEFAULT 'user_taught',
                        updated_at REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_user_aliases_type ON user_aliases(alias_type, confidence DESC);

                    CREATE TABLE IF NOT EXISTS knowledge_changelog (
                        id TEXT PRIMARY KEY,
                        action TEXT NOT NULL,
                        rule_id TEXT NOT NULL,
                        old_json TEXT DEFAULT '',
                        new_json TEXT DEFAULT '',
                        reason TEXT DEFAULT '',
                        created_at REAL NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_knowledge_changelog_rule ON knowledge_changelog(rule_id, created_at DESC);
                    """
                )
                self._migrate_action_knowledge_columns(conn)
                self._mark_truncated_legacy_rows(conn)
                row = conn.execute(
                    "SELECT value FROM metadata WHERE key = 'knowledge_version'"
                ).fetchone()
                try:
                    self._knowledge_version = int(row["value"]) if row else 0
                except (TypeError, ValueError):
                    self._knowledge_version = 0
                try:
                    conn.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS lessons_fts USING fts5(
                            lesson_id UNINDEXED,
                            scope_key,
                            trigger_pattern,
                            rule_text
                        )
                        """
                    )
                    self._has_fts5 = True
                except sqlite3.OperationalError:
                    self._has_fts5 = False

                try:
                    conn.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS action_knowledge_fts USING fts5(
                            knowledge_id UNINDEXED,
                            kind,
                            pattern,
                            app_name,
                            target_label,
                            action_op,
                            reason
                        )
                        """
                    )
                    self._has_knowledge_fts5 = True
                except sqlite3.OperationalError:
                    self._has_knowledge_fts5 = False

                try:
                    conn.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS user_aliases_fts USING fts5(
                            alias_key UNINDEXED,
                            alias_type,
                            value
                        )
                        """
                    )
                    self._has_aliases_fts5 = True
                except sqlite3.OperationalError:
                    self._has_aliases_fts5 = False

    def _migrate_action_knowledge_columns(self, conn: sqlite3.Connection) -> None:
        """Idempotently add 4-stage procedural learning columns to action_knowledge."""
        existing = {
            str(r["name"])
            for r in conn.execute("PRAGMA table_info(action_knowledge)").fetchall()
        }
        migrations: tuple[tuple[str, str], ...] = (
            ("ops_json", "TEXT DEFAULT '[]'"),
            ("scope_type", "TEXT DEFAULT 'global'"),
            ("trigger_template", "TEXT DEFAULT ''"),
            ("slot_schema_json", "TEXT DEFAULT '{}'"),
            ("status", "TEXT DEFAULT 'active'"),
            ("source", "TEXT DEFAULT 'legacy'"),
            ("helpful_count", "INTEGER NOT NULL DEFAULT 0"),
            ("harmful_count", "INTEGER NOT NULL DEFAULT 0"),
            ("evidence_count", "INTEGER NOT NULL DEFAULT 1"),
            ("supersedes_id", "TEXT DEFAULT NULL"),
            ("post_condition_json", "TEXT DEFAULT '{}'"),
        )
        for col, ddl in migrations:
            if col not in existing:
                conn.execute(f"ALTER TABLE action_knowledge ADD COLUMN {col} {ddl}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_action_knowledge_status ON action_knowledge(status, scope_type, confidence DESC)"
        )

    def _mark_truncated_legacy_rows(self, conn: sqlite3.Connection) -> None:
        """Quarantine legacy rows whose action_op was clipped at exactly 48 chars."""
        rows = conn.execute(
            """
            SELECT * FROM action_knowledge
            WHERE LENGTH(COALESCE(action_op, '')) = 48
              AND (ops_json IS NULL OR ops_json = '' OR ops_json = '[]')
              AND COALESCE(status, 'active') = 'active'
            """
        ).fetchall()
        now = time.time()
        for r in rows:
            old_dict = dict(r)
            conn.execute(
                "UPDATE action_knowledge SET status = 'needs_review', updated_at = ? WHERE id = ?",
                (now, old_dict["id"]),
            )
            new_dict = {**old_dict, "status": "needs_review", "updated_at": now}
            self._append_changelog(
                conn,
                action="DEMOTE",
                rule_id=str(old_dict["id"]),
                old_obj=old_dict,
                new_obj=new_dict,
                reason="Legacy truncated action_op (len==48) quarantined as needs_review",
            )

    def _append_changelog(
        self,
        conn: sqlite3.Connection,
        *,
        action: str,
        rule_id: str,
        old_obj: dict[str, Any] | None,
        new_obj: dict[str, Any] | None,
        reason: str = "",
    ) -> str:
        cid = f"chg_{uuid.uuid4().hex[:10]}"
        conn.execute(
            """
            INSERT INTO knowledge_changelog(id, action, rule_id, old_json, new_json, reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                (action or "UPDATE").strip().upper()[:24],
                str(rule_id or "")[:80],
                json.dumps(old_obj, sort_keys=True, default=str) if old_obj is not None else "",
                json.dumps(new_obj, sort_keys=True, default=str) if new_obj is not None else "",
                _redact_inline_secrets((reason or "").strip())[:400],
                time.time(),
            ),
        )
        return cid

    def _sync_alias_fts(self, conn: sqlite3.Connection, alias_key: str, alias_type: str, value: str) -> None:
        if not self._has_aliases_fts5:
            return
        conn.execute("DELETE FROM user_aliases_fts WHERE alias_key = ?", (alias_key,))
        conn.execute(
            "INSERT INTO user_aliases_fts(alias_key, alias_type, value) VALUES (?, ?, ?)",
            (alias_key, alias_type, value),
        )

    def _remove_alias_fts(self, conn: sqlite3.Connection, alias_key: str) -> None:
        if not self._has_aliases_fts5:
            return
        conn.execute("DELETE FROM user_aliases_fts WHERE alias_key = ?", (alias_key,))

    def _sync_fts(self, conn: sqlite3.Connection, lesson_id: str, scope_key: str, trigger_pattern: str, rule_text: str) -> None:
        if not self._has_fts5:
            return
        conn.execute("DELETE FROM lessons_fts WHERE lesson_id = ?", (lesson_id,))
        conn.execute(
            "INSERT INTO lessons_fts(lesson_id, scope_key, trigger_pattern, rule_text) VALUES (?, ?, ?, ?)",
            (lesson_id, scope_key, trigger_pattern, rule_text),
        )

    def _remove_fts(self, conn: sqlite3.Connection, lesson_id: str) -> None:
        if not self._has_fts5:
            return
        conn.execute("DELETE FROM lessons_fts WHERE lesson_id = ?", (lesson_id,))

    def _sync_knowledge_fts(
        self,
        conn: sqlite3.Connection,
        entry_id: str,
        kind: str,
        pattern: str,
        app_name: str,
        target_label: str,
        action_op: str,
        reason: str,
    ) -> None:
        if not self._has_knowledge_fts5:
            return
        conn.execute("DELETE FROM action_knowledge_fts WHERE knowledge_id = ?", (entry_id,))
        conn.execute(
            """
            INSERT INTO action_knowledge_fts(
                knowledge_id, kind, pattern, app_name, target_label, action_op, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (entry_id, kind, pattern, app_name, target_label, action_op, reason),
        )

    def _remove_knowledge_fts(self, conn: sqlite3.Connection, entry_id: str) -> None:
        if not self._has_knowledge_fts5:
            return
        conn.execute("DELETE FROM action_knowledge_fts WHERE knowledge_id = ?", (entry_id,))

    @property
    def knowledge_version(self) -> int:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT value FROM metadata WHERE key = 'knowledge_version'"
                ).fetchone()
                if row is not None:
                    try:
                        self._knowledge_version = int(row["value"])
                    except (TypeError, ValueError):
                        pass
            return self._knowledge_version

    def register_knowledge_listener(self, cb: Callable[[int], None]) -> None:
        with self._lock:
            if cb not in self._knowledge_listeners:
                self._knowledge_listeners.append(cb)

    def unregister_knowledge_listener(self, cb: Callable[[int], None]) -> None:
        with self._lock:
            if cb in self._knowledge_listeners:
                self._knowledge_listeners.remove(cb)

    def _notify_knowledge_changed(self) -> None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT value FROM metadata WHERE key = 'knowledge_version'"
                ).fetchone()
                cur_ver = 0
                if row is not None:
                    try:
                        cur_ver = int(row["value"])
                    except (TypeError, ValueError):
                        cur_ver = self._knowledge_version
                version = max(cur_ver, self._knowledge_version) + 1
                conn.execute(
                    """
                    INSERT INTO metadata(key, value) VALUES ('knowledge_version', ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (str(version),),
                )
            self._knowledge_version = version
            listeners = list(self._knowledge_listeners)
        for cb in listeners:
            try:
                cb(version)
            except Exception:
                pass

    @staticmethod
    def _decode_knowledge_row(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        raw_ops = d.get("ops_json") or "[]"
        try:
            ops = json.loads(raw_ops) if isinstance(raw_ops, str) else list(raw_ops)
            if not isinstance(ops, list):
                ops = []
        except Exception:
            ops = []
        d["ops"] = [str(o) for o in ops if str(o).strip()]
        raw_slots = d.get("slot_schema_json") or "{}"
        try:
            slots = json.loads(raw_slots) if isinstance(raw_slots, str) else dict(raw_slots)
            if not isinstance(slots, dict):
                slots = {}
        except Exception:
            slots = {}
        d["slot_schema"] = slots
        raw_post = d.get("post_condition_json") or "{}"
        try:
            post = json.loads(raw_post) if isinstance(raw_post, str) else dict(raw_post)
            if not isinstance(post, dict):
                post = {}
        except Exception:
            post = {}
        d["post_condition"] = post
        if not d.get("scope_type"):
            d["scope_type"] = "global"
        if not d.get("status"):
            d["status"] = "active"
        if not d.get("source"):
            d["source"] = "legacy"
        return d

    def upsert_action_knowledge(
        self,
        *,
        kind: str,
        pattern: str,
        app_name: str = "",
        target_label: str = "",
        action_op: str = "",
        outcome: str = "",
        confidence: float = 0.8,
        reason: str = "",
        entry_id: str | None = None,
        ops: list[str] | None = None,
        scope_type: str = "global",
        trigger_template: str = "",
        slot_schema: dict[str, Any] | None = None,
        status: str | None = None,
        source: str = "legacy",
        supersedes_id: str | None = None,
        post_condition: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert or update an action_knowledge entry (playbook, reflex, forbidden, failure_signature)."""
        clean_kind = (kind or "").strip().lower()[:40]
        if not clean_kind:
            raise ValueError("action_knowledge kind cannot be empty.")
        clean_app = (app_name or "").strip()[:120]
        clean_target = (target_label or "").strip()[:200]
        clean_ops = [
            _redact_inline_secrets(str(o).strip())
            for o in (ops or [])
            if str(o).strip()
        ]
        # Keep full action_op untruncated (up to 1000 chars for backward compat).
        raw_op_str = (action_op or "").strip()
        if not raw_op_str and clean_ops:
            raw_op_str = "\n".join(clean_ops)
        clean_op = _redact_inline_secrets(raw_op_str)[:1000]
        if not clean_ops and clean_op:
            clean_ops = [line.strip() for line in clean_op.splitlines() if line.strip()]
        clean_outcome = (outcome or "").strip()[:64]
        clean_pattern = _redact_inline_secrets(
            _redact_command_if_sensitive((pattern or "").strip(), clean_op, clean_target, clean_app)
        )
        if not clean_pattern:
            raise ValueError("action_knowledge pattern cannot be empty.")
        clean_reason = _redact_inline_secrets(
            _redact_command_if_sensitive((reason or "").strip(), clean_op, clean_target, clean_app)
        )[:400]
        clean_scope = (scope_type or "global").strip().lower()
        if clean_scope not in _VALID_SCOPE_TYPES:
            clean_scope = "global"
        clean_template = (trigger_template or "").strip()[:240]
        clean_slot_schema = dict(slot_schema) if isinstance(slot_schema, dict) else {}
        clean_post_cond = dict(post_condition) if isinstance(post_condition, dict) else {}
        clean_source = (source or "legacy").strip().lower()
        if clean_source not in _VALID_KNOWLEDGE_SOURCES:
            clean_source = "legacy"
        clean_status = (status or "active").strip().lower() if status else None
        if clean_status is not None and clean_status not in _VALID_KNOWLEDGE_STATUSES:
            clean_status = "candidate"
        conf = max(0.0, min(1.0, float(confidence)))
        now = time.time()

        ops_json_str = json.dumps(clean_ops)
        slot_json_str = json.dumps(clean_slot_schema, sort_keys=True)
        post_json_str = json.dumps(clean_post_cond, sort_keys=True)

        with self._lock:
            with self._connect() as conn:
                existing = None
                if entry_id:
                    existing = conn.execute(
                        "SELECT * FROM action_knowledge WHERE id = ? LIMIT 1",
                        (entry_id,),
                    ).fetchone()
                elif supersedes_id:
                    existing = None
                elif clean_template:
                    existing = conn.execute(
                        """
                        SELECT * FROM action_knowledge
                        WHERE LOWER(kind) = ?
                          AND LOWER(trigger_template) = ?
                          AND LOWER(scope_type) = ?
                          AND LOWER(app_name) = ?
                          AND status != 'disabled'
                        LIMIT 1
                        """,
                        (clean_kind, clean_template.lower(), clean_scope, clean_app.lower()),
                    ).fetchone()
                else:
                    existing = conn.execute(
                        """
                        SELECT * FROM action_knowledge
                        WHERE LOWER(kind) = ?
                          AND LOWER(pattern) = ?
                          AND LOWER(app_name) = ?
                          AND LOWER(target_label) = ?
                          AND LOWER(action_op) = ?
                        LIMIT 1
                        """,
                        (
                            clean_kind,
                            clean_pattern.lower(),
                            clean_app.lower(),
                            clean_target.lower(),
                            clean_op.lower(),
                        ),
                    ).fetchone()

                if existing is not None:
                    old_dict = self._decode_knowledge_row(existing)
                    eid = str(existing["id"])
                    new_status = clean_status or str(existing["status"] or "active")
                    new_ev = int(existing["evidence_count"] or 1) + 1
                    new_conf = round(max(float(existing["confidence"] or 0.0), conf), 3)
                    conn.execute(
                        """
                        UPDATE action_knowledge
                        SET kind = ?, pattern = ?, app_name = ?, target_label = ?,
                            action_op = ?, outcome = ?, confidence = ?, reason = ?,
                            ops_json = ?, scope_type = ?, trigger_template = ?,
                            slot_schema_json = ?, status = ?, source = ?,
                            evidence_count = ?, supersedes_id = COALESCE(?, supersedes_id),
                            post_condition_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            clean_kind,
                            clean_pattern,
                            clean_app,
                            clean_target,
                            clean_op,
                            clean_outcome or str(existing["outcome"] or ""),
                            new_conf,
                            clean_reason or str(existing["reason"] or ""),
                            ops_json_str,
                            clean_scope,
                            clean_template or str(existing["trigger_template"] or ""),
                            slot_json_str if clean_slot_schema else str(existing["slot_schema_json"] or "{}"),
                            new_status,
                            clean_source if clean_source != "legacy" else str(existing["source"] or "legacy"),
                            new_ev,
                            supersedes_id,
                            post_json_str if clean_post_cond else str(existing["post_condition_json"] or "{}"),
                            now,
                            eid,
                        ),
                    )
                    row = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (eid,)).fetchone()
                    result = self._decode_knowledge_row(row) if row else {}
                    self._append_changelog(
                        conn,
                        action="UPDATE",
                        rule_id=eid,
                        old_obj=old_dict,
                        new_obj=result,
                        reason=clean_reason or "Updated action_knowledge entry",
                    )
                else:
                    eid = entry_id or f"ak_{uuid.uuid4().hex[:10]}"
                    eff_status = clean_status or "active"
                    conn.execute(
                        """
                        INSERT INTO action_knowledge(
                            id, kind, pattern, app_name, target_label,
                            action_op, outcome, confidence, reason, updated_at,
                            ops_json, scope_type, trigger_template, slot_schema_json,
                            status, source, helpful_count, harmful_count,
                            evidence_count, supersedes_id, post_condition_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 1, ?, ?)
                        """,
                        (
                            eid,
                            clean_kind,
                            clean_pattern,
                            clean_app,
                            clean_target,
                            clean_op,
                            clean_outcome,
                            round(conf, 3),
                            clean_reason,
                            now,
                            ops_json_str,
                            clean_scope,
                            clean_template,
                            slot_json_str,
                            eff_status,
                            clean_source,
                            supersedes_id,
                            post_json_str,
                        ),
                    )
                    if supersedes_id:
                        old_sup = conn.execute(
                            "SELECT * FROM action_knowledge WHERE id = ? LIMIT 1",
                            (supersedes_id,),
                        ).fetchone()
                        if old_sup is not None:
                            old_sup_d = self._decode_knowledge_row(old_sup)
                            conn.execute(
                                "UPDATE action_knowledge SET status = 'disabled', updated_at = ? WHERE id = ?",
                                (now, supersedes_id),
                            )
                            self._append_changelog(
                                conn,
                                action="SUPERSEDE",
                                rule_id=str(supersedes_id),
                                old_obj=old_sup_d,
                                new_obj={**old_sup_d, "status": "disabled", "superseded_by": eid},
                                reason=f"Superseded by {eid}",
                            )
                    row = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (eid,)).fetchone()
                    result = self._decode_knowledge_row(row) if row else {}
                    self._append_changelog(
                        conn,
                        action="ADD",
                        rule_id=eid,
                        old_obj=None,
                        new_obj=result,
                        reason=clean_reason or f"Added {clean_kind} ({clean_source})",
                    )

                self._sync_knowledge_fts(
                    conn, eid, clean_kind, clean_pattern, clean_app, clean_target, clean_op, clean_reason
                )

        self._notify_knowledge_changed()
        return result

    def get_action_knowledge(self, entry_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM action_knowledge WHERE id = ? LIMIT 1", (entry_id,)).fetchone()
                return self._decode_knowledge_row(row) if row else None

    def update_knowledge_status(self, entry_id: str, status: str, reason: str = "") -> dict[str, Any] | None:
        st = (status or "").strip().lower()
        if st not in _VALID_KNOWLEDGE_STATUSES:
            raise ValueError(f"Invalid knowledge status: {status}")
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                existing = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (entry_id,)).fetchone()
                if existing is None:
                    return None
                old_dict = self._decode_knowledge_row(existing)
                old_st = str(old_dict.get("status") or "active")
                conn.execute(
                    "UPDATE action_knowledge SET status = ?, updated_at = ? WHERE id = ?",
                    (st, now, entry_id),
                )
                row = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (entry_id,)).fetchone()
                new_dict = self._decode_knowledge_row(row) if row else {}
                chg_action = "PROMOTE" if (st == "active" and old_st != "active") else ("DEMOTE" if st in {"disabled", "needs_review"} else "UPDATE")
                self._append_changelog(
                    conn,
                    action=chg_action,
                    rule_id=entry_id,
                    old_obj=old_dict,
                    new_obj=new_dict,
                    reason=reason or f"Status {old_st} -> {st}",
                )
        self._notify_knowledge_changed()
        return new_dict

    def record_knowledge_outcome(
        self,
        entry_id: str,
        *,
        succeeded: bool,
        reason: str = "",
        promote_threshold: int = _PROMOTION_CONFIRMATIONS,
    ) -> dict[str, Any] | None:
        """Attribute execution outcome to an action_knowledge rule with auto-promote & auto-demote."""
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                existing = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (entry_id,)).fetchone()
                if existing is None:
                    return None
                old_dict = self._decode_knowledge_row(existing)
                helpful = int(existing["helpful_count"] or 0)
                harmful = int(existing["harmful_count"] or 0)
                ev = int(existing["evidence_count"] or 1)
                conf = float(existing["confidence"] or 0.6)
                status = str(existing["status"] or "active")
                source = str(existing["source"] or "legacy")
                chg_action = "UPDATE"

                if succeeded:
                    helpful += 1
                    ev += 1
                    conf = min(0.99, conf + 0.08)
                    if status == "candidate" and helpful >= promote_threshold:
                        status = "active"
                        chg_action = "PROMOTE"
                else:
                    harmful += 1
                    conf = max(0.05, conf - 0.18)
                    if harmful >= _AUTO_DEMOTE_HARMFUL_COUNT and conf < _AUTO_DEMOTE_CONFIDENCE and source != "user_taught":
                        status = "disabled"
                        chg_action = "DEMOTE"

                conn.execute(
                    """
                    UPDATE action_knowledge
                    SET helpful_count = ?, harmful_count = ?, evidence_count = ?,
                        confidence = ?, status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (helpful, harmful, ev, round(conf, 3), status, now, entry_id),
                )
                row = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (entry_id,)).fetchone()
                new_dict = self._decode_knowledge_row(row) if row else {}
                self._append_changelog(
                    conn,
                    action=chg_action,
                    rule_id=entry_id,
                    old_obj=old_dict,
                    new_obj=new_dict,
                    reason=reason or ("Verified outcome succeeded" if succeeded else "Outcome failed / user undo"),
                )
        self._notify_knowledge_changed()
        return new_dict

    def rollback_knowledge(self, entry_id: str, reason: str = "User rollback") -> dict[str, Any] | None:
        """Disable a rule and restore its superseded predecessor if one exists."""
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                cur_row = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (entry_id,)).fetchone()
                if cur_row is None:
                    return None
                cur_dict = self._decode_knowledge_row(cur_row)
                conn.execute(
                    "UPDATE action_knowledge SET status = 'disabled', updated_at = ? WHERE id = ?",
                    (now, entry_id),
                )
                restored: dict[str, Any] | None = None
                sup_id = cur_dict.get("supersedes_id")
                if sup_id:
                    old_row = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (sup_id,)).fetchone()
                    if old_row is not None:
                        old_dict = self._decode_knowledge_row(old_row)
                        conn.execute(
                            "UPDATE action_knowledge SET status = 'active', updated_at = ? WHERE id = ?",
                            (now, sup_id),
                        )
                        restored_row = conn.execute("SELECT * FROM action_knowledge WHERE id = ?", (sup_id,)).fetchone()
                        restored = self._decode_knowledge_row(restored_row) if restored_row else None
                        self._append_changelog(
                            conn,
                            action="ROLLBACK",
                            rule_id=str(sup_id),
                            old_obj=old_dict,
                            new_obj=restored,
                            reason=f"Restored after rolling back {entry_id}: {reason}",
                        )
                self._append_changelog(
                    conn,
                    action="ROLLBACK",
                    rule_id=entry_id,
                    old_obj=cur_dict,
                    new_obj={**cur_dict, "status": "disabled"},
                    reason=reason,
                )
        self._notify_knowledge_changed()
        return {"ok": True, "disabled_id": entry_id, "restored": restored}

    def list_knowledge_changelog(self, rule_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        lim = max(1, min(500, int(limit)))
        with self._lock:
            with self._connect() as conn:
                if rule_id:
                    rows = conn.execute(
                        "SELECT * FROM knowledge_changelog WHERE rule_id = ? ORDER BY created_at DESC LIMIT ?",
                        (rule_id, lim),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM knowledge_changelog ORDER BY created_at DESC LIMIT ?",
                        (lim,),
                    ).fetchall()
        return [dict(r) for r in rows]

    # --- User Aliases (PAHF personal entity store) ---

    def upsert_user_alias(
        self,
        *,
        alias_key: str,
        value: str,
        alias_type: str = "entity",
        scope_type: str = "global",
        confidence: float = 0.95,
        source: str = "user_taught",
        allow_overwrite_user: bool = True,
    ) -> dict[str, Any]:
        """Insert or update a personal entity alias (e.g. my_github_profile, repo:yoo)."""
        clean_key = re.sub(r"\s+", "_", (alias_key or "").strip().lower())[:120]
        clean_val = _redact_inline_secrets((value or "").strip())[:500]
        if not clean_key or not clean_val:
            raise ValueError("alias_key and value are required.")
        clean_type = (alias_type or "entity").strip().lower()[:40]
        clean_scope = (scope_type or "global").strip().lower()
        if clean_scope not in _VALID_SCOPE_TYPES:
            clean_scope = "global"
        clean_source = (source or "user_taught").strip().lower()[:40]
        conf = max(0.0, min(1.0, float(confidence)))
        now = time.time()

        with self._lock:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT * FROM user_aliases WHERE alias_key = ? LIMIT 1",
                    (clean_key,),
                ).fetchone()
                if existing is not None and not allow_overwrite_user:
                    if str(existing["source"] or "") == "user_taught" and clean_source != "user_taught":
                        return dict(existing)
                conn.execute(
                    """
                    INSERT INTO user_aliases(alias_key, alias_type, value, scope_type, confidence, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(alias_key) DO UPDATE SET
                        alias_type = excluded.alias_type,
                        value = excluded.value,
                        scope_type = excluded.scope_type,
                        confidence = excluded.confidence,
                        source = excluded.source,
                        updated_at = excluded.updated_at
                    """,
                    (clean_key, clean_type, clean_val, clean_scope, round(conf, 3), clean_source, now),
                )
                self._sync_alias_fts(conn, clean_key, clean_type, clean_val)
                row = conn.execute("SELECT * FROM user_aliases WHERE alias_key = ?", (clean_key,)).fetchone()
                result = dict(row) if row else {}
        self._notify_knowledge_changed()
        return result

    def get_user_alias(self, alias_key: str) -> dict[str, Any] | None:
        clean_key = re.sub(r"\s+", "_", (alias_key or "").strip().lower())
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM user_aliases WHERE alias_key = ? LIMIT 1",
                    (clean_key,),
                ).fetchone()
                return dict(row) if row else None

    def lookup_user_aliases(self, query: str, *, alias_type: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
        """Look up matching aliases via exact key, FTS5, or LIKE fallback."""
        clean_q = (query or "").strip()
        lim = max(1, min(100, int(limit)))
        clean_type = (alias_type or "").strip().lower() or None
        with self._lock:
            with self._connect() as conn:
                if not clean_q:
                    if clean_type:
                        rows = conn.execute(
                            "SELECT * FROM user_aliases WHERE LOWER(alias_type) = ? ORDER BY confidence DESC, updated_at DESC LIMIT ?",
                            (clean_type, lim),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT * FROM user_aliases ORDER BY confidence DESC, updated_at DESC LIMIT ?",
                            (lim,),
                        ).fetchall()
                    return [self._decode_knowledge_row(r) for r in rows]

                norm_key = re.sub(r"\s+", "_", clean_q.lower())
                exact = conn.execute(
                    "SELECT * FROM user_aliases WHERE alias_key = ? LIMIT 1",
                    (norm_key,),
                ).fetchone()
                if exact is not None and (not clean_type or str(exact["alias_type"]).lower() == clean_type):
                    return [dict(exact)]

                if self._has_aliases_fts5:
                    tokens = re.findall(r"[a-zA-Z0-9_]+", clean_q)
                    if tokens:
                        fts_q = " ".join(f'"{t}"*' for t in tokens[:8])
                        try:
                            if clean_type:
                                rows = conn.execute(
                                    """
                                    SELECT ua.* FROM user_aliases_fts f
                                    JOIN user_aliases ua ON ua.alias_key = f.alias_key
                                    WHERE user_aliases_fts MATCH ? AND LOWER(ua.alias_type) = ?
                                    ORDER BY bm25(user_aliases_fts), ua.confidence DESC
                                    LIMIT ?
                                    """,
                                    (fts_q, clean_type, lim),
                                ).fetchall()
                            else:
                                rows = conn.execute(
                                    """
                                    SELECT ua.* FROM user_aliases_fts f
                                    JOIN user_aliases ua ON ua.alias_key = f.alias_key
                                    WHERE user_aliases_fts MATCH ?
                                    ORDER BY bm25(user_aliases_fts), ua.confidence DESC
                                    LIMIT ?
                                    """,
                                    (fts_q, lim),
                                ).fetchall()
                            if rows:
                                return [self._decode_knowledge_row(r) for r in rows]
                        except sqlite3.OperationalError:
                            pass

                like_pat = f"%{clean_q.lower()}%"
                if clean_type:
                    rows = conn.execute(
                        """
                        SELECT * FROM user_aliases
                        WHERE LOWER(alias_type) = ?
                          AND (LOWER(alias_key) LIKE ? OR LOWER(value) LIKE ?)
                        ORDER BY confidence DESC, updated_at DESC LIMIT ?
                        """,
                        (clean_type, like_pat, like_pat, lim),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM user_aliases
                        WHERE LOWER(alias_key) LIKE ? OR LOWER(value) LIKE ?
                        ORDER BY confidence DESC, updated_at DESC LIMIT ?
                        """,
                        (like_pat, like_pat, lim),
                    ).fetchall()
                return [dict(r) for r in rows]

    def list_user_aliases(self, alias_type: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.lookup_user_aliases("", alias_type=alias_type, limit=limit)

    def delete_user_alias(self, alias_key: str) -> bool:
        clean_key = re.sub(r"\s+", "_", (alias_key or "").strip().lower())
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM user_aliases WHERE alias_key = ?", (clean_key,))
                self._remove_alias_fts(conn, clean_key)
                deleted = cur.rowcount > 0
        if deleted:
            self._notify_knowledge_changed()
        return deleted

    def load_aliases_file(self, path: Path | None = None) -> int:
        """Idempotently seed user_aliases from an optional local JSON file (~/.yoo/aliases.json)."""
        target = Path(path) if path is not None else self.aliases_path
        if not target or not target.is_file():
            return 0
        raw = json.loads(target.read_text(encoding="utf-8"))
        count = 0
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, str):
                    self.upsert_user_alias(
                        alias_key=str(k),
                        value=v,
                        alias_type="repo" if str(k).lower().startswith("repo:") else "entity",
                        scope_type="global",
                        confidence=0.95,
                        source="aliases_file",
                        allow_overwrite_user=False,
                    )
                    count += 1
                elif isinstance(v, dict) and v.get("value"):
                    self.upsert_user_alias(
                        alias_key=str(k),
                        value=str(v["value"]),
                        alias_type=str(v.get("alias_type") or "entity"),
                        scope_type=str(v.get("scope_type") or "global"),
                        confidence=float(v.get("confidence", 0.95)),
                        source=str(v.get("source") or "aliases_file"),
                        allow_overwrite_user=False,
                    )
                    count += 1
        elif isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("alias_key") and item.get("value"):
                    self.upsert_user_alias(
                        alias_key=str(item["alias_key"]),
                        value=str(item["value"]),
                        alias_type=str(item.get("alias_type") or "entity"),
                        scope_type=str(item.get("scope_type") or "global"),
                        confidence=float(item.get("confidence", 0.95)),
                        source=str(item.get("source") or "aliases_file"),
                        allow_overwrite_user=False,
                    )
                    count += 1
        return count

    def hybrid_retrieve_context(
        self,
        query: str,
        *,
        wm_class: str = "",
        window_title: str = "",
        os_key: str = "",
        limit: int = 6,
    ) -> dict[str, list[dict[str, Any]]]:
        """Hybrid miss-path retrieval returning top-K aliases, knowledge bullets, and lessons."""
        aliases = self.lookup_user_aliases(query, limit=min(5, limit))
        knowledge = [
            e
            for e in self.search_action_knowledge(query, limit=limit * 2)
            if str(e.get("status") or "active") == "active"
        ][:limit]
        lessons = self.get_relevant_lessons(
            wm_class=wm_class,
            window_title=window_title,
            os_key=os_key,
            instruction=query,
            limit=limit,
        )
        return {
            "aliases": aliases,
            "knowledge": knowledge,
            "lessons": lessons,
        }

    def search_action_knowledge(
        self,
        query: str,
        kind: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Search action_knowledge using FTS5 when available, falling back to LIKE."""
        lim = max(1, min(200, int(limit)))
        clean_q = (query or "").strip()
        clean_kind = (kind or "").strip().lower() or None

        with self._lock:
            with self._connect() as conn:
                if not clean_q:
                    if clean_kind:
                        rows = conn.execute(
                            "SELECT * FROM action_knowledge WHERE LOWER(kind) = ? ORDER BY confidence DESC, updated_at DESC LIMIT ?",
                            (clean_kind, lim),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            "SELECT * FROM action_knowledge ORDER BY confidence DESC, updated_at DESC LIMIT ?",
                            (lim,),
                        ).fetchall()
                    return [self._decode_knowledge_row(r) for r in rows]

                if self._has_knowledge_fts5:
                    tokens = re.findall(r"[a-zA-Z0-9_]+", clean_q)
                    if tokens:
                        fts_query = " ".join(f'"{tok}"*' for tok in tokens[:12])
                        try:
                            if clean_kind:
                                rows = conn.execute(
                                    """
                                    SELECT ak.*
                                    FROM action_knowledge_fts f
                                    JOIN action_knowledge ak ON ak.id = f.knowledge_id
                                    WHERE action_knowledge_fts MATCH ? AND LOWER(ak.kind) = ?
                                    ORDER BY bm25(action_knowledge_fts), ak.confidence DESC
                                    LIMIT ?
                                    """,
                                    (fts_query, clean_kind, lim),
                                ).fetchall()
                            else:
                                rows = conn.execute(
                                    """
                                    SELECT ak.*
                                    FROM action_knowledge_fts f
                                    JOIN action_knowledge ak ON ak.id = f.knowledge_id
                                    WHERE action_knowledge_fts MATCH ?
                                    ORDER BY bm25(action_knowledge_fts), ak.confidence DESC
                                    LIMIT ?
                                    """,
                                    (fts_query, lim),
                                ).fetchall()
                            return [self._decode_knowledge_row(r) for r in rows]
                        except sqlite3.OperationalError:
                            pass

                like_pat = f"%{clean_q.lower()}%"
                if clean_kind:
                    rows = conn.execute(
                        """
                        SELECT * FROM action_knowledge
                        WHERE LOWER(kind) = ?
                          AND (
                              LOWER(pattern) LIKE ?
                              OR LOWER(app_name) LIKE ?
                              OR LOWER(target_label) LIKE ?
                              OR LOWER(action_op) LIKE ?
                              OR LOWER(reason) LIKE ?
                          )
                        ORDER BY confidence DESC, updated_at DESC
                        LIMIT ?
                        """,
                        (clean_kind, like_pat, like_pat, like_pat, like_pat, like_pat, lim),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM action_knowledge
                        WHERE LOWER(pattern) LIKE ?
                           OR LOWER(app_name) LIKE ?
                           OR LOWER(target_label) LIKE ?
                           OR LOWER(action_op) LIKE ?
                           OR LOWER(reason) LIKE ?
                        ORDER BY confidence DESC, updated_at DESC
                        LIMIT ?
                        """,
                        (like_pat, like_pat, like_pat, like_pat, like_pat, lim),
                    ).fetchall()
                return [dict(r) for r in rows]

    def list_action_knowledge(self, kind: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.search_action_knowledge("", kind=kind, limit=limit)

    def list_forbidden_patterns(self) -> list[dict[str, Any]]:
        """Return forbidden patterns and prior failure signatures for the safety guard."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM action_knowledge
                    WHERE LOWER(kind) IN ('forbidden', 'forbidden_pattern', 'failure_signature', 'failure')
                    ORDER BY confidence DESC, updated_at DESC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def list_reflex_playbooks(self, min_confidence: float = 0.8) -> list[dict[str, Any]]:
        """Return high-confidence active learned playbooks/reflex patterns."""
        thresh = max(0.0, min(1.0, float(min_confidence)))
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM action_knowledge
                    WHERE LOWER(kind) IN ('reflex', 'reflex_playbook', 'playbook')
                      AND COALESCE(status, 'active') = 'active'
                      AND confidence >= ?
                    ORDER BY confidence DESC, updated_at DESC
                    """,
                    (thresh,),
                ).fetchall()
        return [self._decode_knowledge_row(r) for r in rows]

    def delete_action_knowledge(self, entry_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM action_knowledge WHERE id = ?", (entry_id,))
                self._remove_knowledge_fts(conn, entry_id)
                deleted = cur.rowcount > 0
        if deleted:
            self._notify_knowledge_changed()
        return deleted

    def record_episode(
        self,
        *,
        instruction: str,
        mode: str,
        os_profile: str,
        initial_app: str,
        initial_window: str,
        active_skill_ids: list[str],
        applied_lesson_ids: list[str],
        started_at: float,
        ended_at: float,
        verified_ok: bool,
        steps: list[dict[str, Any]],
        summary: str = "",
        episode_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a finished task episode and its step verification trace."""
        eid = episode_id or uuid.uuid4().hex[:12]
        had_retries = any(not bool(s.get("verified", True)) for s in steps)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO episodes(
                        id, instruction, mode, os_profile, initial_app, initial_window,
                        active_skill_ids, applied_lesson_ids, started_at, ended_at,
                        verified_ok, step_count, had_retries, summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        instruction[:500],
                        mode,
                        os_profile[:160],
                        (initial_app or "")[:80],
                        (initial_window or "")[:160],
                        json.dumps(active_skill_ids),
                        json.dumps(applied_lesson_ids),
                        started_at,
                        ended_at,
                        1 if verified_ok else 0,
                        len(steps),
                        1 if had_retries else 0,
                        (summary or "")[:300],
                    ),
                )
                for idx, step in enumerate(steps, start=1):
                    ver = step.get("verification") or {}
                    diff = ver.get("diff") or {}
                    b_sum = step.get("before_inference") or ver.get("before_summary") or {}
                    a_sum = step.get("after_inference") or ver.get("after_summary") or {}
                    b_win = str(b_sum.get("active_window") or diff.get("before_window") or "")
                    a_win = str(a_sum.get("active_window") or diff.get("after_window") or "")
                    t_considered = b_sum.get("target_considered") or {}
                    target_label = str(t_considered.get("label") or "")
                    op = str(step.get("op") or "")
                    raw_cmd = str(step.get("command") or "")
                    safe_cmd = _redact_command_if_sensitive(raw_cmd, op, target_label, b_win or initial_window)
                    conn.execute(
                        """
                        INSERT INTO episode_steps(
                            episode_id, seq, command, op, target_label, verified, method,
                            evidence, correction_hint, window_before, window_after,
                            added_elements_json, removed_elements_json, latency_ms
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            eid,
                            idx,
                            safe_cmd,
                            op[:32],
                            target_label[:120],
                            1 if step.get("verified") else 0,
                            str(ver.get("method") or "")[:40],
                            str(ver.get("evidence") or "")[:300],
                            str(ver.get("correction_hint") or "")[:300],
                            b_win[:120],
                            a_win[:120],
                            json.dumps(list(diff.get("added_elements") or [])[:8]),
                            json.dumps(list(diff.get("removed_elements") or [])[:8]),
                            int(step.get("latency_ms", 0) or 0),
                        ),
                    )
                # Retention pruning: keep the most recent MAX_EPISODES episodes
                conn.execute(
                    """
                    DELETE FROM episodes
                    WHERE id IN (
                        SELECT id FROM episodes
                        ORDER BY started_at DESC
                        LIMIT -1 OFFSET ?
                    )
                    """,
                    (MAX_EPISODES,),
                )
        return self.get_episode(eid) or {"id": eid, "had_retries": had_retries, "verified_ok": verified_ok}

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,)).fetchone()
                if row is None:
                    return None
                ep = dict(row)
                ep["verified_ok"] = bool(ep["verified_ok"])
                ep["had_retries"] = bool(ep["had_retries"])
                ep["active_skill_ids"] = json.loads(ep.get("active_skill_ids") or "[]")
                ep["applied_lesson_ids"] = json.loads(ep.get("applied_lesson_ids") or "[]")
                s_rows = conn.execute(
                    "SELECT * FROM episode_steps WHERE episode_id = ? ORDER BY seq ASC",
                    (episode_id,),
                ).fetchall()
                steps: list[dict[str, Any]] = []
                for sr in s_rows:
                    sd = dict(sr)
                    sd["verified"] = bool(sd["verified"])
                    sd["added_elements"] = json.loads(sd.pop("added_elements_json", "[]") or "[]")
                    sd["removed_elements"] = json.loads(sd.pop("removed_elements_json", "[]") or "[]")
                    steps.append(sd)
                ep["steps"] = steps
                return ep

    def list_episodes(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM episodes ORDER BY started_at DESC LIMIT ?",
                    (max(1, min(100, limit)),),
                ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["verified_ok"] = bool(d["verified_ok"])
            d["had_retries"] = bool(d["had_retries"])
            d["active_skill_ids"] = json.loads(d.get("active_skill_ids") or "[]")
            d["applied_lesson_ids"] = json.loads(d.get("applied_lesson_ids") or "[]")
            out.append(d)
        return out

    def set_episode_feedback(self, episode_id: str, feedback: str, correction_note: str = "") -> dict[str, Any] | None:
        ep = self.get_episode(episode_id)
        if ep is None:
            return None
        fb = feedback.strip().lower()
        if fb not in {"positive", "negative", ""}:
            raise ValueError("feedback must be 'positive', 'negative', or empty.")
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "UPDATE episodes SET user_feedback = ?, correction_note = ? WHERE id = ?",
                    (fb, (correction_note or "").strip()[:800], episode_id),
                )
        for lid in ep.get("applied_lesson_ids") or []:
            self.record_lesson_outcome(lid, succeeded=(fb == "positive"))
        return self.get_episode(episode_id)

    def upsert_lesson(
        self,
        *,
        scope_type: str,
        scope_key: str,
        rule_text: str,
        trigger_pattern: str = "",
        wrong_action: str = "",
        right_action: str = "",
        confidence: float = 0.65,
        status: str = "candidate",
        source: str = "reflection",
    ) -> dict[str, Any]:
        """Insert or deduplicate/refine a learned lesson."""
        stype = scope_type.strip().lower()
        if stype not in {"os", "app", "site", "global"}:
            stype = "app"
        skey = _normalize_scope_key(scope_key)
        clean_rule = re.sub(r"\s+", " ", (rule_text or "").strip())[:500]
        if not clean_rule:
            raise ValueError("Lesson rule_text cannot be empty.")
        sig = _normalize_rule_sig(clean_rule)
        now = time.time()
        st = status if status in {"candidate", "active", "disabled"} else "candidate"
        conf = max(0.05, min(1.0, float(confidence)))

        with self._lock:
            with self._connect() as conn:
                existing = conn.execute(
                    """
                    SELECT * FROM lessons
                    WHERE scope_type = ? AND scope_key = ? AND rule_sig = ?
                    LIMIT 1
                    """,
                    (stype, skey, sig),
                ).fetchone()
                if existing is not None:
                    lid = str(existing["id"])
                    new_ev = int(existing["evidence_count"]) + 1
                    new_conf = min(0.99, max(float(existing["confidence"]), conf) + 0.08)
                    new_status = str(existing["status"])
                    if st == "active" or (new_status == "candidate" and new_ev >= 2):
                        new_status = "active"
                    conn.execute(
                        """
                        UPDATE lessons
                        SET confidence = ?, evidence_count = ?, status = ?,
                            wrong_action = COALESCE(NULLIF(?, ''), wrong_action),
                            right_action = COALESCE(NULLIF(?, ''), right_action),
                            trigger_pattern = COALESCE(NULLIF(?, ''), trigger_pattern),
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            round(new_conf, 3),
                            new_ev,
                            new_status,
                            wrong_action[:200],
                            right_action[:200],
                            trigger_pattern[:200],
                            now,
                            lid,
                        ),
                    )
                    self._sync_fts(conn, lid, skey, trigger_pattern or str(existing["trigger_pattern"]), clean_rule)
                    row = conn.execute("SELECT * FROM lessons WHERE id = ?", (lid,)).fetchone()
                    return dict(row) if row else {}

                lid = uuid.uuid4().hex[:10]
                conn.execute(
                    """
                    INSERT INTO lessons(
                        id, scope_type, scope_key, trigger_pattern, wrong_action,
                        right_action, rule_text, rule_sig, confidence, evidence_count,
                        failure_count, status, source, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, ?, ?, ?, ?)
                    """,
                    (
                        lid,
                        stype,
                        skey,
                        (trigger_pattern or "")[:200],
                        (wrong_action or "")[:200],
                        (right_action or "")[:200],
                        clean_rule,
                        sig,
                        round(conf, 3),
                        st,
                        source[:32],
                        now,
                        now,
                    ),
                )
                self._sync_fts(conn, lid, skey, trigger_pattern, clean_rule)
                row = conn.execute("SELECT * FROM lessons WHERE id = ?", (lid,)).fetchone()
                return dict(row) if row else {}

    def record_lesson_outcome(self, lesson_id: str, *, succeeded: bool) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM lessons WHERE id = ?", (lesson_id,)).fetchone()
                if row is None:
                    return None
                ev = int(row["evidence_count"])
                fails = int(row["failure_count"])
                conf = float(row["confidence"])
                status = str(row["status"])
                if succeeded:
                    ev += 1
                    conf = min(0.99, conf + 0.08)
                    if status == "candidate" and ev >= 2:
                        status = "active"
                else:
                    fails += 1
                    conf = max(0.05, conf - 0.18)
                    if fails >= 3 and conf < 0.45 and row["source"] != "user_correction":
                        status = "disabled"
                conn.execute(
                    """
                    UPDATE lessons
                    SET confidence = ?, evidence_count = ?, failure_count = ?, status = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (round(conf, 3), ev, fails, status, now, lesson_id),
                )
                updated = conn.execute("SELECT * FROM lessons WHERE id = ?", (lesson_id,)).fetchone()
                return dict(updated) if updated else None

    def list_lessons(self, *, status: str | None = None, scope_key: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        query = "SELECT * FROM lessons WHERE 1=1"
        params: list[Any] = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if scope_key:
            query += " AND LOWER(scope_key) LIKE ?"
            params.append(f"%{_normalize_scope_key(scope_key)}%")
        query += " ORDER BY CASE status WHEN 'candidate' THEN 0 WHEN 'active' THEN 1 ELSE 2 END, confidence DESC, updated_at DESC LIMIT ?"
        params.append(max(1, min(200, limit)))
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def update_lesson_status(self, lesson_id: str, status: str) -> dict[str, Any] | None:
        if status not in {"candidate", "active", "disabled"}:
            raise ValueError("Invalid lesson status.")
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    "UPDATE lessons SET status = ?, updated_at = ? WHERE id = ?",
                    (status, time.time(), lesson_id),
                )
                if cur.rowcount == 0:
                    return None
                row = conn.execute("SELECT * FROM lessons WHERE id = ?", (lesson_id,)).fetchone()
                return dict(row) if row else None

    def delete_lesson(self, lesson_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM lessons WHERE id = ?", (lesson_id,))
                self._remove_fts(conn, lesson_id)
                return cur.rowcount > 0

    def get_relevant_lessons(
        self,
        *,
        wm_class: str = "",
        window_title: str = "",
        os_key: str = "",
        instruction: str = "",
        limit: int = 6,
        min_confidence: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Retrieve active lessons matching the current app, window, site, OS, or instruction."""
        active = self.list_lessons(status="active", limit=150)
        if not active:
            return []
        wm_l = (wm_class or "").lower()
        win_l = (window_title or "").lower()
        dom_l = extract_domain_hint(window_title).lower()
        os_l = (os_key or "").lower()
        inst_l = (instruction or "").lower()
        inst_tokens = {
            t for t in re.findall(r"[a-z0-9]{3,}", inst_l) if t not in _LESSON_STOP_WORDS
        }

        scored: list[tuple[float, dict[str, Any]]] = []
        for lesson in active:
            conf = float(lesson.get("confidence", 0.5) or 0.0)
            if conf < min_confidence:
                continue
            stype = str(lesson.get("scope_type") or "").strip().lower()
            skey = str(lesson.get("scope_key") or "").strip().lower()
            trig = str(lesson.get("trigger_pattern") or "").lower()
            score = 0.0
            if stype == "global":
                score += 12.0
            elif stype == "os":
                if not skey or skey not in os_l:
                    continue
                score += 22.0
            elif stype == "app":
                if not skey or not (skey in wm_l or skey in win_l or skey in inst_l):
                    continue
                score += 45.0
            elif stype == "site":
                site_token = skey.split(".")[0].strip() if skey else ""
                if not skey or not (
                    skey in dom_l
                    or (site_token and (site_token in win_l or site_token in inst_l))
                ):
                    continue
                score += 42.0

            if trig and inst_tokens:
                trig_tokens = {
                    t for t in re.findall(r"[a-z0-9]{3,}", trig) if t not in _LESSON_STOP_WORDS
                }
                if inst_tokens & trig_tokens:
                    score += 10.0
            elif inst_tokens:
                rule_l = str(lesson.get("rule_text") or "").lower()
                rule_tokens = {
                    t for t in re.findall(r"[a-z0-9]{3,}", rule_l) if t not in _LESSON_STOP_WORDS
                }
                overlap = len(inst_tokens & rule_tokens)
                if overlap:
                    score += min(12.0, overlap * 3.0)

            if score > 0:
                score += conf * 10.0
                scored.append((score, lesson))

        scored.sort(key=lambda item: -item[0])
        return [item[1] for item in scored[: max(1, limit)]]

    def get_skill_states(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT * FROM skill_state").fetchall()
        return {
            str(r["skill_id"]): {
                "enabled": bool(r["enabled"]),
                "pinned": bool(r["pinned"]),
                "source_url": str(r["source_url"] or ""),
                "checksum": str(r["checksum"] or ""),
            }
            for r in rows
        }

    def set_skill_state(
        self,
        skill_id: str,
        *,
        enabled: bool | None = None,
        pinned: bool | None = None,
        source_url: str | None = None,
        checksum: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                existing = conn.execute("SELECT * FROM skill_state WHERE skill_id = ?", (skill_id,)).fetchone()
                cur_en = bool(existing["enabled"]) if existing else True
                cur_pin = bool(existing["pinned"]) if existing else False
                cur_url = str(existing["source_url"] or "") if existing else ""
                cur_chk = str(existing["checksum"] or "") if existing else ""
                new_en = cur_en if enabled is None else bool(enabled)
                new_pin = cur_pin if pinned is None else bool(pinned)
                new_url = cur_url if source_url is None else source_url
                new_chk = cur_chk if checksum is None else checksum
                conn.execute(
                    """
                    INSERT INTO skill_state(skill_id, enabled, pinned, source_url, checksum, installed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(skill_id) DO UPDATE SET
                        enabled = excluded.enabled,
                        pinned = excluded.pinned,
                        source_url = excluded.source_url,
                        checksum = excluded.checksum
                    """,
                    (skill_id, 1 if new_en else 0, 1 if new_pin else 0, new_url, new_chk, time.time()),
                )
        return {"skill_id": skill_id, "enabled": new_en, "pinned": new_pin, "source_url": new_url, "checksum": new_chk}

    def delete_skill_state(self, skill_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM skill_state WHERE skill_id = ?", (skill_id,))
                return cur.rowcount > 0


memory_store = MemoryStore()
