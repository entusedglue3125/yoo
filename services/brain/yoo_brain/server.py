"""FastAPI local Brain server (`yoo serve`) for Yoo Dynamic Notch UI and automation."""

from __future__ import annotations

from yoo_brain.dpi import enable_per_monitor_dpi_awareness

enable_per_monitor_dpi_awareness()

import asyncio
import contextlib
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from yoo_brain.actuation import execute_gui_action, get_cursor_position
from yoo_brain.api_guard import (
    LOOPBACK_ORIGIN_REGEX,
    LocalOriginGuard,
    get_allowed_origins,
    is_loopback_host,
)
from yoo_brain.config import (
    YOO_DIR,
    ConfigUpdateRequest,
    KeyTestRequest,
    KeyTestResult,
    PublicConfigResponse,
    config_manager,
    validate_gemini_api_key,
)
from yoo_brain.engine import event_hub, freefall_engine
from yoo_brain.environment import environment_cache
from yoo_brain.grounding import locate_and_click
from yoo_brain.learner import consolidate_skills, reflect_on_episode, teach_rule
from yoo_brain.live_bridge import LiveSessionBridge
from yoo_brain.memory import memory_store
from yoo_brain.perception import observe_screen, omniparser_available
from yoo_brain.safety import SafetyClearance, input_watchers, safety_controller
from yoo_brain.screen import get_active_window_info, get_active_window_name, screen_stream
from yoo_brain.skills import skill_registry
from yoo_brain.targets import target_manager
from yoo_brain.wake_word import wake_word_service
from safety.guard import safety_guard

logger = logging.getLogger("yoo_brain.server")
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MiB


async def _cancel_tier2_on_kill() -> None:
    safety_guard.cancel_all("kill_switch")


async def _cancel_tier2_on_takeover(_reason: str) -> None:
    safety_guard.cancel_all("human_takeover")


async def _read_upload_capped(file: UploadFile, max_bytes: int = _MAX_UPLOAD_BYTES) -> bytes:
    """Read an uploaded file in chunks and reject payloads exceeding max_bytes with HTTP 413."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MiB).",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    loop = asyncio.get_running_loop()
    safety_guard.set_event_callback(event_hub.emit)
    safety_guard.refresh_index(force=True)
    safety_guard.check_tier1("noop")
    safety_controller.register_kill_listener(_cancel_tier2_on_kill)
    safety_controller.register_takeover_listener(_cancel_tier2_on_takeover)
    input_watchers.start(loop)
    wake_word_service.start(loop)
    try:
        yield
    finally:
        wake_word_service.stop()
        input_watchers.stop()
        safety_controller.unregister_kill_listener(_cancel_tier2_on_kill)
        safety_controller.unregister_takeover_listener(_cancel_tier2_on_takeover)
        safety_guard.set_event_callback(None)


app = FastAPI(title="Yoo Freefall Brain", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_origin_regex=LOOPBACK_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Added after CORSMiddleware so LocalOriginGuard runs outermost (HTTP + WebSocket).
app.add_middleware(LocalOriginGuard)


def _require_loopback(request: Request) -> None:
    """Restrict sensitive actuation/safety endpoints to loopback clients (and TestClient)."""
    host = request.client.host if request.client else ""
    if host == "testclient" or is_loopback_host(host):
        return
    raise HTTPException(status_code=403, detail="Endpoint is restricted to loopback clients.")


class ModeSwitchRequest(BaseModel):
    execution_mode: Literal["dry_run", "background", "drive", "guide"] | None = None
    private_mode: bool | None = None
    provider_mode: Literal["gemini", "ollama", "demo"] | None = None


class CommandRequest(BaseModel):
    instruction: str
    dropped_file_ids: list[str] = []
    mode_override: Literal["dry_run", "background", "drive", "guide"] | None = None


class ConfirmDecisionRequest(BaseModel):
    approved: bool


class Tier2ResolveRequest(BaseModel):
    id: str | None = None
    confirm_id: str | None = None
    approved: bool
    source: str = "notch_ui"


class ActionKnowledgeRequest(BaseModel):
    kind: str
    pattern: str
    app_name: str = ""
    target_label: str = ""
    action_op: str = ""
    ops: list[str] | None = None
    scope_type: Literal["global", "web", "app"] = "global"
    trigger_template: str = ""
    slot_schema: dict[str, object] | None = None
    status: Literal["active", "candidate", "disabled", "needs_review"] = "active"
    source: str = "user_taught"
    outcome: str = ""
    confidence: float = 0.8
    reason: str = ""
    supersedes_id: str | None = None
    post_condition: dict[str, object] | None = None
    entry_id: str | None = None


class KnowledgeStatusRequest(BaseModel):
    status: Literal["active", "candidate", "disabled", "needs_review"]
    reason: str = ""


class KnowledgeRollbackRequest(BaseModel):
    reason: str = "User rollback"


class UserAliasRequest(BaseModel):
    alias_key: str
    value: str
    alias_type: str = "entity"
    scope_type: Literal["global", "web", "app"] = "global"
    confidence: float = 0.95
    source: str = "user_taught"


class ObserveRequest(BaseModel):
    max_captions: int = 20
    save_annotated: bool = True
    use_omniparser: bool = True
    target_id: str | None = None


class TargetSelectRequest(BaseModel):
    target_id: str


class LocateClickRequest(BaseModel):
    target: str
    action: Literal["click", "double_click", "right_click"] = "click"
    mode_override: Literal["dry_run", "background", "drive", "guide"] | None = None
    target_id: str | None = None


class GuiActionRequest(BaseModel):
    action: str
    x: int | None = None
    y: int | None = None
    end_x: int | None = None
    end_y: int | None = None
    button: str = "left"
    dx: int = 0
    dy: int = 0
    text: str | None = None
    keys: list[str] | None = None
    duration_ms: int = 120
    dry_run: bool = False


class WakeTriggerRequest(BaseModel):
    trailing_text: str = ""


class SkillToggleRequest(BaseModel):
    skill_id: str
    enabled: bool | None = None
    pinned: bool | None = None


class SkillImportRequest(BaseModel):
    url: str | None = None
    path: str | None = None
    markdown: str | None = None


class EpisodeFeedbackRequest(BaseModel):
    feedback: Literal["positive", "negative", ""]
    correction_note: str = ""


class LessonStatusRequest(BaseModel):
    status: Literal["candidate", "active", "disabled"]


class TeachRuleRequest(BaseModel):
    scope_type: Literal["os", "app", "site", "global"] = "app"
    scope_key: str
    rule: str
    wrong_action: str = ""
    right_action: str = ""
    trigger_pattern: str = ""
    persist_to_skill_md: bool = True


@app.get("/health")
async def health() -> dict[str, object]:
    s = config_manager.settings
    return {
        "status": "ok",
        "has_api_key": bool(s.gemini_api_key.strip()),
        "provider_mode": s.provider_mode,
        "execution_mode": s.execution_mode,
        "private_mode": s.private_mode,
        "live_model": s.live_model,
        "planner_model": s.planner_model,
        "killed": safety_controller.is_killed,
    }


@app.get("/api/config", response_model=PublicConfigResponse)
async def get_config() -> PublicConfigResponse:
    return config_manager.to_public()


@app.post("/api/config", response_model=PublicConfigResponse)
async def update_config(patch: ConfigUpdateRequest, request: Request) -> PublicConfigResponse:
    _require_loopback(request)
    updated = config_manager.update(patch)
    wake_word_service.reload_config()
    await event_hub.emit(
        {
            "type": "mode_changed",
            "execution_mode": updated.execution_mode,
            "private_mode": updated.private_mode,
            "provider_mode": updated.provider_mode,
            "wake_word_enabled": updated.wake_word_enabled,
        }
    )
    return updated


@app.post("/api/config/test-key", response_model=KeyTestResult)
async def test_api_key(payload: KeyTestRequest, request: Request) -> KeyTestResult:
    _require_loopback(request)
    return await validate_gemini_api_key(payload.api_key)


@app.post("/api/mode", response_model=PublicConfigResponse)
async def switch_mode(req: ModeSwitchRequest, request: Request) -> PublicConfigResponse:
    _require_loopback(request)
    patch = ConfigUpdateRequest(
        execution_mode=req.execution_mode,
        private_mode=req.private_mode,
        provider_mode=req.provider_mode,
    )
    updated = config_manager.update(patch)
    await event_hub.emit(
        {
            "type": "mode_changed",
            "execution_mode": updated.execution_mode,
            "private_mode": updated.private_mode,
            "provider_mode": updated.provider_mode,
        }
    )
    return updated


@app.post("/api/command")
async def run_command(req: CommandRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    if not req.instruction.strip():
        raise HTTPException(status_code=400, detail="Instruction cannot be empty.")
    res = await freefall_engine.run_task(
        instruction=req.instruction.strip(),
        dropped_file_ids=req.dropped_file_ids,
        mode_override=req.mode_override,
    )
    if config_manager.settings.provider_mode == "demo" or config_manager.settings.planner_model == "demo":
        res["demo"] = True
    return res


@app.post("/api/demo-reticle")
async def demo_reticle(request: Request) -> dict[str, object]:
    _require_loopback(request)
    return await freefall_engine.run_dry_run_demo()


@app.post("/api/upload")
async def upload_dropped_file(request: Request, file: UploadFile = File(...)) -> dict[str, object]:
    _require_loopback(request)
    data = await _read_upload_capped(file, _MAX_UPLOAD_BYTES)
    return await asyncio.to_thread(
        freefall_engine.store_dropped_file,
        filename=file.filename or "untitled",
        mime_type=file.content_type or "application/octet-stream",
        data=data,
    )


@app.delete("/api/upload/{file_id}")
async def delete_dropped_file(file_id: str, request: Request) -> dict[str, object]:
    _require_loopback(request)
    removed = await asyncio.to_thread(freefall_engine.remove_dropped_file, file_id)
    return {"ok": removed, "id": file_id}


@app.post("/api/confirm/{action_id}")
async def confirm_action(action_id: str, body: ConfirmDecisionRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    resolved = safety_controller.resolve_confirmation(action_id, body.approved)
    if not resolved:
        raise HTTPException(status_code=404, detail="Pending confirmation not found or already resolved.")
    return {"ok": True, "action_id": action_id, "approved": body.approved}


@app.post("/api/safety/tier2/resolve")
async def resolve_tier2_safety(body: Tier2ResolveRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    confirm_id = (body.id or body.confirm_id or "").strip()
    if not confirm_id:
        raise HTTPException(status_code=400, detail="Missing confirmation 'id'.")
    resolved = safety_guard.resolve_confirmation(confirm_id, body.approved, source=body.source)
    if not resolved:
        raise HTTPException(status_code=404, detail="Pending Tier 2 confirmation not found or already resolved.")
    await event_hub.emit(
        {
            "type": "tier2_safety_resolved",
            "event": "tier2_safety_resolved",
            "id": confirm_id,
            "approved": body.approved,
            "source": body.source,
        }
    )
    return {"ok": True, "id": confirm_id, "approved": body.approved, "source": body.source}


@app.get("/api/telemetry/latency")
async def api_telemetry_latency(window: int | None = None) -> dict[str, object]:
    """Return rolling p50/p95 stage latency stats for the notch dropdown debug view."""
    try:
        from yoo_brain import telemetry  # type: ignore[import-not-found]

        stats = telemetry.get_rolling_stats(window=window) if hasattr(telemetry, "get_rolling_stats") else {}
        return {"ok": True, "available": True, "stages": stats}
    except Exception:
        return {"ok": True, "available": False, "stages": {}}


@app.get("/api/knowledge")
async def api_list_knowledge(q: str = "", kind: str | None = None, limit: int = 50) -> dict[str, object]:
    """Search or list action_knowledge entries (playbooks, reflex rules, forbidden patterns)."""
    entries = await asyncio.to_thread(memory_store.search_action_knowledge, q, kind=kind, limit=limit)
    return {
        "ok": True,
        "version": memory_store.knowledge_version,
        "entries": entries,
    }


@app.post("/api/knowledge")
async def api_upsert_knowledge(req: ActionKnowledgeRequest, request: Request) -> dict[str, object]:
    """Create or update an action_knowledge entry and trigger incremental safety guard refresh."""
    _require_loopback(request)
    try:
        entry = await asyncio.to_thread(
            memory_store.upsert_action_knowledge,
            kind=req.kind,
            pattern=req.pattern,
            app_name=req.app_name,
            target_label=req.target_label,
            action_op=req.action_op,
            ops=req.ops,
            scope_type=req.scope_type,
            trigger_template=req.trigger_template,
            slot_schema=req.slot_schema,
            status=req.status,
            source=req.source,
            outcome=req.outcome,
            confidence=req.confidence,
            reason=req.reason,
            supersedes_id=req.supersedes_id,
            post_condition=req.post_condition,
            entry_id=req.entry_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "version": memory_store.knowledge_version, "entry": entry}


@app.post("/api/knowledge/{entry_id}/status")
async def api_update_knowledge_status(
    entry_id: str, req: KnowledgeStatusRequest, request: Request
) -> dict[str, object]:
    """Approve, disable, or quarantine a learned action_knowledge entry."""
    _require_loopback(request)
    try:
        updated = await asyncio.to_thread(
            memory_store.update_knowledge_status, entry_id, req.status, req.reason
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Knowledge entry not found.")
    return {"ok": True, "version": memory_store.knowledge_version, "entry": updated}


@app.post("/api/knowledge/{entry_id}/rollback")
async def api_rollback_knowledge(
    entry_id: str, request: Request, req: KnowledgeRollbackRequest | None = None
) -> dict[str, object]:
    """Disable a learned rule and restore its superseded predecessor if present."""
    _require_loopback(request)
    reason = req.reason if req else "User rollback"
    res = await asyncio.to_thread(memory_store.rollback_knowledge, entry_id, reason)
    if res is None:
        raise HTTPException(status_code=404, detail="Knowledge entry not found.")
    return {**res, "version": memory_store.knowledge_version}


@app.get("/api/knowledge/changelog")
async def api_knowledge_changelog(rule_id: str | None = None, limit: int = 100) -> dict[str, object]:
    """Inspect ACE knowledge_changelog audit history."""
    rows = await asyncio.to_thread(memory_store.list_knowledge_changelog, rule_id=rule_id, limit=limit)
    return {"ok": True, "changelog": rows}


@app.post("/api/knowledge/consolidate")
async def api_consolidate_skills(request: Request, limit: int = 100) -> dict[str, object]:
    """Run opt-in Trace2Skill offline batch consolidation (proposes diffs only)."""
    _require_loopback(request)
    return await asyncio.to_thread(consolidate_skills, store=memory_store, registry=skill_registry, limit=limit)


@app.get("/api/aliases")
async def api_list_aliases(q: str = "", alias_type: str | None = None, limit: int = 100) -> dict[str, object]:
    """List or search personal user_aliases."""
    rows = await asyncio.to_thread(memory_store.lookup_user_aliases, q, alias_type=alias_type, limit=limit)
    return {"ok": True, "aliases": rows}


@app.post("/api/aliases")
async def api_upsert_alias(req: UserAliasRequest, request: Request) -> dict[str, object]:
    """Create or update a personal user_alias."""
    _require_loopback(request)
    try:
        alias = await asyncio.to_thread(
            memory_store.upsert_user_alias,
            alias_key=req.alias_key,
            value=req.value,
            alias_type=req.alias_type,
            scope_type=req.scope_type,
            confidence=req.confidence,
            source=req.source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "alias": alias}


@app.delete("/api/aliases/{alias_key:path}")
async def api_delete_alias(alias_key: str, request: Request) -> dict[str, object]:
    """Delete a user_alias by key."""
    _require_loopback(request)
    deleted = await asyncio.to_thread(memory_store.delete_user_alias, alias_key)
    if not deleted:
        raise HTTPException(status_code=404, detail="Alias not found.")
    return {"ok": True, "deleted": alias_key}


@app.post("/api/kill-switch")
async def kill_switch(request: Request) -> dict[str, object]:
    _require_loopback(request)
    cancelled = await safety_controller.trigger_kill_switch("HTTP /api/kill-switch triggered.")
    return {"ok": True, "cancelled_confirmations": cancelled}


@app.get("/api/targets")
async def get_targets() -> dict[str, object]:
    return await asyncio.to_thread(target_manager.list_targets)


@app.post("/api/targets/select")
async def select_vision_target(req: TargetSelectRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    try:
        rect = await asyncio.to_thread(target_manager.select_target, req.target_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    rect_dict = rect.to_dict()
    await event_hub.emit(
        {
            "type": "target_changed",
            "target_id": rect.target_id,
            "active_rect": rect_dict,
        }
    )
    return {
        "ok": True,
        "selected_target_id": rect.target_id,
        "active_rect": rect_dict,
    }


@app.get("/api/screen/preview")
async def screen_preview(boxes: bool | None = None) -> dict[str, object]:
    if config_manager.settings.private_mode:
        return {
            "ok": True,
            "paused": True,
            "private_mode": True,
            "active_window": get_active_window_name(),
            "boxes_enabled": False,
        }
    show_boxes = config_manager.settings.show_omniparser_boxes if boxes is None else boxes
    if show_boxes and omniparser_available():
        try:
            obs = await observe_screen(max_captions=14, save_annotated=True, use_omniparser=True)
            if obs.get("ok") and obs.get("annotated_image_base64"):
                rect = obs.get("capture_rect") or {}
                return {
                    "ok": True,
                    "paused": False,
                    "width": obs.get("width", 1920),
                    "height": obs.get("height", 1080),
                    "changed": True,
                    "mad_score": 0.0,
                    "redacted_count": 0,
                    "active_window": rect.get("label") or get_active_window_name(),
                    "capture_rect": rect,
                    "element_count": obs.get("element_count", 0),
                    "detector_version": obs.get("detector_version"),
                    "boxes_enabled": True,
                    "image_base64": obs.get("annotated_image_base64"),
                }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "boxes_enabled": True}

    try:
        frame = await asyncio.to_thread(screen_stream.capture, 960, 72, True)
        return {
            "ok": True,
            "paused": False,
            "width": frame.width,
            "height": frame.height,
            "changed": frame.changed,
            "mad_score": frame.mad_score,
            "redacted_count": frame.redacted_count,
            "active_window": frame.active_window,
            "capture_rect": frame.capture_rect.to_dict() if frame.capture_rect else None,
            "boxes_enabled": False,
            "image_base64": frame.to_base64(),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.get("/api/wake-word/status")
async def wake_word_status() -> dict[str, object]:
    return wake_word_service.status()


@app.post("/api/wake-word/trigger")
async def trigger_wake_word(request: Request, req: WakeTriggerRequest | None = None) -> dict[str, object]:
    _require_loopback(request)
    return await wake_word_service.trigger_manual(req.trailing_text if req else "")


@app.post("/api/wake-word/onnx")
async def upload_wake_word_onnx(request: Request, file: UploadFile = File(...)) -> dict[str, object]:
    _require_loopback(request)
    filename = Path(file.filename or "yoo.onnx").name
    if not filename.endswith(".onnx"):
        raise HTTPException(status_code=400, detail="Wake-word model must be a .onnx file.")
    models_dir = YOO_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_path = models_dir / filename
    data = await _read_upload_capped(file, _MAX_UPLOAD_BYTES)
    await asyncio.to_thread(target_path.write_bytes, data)
    updated = config_manager.update(ConfigUpdateRequest(wake_word_onnx_path=str(target_path)))
    wake_word_service.reload_config()
    return {"ok": True, "path": str(target_path), "config": updated.model_dump(), "status": wake_word_service.status()}


@app.post("/api/observe")
async def api_observe_screen(request: Request, req: ObserveRequest | None = None) -> dict[str, object]:
    _require_loopback(request)
    body = req or ObserveRequest()
    return await observe_screen(
        max_captions=body.max_captions,
        save_annotated=body.save_annotated,
        use_omniparser=body.use_omniparser,
        target_id=body.target_id,
    )


@app.post("/api/locate-and-click")
async def api_locate_and_click(req: LocateClickRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    if not req.target.strip():
        raise HTTPException(status_code=400, detail="Target description cannot be empty.")
    return await locate_and_click(
        target_description=req.target.strip(),
        action=req.action,
        mode=req.mode_override,
        target_id=req.target_id,
    )


@app.post("/api/calibration/test")
async def api_test_calibration(request: Request) -> dict[str, object]:
    """Dry-run safe 5-point calibration: moves pointer to center + 4 corners and asserts 0px drift."""
    _require_loopback(request)
    if safety_controller.is_killed:
        raise HTTPException(status_code=409, detail="Kill switch is active; reset explicitly before calibration.")
    rect = await asyncio.to_thread(target_manager.get_capture_rect)

    orig_pos = await get_cursor_position()
    orig_x = int(orig_pos["x"]) if orig_pos.get("ok") and "x" in orig_pos else None
    orig_y = int(orig_pos["y"]) if orig_pos.get("ok") and "y" in orig_pos else None

    cx, cy = rect.center()
    corners = rect.corners()
    test_points = [
        ("center", cx, cy),
        ("top_left", corners["top_left"][0], corners["top_left"][1]),
        ("top_right", corners["top_right"][0], corners["top_right"][1]),
        ("bottom_right", corners["bottom_right"][0], corners["bottom_right"][1]),
        ("bottom_left", corners["bottom_left"][0], corners["bottom_left"][1]),
    ]

    results: list[dict[str, object]] = []
    max_drift = 0
    for name, tx, ty in test_points:
        await event_hub.emit(
            {
                "type": "reticle",
                "mode": "dry_run",
                "x": tx,
                "y": ty,
                "bbox": {"left": tx - 14, "top": ty - 14, "width": 28, "height": 28},
                "label": f"Calibrate {name} ({tx},{ty})",
                "duration_ms": 500,
            }
        )
        move_res = await execute_gui_action(
            {"action": "move", "x": tx, "y": ty, "smooth": False, "dry_run": True}
        )
        if isinstance(move_res.get("cursor_after"), list) and len(move_res["cursor_after"]) == 2:
            ax, ay = int(move_res["cursor_after"][0]), int(move_res["cursor_after"][1])
        else:
            pos = await get_cursor_position()
            if pos.get("ok") and "x" in pos and "y" in pos:
                ax, ay = int(pos["x"]), int(pos["y"])
            else:
                ax, ay = tx, ty

        dx = abs(ax - tx)
        dy = abs(ay - ty)
        drift = max(dx, dy)
        if drift > max_drift:
            max_drift = drift
        results.append(
            {
                "point": name,
                "requested": {"x": tx, "y": ty},
                "actual": {"x": ax, "y": ay},
                "drift_x": dx,
                "drift_y": dy,
                "drift_px": drift,
            }
        )
        await asyncio.sleep(0.03)

    if orig_x is not None and orig_y is not None:
        await execute_gui_action(
            {"action": "move", "x": orig_x, "y": orig_y, "smooth": False, "dry_run": True}
        )

    return {
        "ok": True,
        "zero_drift": max_drift == 0,
        "max_drift_px": max_drift,
        "capture_rect": rect.to_dict(),
        "points": results,
    }


@app.post("/api/gui-action")
async def api_gui_action(req: GuiActionRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    win_title, wm_cls = await asyncio.to_thread(get_active_window_info)
    guard_res = await safety_guard.guard_action(
        op=req.action,
        text=req.text or "",
        app_name=wm_cls or "",
        window_title=win_title or "",
        dry_run=req.dry_run,
    )
    if not guard_res.get("allowed") and not req.dry_run:
        verdict = guard_res.get("verdict") or {}
        return {
            "ok": False,
            "blocked": True,
            "error": verdict.get("reason") or "Action blocked by safety gate.",
            "safety": guard_res,
        }
    clearance = SafetyClearance(
        source="server:/api/gui-action",
        action=req.action,
        epoch=0,
        tier=int(guard_res.get("tier", 1)),
        allowed=True,
        reason=str((guard_res.get("verdict") or {}).get("reason") or ("dry_run" if req.dry_run else "allowed")),
    )
    return await execute_gui_action(req.model_dump(exclude_none=True), clearance=clearance)


@app.get("/api/environment")
async def api_environment(refresh: bool = False) -> dict[str, object]:
    profile = await asyncio.to_thread(environment_cache.get, refresh=refresh)
    win_title, wm_cls = await asyncio.to_thread(get_active_window_info)
    return {
        "ok": True,
        "environment": profile.to_dict(),
        "active_window": win_title,
        "wm_class": wm_cls,
    }


@app.get("/api/skills")
async def api_list_skills() -> dict[str, object]:
    env_p = await asyncio.to_thread(environment_cache.get)
    win_title, wm_cls = await asyncio.to_thread(get_active_window_info)
    all_skills = [s.to_summary() for s in await asyncio.to_thread(skill_registry.list_skills)]
    matched = [
        doc.to_summary(score=sc)
        for doc, sc in await asyncio.to_thread(
            skill_registry.match_skills, env=env_p, wm_class=wm_cls, window_title=win_title, limit=5
        )
    ]
    return {
        "ok": True,
        "skills": all_skills,
        "active": matched,
        "active_window": win_title,
        "wm_class": wm_cls,
        "environment": env_p.to_dict(),
    }


@app.post("/api/skills/toggle")
async def api_toggle_skill(req: SkillToggleRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    doc = await asyncio.to_thread(skill_registry.get_skill, req.skill_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Skill '{req.skill_id}' not found.")
    st = await asyncio.to_thread(memory_store.set_skill_state, req.skill_id, enabled=req.enabled, pinned=req.pinned)
    updated = await asyncio.to_thread(skill_registry.get_skill, req.skill_id)
    await event_hub.emit({"type": "skills_changed", "skill_id": req.skill_id, "state": st})
    return {"ok": True, "state": st, "skill": updated.to_summary() if updated else None}


@app.post("/api/skills/import")
async def api_import_skill(req: SkillImportRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    try:
        if req.url:
            docs = await skill_registry.import_from_url(req.url)
        elif req.path:
            docs = await asyncio.to_thread(skill_registry.import_from_path, req.path)
        elif req.markdown:
            docs = [await asyncio.to_thread(skill_registry.import_markdown, req.markdown)]
        else:
            raise ValueError("Provide one of 'url', 'path', or 'markdown'.")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    for d in docs:
        await asyncio.to_thread(memory_store.set_skill_state, d.id, enabled=True, source_url=d.source_url, checksum=d.checksum)
    await event_hub.emit({"type": "skills_changed", "imported": [d.id for d in docs]})
    return {"ok": True, "imported": [d.to_summary() for d in docs]}


@app.post("/api/skills/import-file")
async def api_import_skill_file(request: Request, file: UploadFile = File(...)) -> dict[str, object]:
    _require_loopback(request)
    raw = await _read_upload_capped(file, _MAX_UPLOAD_BYTES)
    filename = Path(file.filename or "skill.md").name
    try:
        if filename.lower().endswith(".zip"):
            docs = await asyncio.to_thread(skill_registry.import_zip_bytes, raw, source_url=f"upload:{filename}")
        else:
            docs = [
                await asyncio.to_thread(
                    skill_registry.import_markdown,
                    raw.decode("utf-8", errors="replace"),
                    filename_hint=filename,
                    source_url=f"upload:{filename}",
                )
            ]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    for d in docs:
        await asyncio.to_thread(memory_store.set_skill_state, d.id, enabled=True, source_url=d.source_url, checksum=d.checksum)
    await event_hub.emit({"type": "skills_changed", "imported": [d.id for d in docs]})
    return {"ok": True, "imported": [d.to_summary() for d in docs]}


@app.get("/api/skills/export/{skill_id}", response_class=PlainTextResponse)
async def api_export_skill(skill_id: str) -> PlainTextResponse:
    try:
        md = await asyncio.to_thread(skill_registry.export_skill, skill_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return PlainTextResponse(md, media_type="text/markdown; charset=utf-8")


@app.delete("/api/skills/{skill_id}")
async def api_delete_skill(skill_id: str, request: Request) -> dict[str, object]:
    _require_loopback(request)
    removed = await asyncio.to_thread(skill_registry.remove_skill, skill_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Skill not found or is a bundled read-only skill.")
    await event_hub.emit({"type": "skills_changed", "removed": skill_id})
    return {"ok": True, "removed": skill_id}


@app.get("/api/episodes")
async def api_list_episodes(limit: int = 20) -> dict[str, object]:
    return {"ok": True, "episodes": await asyncio.to_thread(memory_store.list_episodes, limit=limit)}


@app.post("/api/episodes/{episode_id}/feedback")
async def api_episode_feedback(episode_id: str, req: EpisodeFeedbackRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    ep = await asyncio.to_thread(memory_store.set_episode_feedback, episode_id, req.feedback, req.correction_note)
    if ep is None:
        raise HTTPException(status_code=404, detail="Episode not found.")
    reflection: dict[str, object] | None = None
    if req.feedback == "negative" or req.correction_note.strip():
        reflection = await reflect_on_episode(
            episode_id,
            correction_note=req.correction_note,
            store=memory_store,
            registry=skill_registry,
        )
        await event_hub.emit({"type": "lesson_updated", "episode_id": episode_id, "reflection": reflection})
    return {"ok": True, "episode": ep, "reflection": reflection}


@app.get("/api/lessons")
async def api_list_lessons(status: str | None = None, scope_key: str | None = None, limit: int = 100) -> dict[str, object]:
    return {
        "ok": True,
        "lessons": await asyncio.to_thread(memory_store.list_lessons, status=status, scope_key=scope_key, limit=limit),
    }


@app.post("/api/lessons/{lesson_id}/status")
async def api_update_lesson_status(lesson_id: str, req: LessonStatusRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    updated = await asyncio.to_thread(memory_store.update_lesson_status, lesson_id, req.status)
    if updated is None:
        raise HTTPException(status_code=404, detail="Lesson not found.")
    await event_hub.emit({"type": "lesson_updated", "lesson": updated})
    return {"ok": True, "lesson": updated}


@app.delete("/api/lessons/{lesson_id}")
async def api_delete_lesson(lesson_id: str, request: Request) -> dict[str, object]:
    _require_loopback(request)
    removed = await asyncio.to_thread(memory_store.delete_lesson, lesson_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Lesson not found.")
    await event_hub.emit({"type": "lesson_updated", "deleted": lesson_id})
    return {"ok": True, "deleted": lesson_id}


@app.post("/api/teach")
async def api_teach_rule(req: TeachRuleRequest, request: Request) -> dict[str, object]:
    _require_loopback(request)
    if not req.rule.strip() or not req.scope_key.strip():
        raise HTTPException(status_code=400, detail="Both 'scope_key' and 'rule' are required.")
    res = await asyncio.to_thread(
        teach_rule,
        scope_type=req.scope_type,
        scope_key=req.scope_key,
        rule_text=req.rule,
        wrong_action=req.wrong_action,
        right_action=req.right_action,
        trigger_pattern=req.trigger_pattern,
        persist_to_skill_md=req.persist_to_skill_md,
        store=memory_store,
        registry=skill_registry,
    )
    await event_hub.emit({"type": "lesson_updated", "lesson": res.get("lesson")})
    await event_hub.emit({"type": "skills_changed", "taught": req.scope_key})
    return res


@app.get("/api/controllers")
async def api_controllers_status() -> dict[str, object]:
    """Report availability of Yoo's three control surfaces (computer / browser / terminal)."""
    from yoo_brain.browser_controller import get_controller_surfaces_status

    surfaces = await asyncio.to_thread(get_controller_surfaces_status)
    return {"ok": True, "surfaces": surfaces}


class BrowserFetchRequest(BaseModel):
    url: str
    allowed_domains: list[str] | None = None
    follow_redirects: bool = True
    max_chars: int = 24000
    format: Literal["raw", "text", "markdown"] = "raw"


class BrowseActionRequest(BaseModel):
    action: str
    args: list[str] = []
    mode: Literal["local", "auto-connect", "cdp"] = "local"
    cdp_url: str | None = None
    allowed_domains: list[str] | None = None
    allow_kill_attached: bool = False
    snapshot_max_chars: int = 6000


@app.get("/api/browser/status")
async def api_browser_status() -> dict[str, object]:
    """Report optional CDP/Playwright, local `browse` CLI, and `fetch` availability."""
    from yoo_brain.browser_controller import browser_controller

    return {"ok": True, **(await asyncio.to_thread(browser_controller.status))}


@app.post("/api/browser/fetch")
async def api_browser_fetch(req: BrowserFetchRequest, request: Request) -> dict[str, object]:
    """Lightweight static HTML/JSON fetch (no browser launch, no Browserbase API key)."""
    _require_loopback(request)
    from yoo_brain.browser_controller import fetch_url

    return await fetch_url(
        req.url,
        allowed_domains=req.allowed_domains,
        follow_redirects=req.follow_redirects,
        max_chars=req.max_chars,
        format=req.format,
    )


@app.post("/api/browser/browse")
async def api_browser_browse(req: BrowseActionRequest, request: Request) -> dict[str, object]:
    """Run a guarded local-first `browse` CLI action for background/explicit CDP tasks."""
    _require_loopback(request)
    from yoo_brain.browser_controller import browse_cli

    return await browse_cli.run(
        req.action,
        req.args,
        mode=req.mode,
        cdp_url=req.cdp_url,
        allowed_domains=req.allowed_domains,
        allow_kill_attached=req.allow_kill_attached,
        snapshot_max_chars=req.snapshot_max_chars,
    )


@app.get("/api/browser/audit")
async def api_browser_audit(limit: int = 50) -> dict[str, object]:
    """Return recent safe-browser URL/domain allowlist audit decisions."""
    from yoo_brain.browser_controller import safe_browse_guard

    return {"ok": True, "entries": safe_browse_guard.list_entries(limit=limit)}


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    bridge = LiveSessionBridge(websocket)
    await bridge.run()


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket) -> None:
    await websocket.accept()
    queue = event_hub.subscribe()
    try:
        while True:
            payload = await queue.get()
            if isinstance(payload, dict) and "type" not in payload and "event" in payload:
                payload = {**payload, "type": payload["event"]}
            await websocket.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        logger.debug("WebSocket /ws/events client disconnected.")
    except Exception as exc:
        logger.warning("WebSocket /ws/events stream error: %s", exc)
    finally:
        with contextlib.suppress(Exception):
            event_hub.unsubscribe(queue)
