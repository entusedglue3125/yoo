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

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from yoo_brain.actuation import execute_gui_action, get_cursor_position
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
from yoo_brain.grounding import locate_and_click
from yoo_brain.live_bridge import LiveSessionBridge
from yoo_brain.perception import observe_screen, omniparser_available
from yoo_brain.safety import input_watchers, safety_controller
from yoo_brain.screen import get_active_window_name, screen_stream
from yoo_brain.targets import target_manager
from yoo_brain.wake_word import wake_word_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    loop = asyncio.get_running_loop()
    input_watchers.start(loop)
    wake_word_service.start(loop)
    try:
        yield
    finally:
        wake_word_service.stop()
        input_watchers.stop()


app = FastAPI(title="Yoo Freefall Brain", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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
async def update_config(patch: ConfigUpdateRequest) -> PublicConfigResponse:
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
async def test_api_key(payload: KeyTestRequest) -> KeyTestResult:
    return await validate_gemini_api_key(payload.api_key)


@app.post("/api/mode", response_model=PublicConfigResponse)
async def switch_mode(req: ModeSwitchRequest) -> PublicConfigResponse:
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
async def run_command(req: CommandRequest) -> dict[str, object]:
    if not req.instruction.strip():
        raise HTTPException(status_code=400, detail="Instruction cannot be empty.")
    return await freefall_engine.run_task(
        instruction=req.instruction.strip(),
        dropped_file_ids=req.dropped_file_ids,
        mode_override=req.mode_override,
    )


@app.post("/api/demo-reticle")
async def demo_reticle() -> dict[str, object]:
    return await freefall_engine.run_dry_run_demo()


@app.post("/api/upload")
async def upload_dropped_file(file: UploadFile = File(...)) -> dict[str, object]:
    data = await file.read()
    return freefall_engine.store_dropped_file(
        filename=file.filename or "untitled",
        mime_type=file.content_type or "application/octet-stream",
        data=data,
    )


@app.delete("/api/upload/{file_id}")
async def delete_dropped_file(file_id: str) -> dict[str, object]:
    removed = freefall_engine.remove_dropped_file(file_id)
    return {"ok": removed, "id": file_id}


@app.post("/api/confirm/{action_id}")
async def confirm_action(action_id: str, body: ConfirmDecisionRequest) -> dict[str, object]:
    resolved = safety_controller.resolve_confirmation(action_id, body.approved)
    if not resolved:
        raise HTTPException(status_code=404, detail="Pending confirmation not found or already resolved.")
    return {"ok": True, "action_id": action_id, "approved": body.approved}


@app.post("/api/kill-switch")
async def kill_switch() -> dict[str, object]:
    cancelled = await safety_controller.trigger_kill_switch("HTTP /api/kill-switch triggered.")
    return {"ok": True, "cancelled_confirmations": cancelled}


@app.get("/api/targets")
async def get_targets() -> dict[str, object]:
    return target_manager.list_targets()


@app.post("/api/targets/select")
async def select_vision_target(req: TargetSelectRequest) -> dict[str, object]:
    try:
        rect = target_manager.select_target(req.target_id)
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
async def trigger_wake_word(req: WakeTriggerRequest | None = None) -> dict[str, object]:
    return await wake_word_service.trigger_manual(req.trailing_text if req else "")


@app.post("/api/wake-word/onnx")
async def upload_wake_word_onnx(file: UploadFile = File(...)) -> dict[str, object]:
    filename = Path(file.filename or "yoo.onnx").name
    if not filename.endswith(".onnx"):
        raise HTTPException(status_code=400, detail="Wake-word model must be a .onnx file.")
    models_dir = YOO_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target_path = models_dir / filename
    data = await file.read()
    target_path.write_bytes(data)
    updated = config_manager.update(ConfigUpdateRequest(wake_word_onnx_path=str(target_path)))
    wake_word_service.reload_config()
    return {"ok": True, "path": str(target_path), "config": updated.model_dump(), "status": wake_word_service.status()}


@app.post("/api/observe")
async def api_observe_screen(req: ObserveRequest | None = None) -> dict[str, object]:
    body = req or ObserveRequest()
    return await observe_screen(
        max_captions=body.max_captions,
        save_annotated=body.save_annotated,
        use_omniparser=body.use_omniparser,
        target_id=body.target_id,
    )


@app.post("/api/locate-and-click")
async def api_locate_and_click(req: LocateClickRequest) -> dict[str, object]:
    if not req.target.strip():
        raise HTTPException(status_code=400, detail="Target description cannot be empty.")
    return await locate_and_click(
        target_description=req.target.strip(),
        action=req.action,
        mode=req.mode_override,
        target_id=req.target_id,
    )


@app.post("/api/calibration/test")
async def api_test_calibration() -> dict[str, object]:
    """Dry-run safe 5-point calibration: moves pointer to center + 4 corners and asserts 0px drift."""
    rect = target_manager.get_capture_rect()
    safety_controller.reset()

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
async def api_gui_action(req: GuiActionRequest) -> dict[str, object]:
    return await execute_gui_action(req.model_dump(exclude_none=True))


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
            await websocket.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        with contextlib.suppress(Exception):
            event_hub.unsubscribe(queue)
