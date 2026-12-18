"""FastAPI entrypoint for the Yoo autonomous OS agent backend."""

from __future__ import annotations

import asyncio

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import (
    ConfigUpdateRequest,
    KeyTestRequest,
    KeyTestResult,
    PublicConfigResponse,
    config_manager,
    validate_gemini_api_key,
)
from app.live_bridge import LiveSessionBridge
from app.safety import safety_controller
from app.tools.screen import capture_screen

app = FastAPI(title="Yoo Agent Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ConfirmDecisionRequest(BaseModel):
    approved: bool


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "has_api_key": bool(config_manager.settings.gemini_api_key.strip()),
        "live_model": config_manager.settings.live_model,
        "planner_model": config_manager.settings.planner_model,
        "killed": safety_controller.is_killed,
    }


@app.get("/api/config", response_model=PublicConfigResponse)
async def get_config() -> PublicConfigResponse:
    return config_manager.to_public()


@app.post("/api/config", response_model=PublicConfigResponse)
async def update_config(patch: ConfigUpdateRequest) -> PublicConfigResponse:
    return config_manager.update(patch)


@app.post("/api/config/test-key", response_model=KeyTestResult)
async def test_api_key(payload: KeyTestRequest) -> KeyTestResult:
    return await validate_gemini_api_key(payload.api_key)


@app.post("/api/kill-switch")
async def kill_switch() -> dict[str, object]:
    cancelled = await safety_controller.trigger_kill_switch()
    return {"ok": True, "cancelled_confirmations": cancelled}


@app.post("/api/confirm/{action_id}")
async def confirm_action(action_id: str, body: ConfirmDecisionRequest) -> dict[str, object]:
    resolved = safety_controller.resolve_confirmation(action_id, body.approved)
    if not resolved:
        raise HTTPException(status_code=404, detail="Pending confirmation not found or already resolved.")
    return {"ok": True, "action_id": action_id, "approved": body.approved}


@app.get("/api/screen/preview")
async def screen_preview() -> dict[str, object]:
    try:
        frame = await asyncio.to_thread(capture_screen, 960, 68)
        return {
            "ok": True,
            "width": frame.width,
            "height": frame.height,
            "image_base64": frame.to_base64(),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    bridge = LiveSessionBridge(websocket)
    await bridge.run()
