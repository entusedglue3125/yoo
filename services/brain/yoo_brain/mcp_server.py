"""Built-in MCP server (`yoo mcp`) exposing yoo_find, yoo_act, yoo_screenshot, and yoo_set_mode."""

from __future__ import annotations

import asyncio
from typing import Any

from mcp.server.mcpserver import MCPServer

from yoo_brain.actuation import execute_gui_action
from yoo_brain.config import ConfigUpdateRequest, EXECUTION_MODES, config_manager
from yoo_brain.engine import event_hub, freefall_engine
from yoo_brain.environment import environment_cache
from yoo_brain.grounding import hybrid_find, locate_and_click
from yoo_brain.learner import teach_rule
from yoo_brain.perception import observe_screen
from yoo_brain.safety import SafetyClearance
from yoo_brain.screen import get_active_window_info, screen_stream
from yoo_brain.skills import skill_registry
from safety.guard import safety_guard

mcp_app = MCPServer("yoo")


@mcp_app.tool()
async def yoo_find(target: str) -> dict[str, Any]:
    """Locate a UI element using OS Accessibility first, falling back to Gemini/Ollama Vision grounding."""
    match = await hybrid_find(target)
    return match.to_dict()


@mcp_app.tool()
async def yoo_act(command: str, mode: str | None = None) -> dict[str, Any]:
    """Execute one atomic Freefall command (e.g. 'click \"Submit\"', 'type \"hi\"') through Yoo's safety gate."""
    if mode is not None and mode not in EXECUTION_MODES:
        return {"ok": False, "error": f"Invalid mode '{mode}'. Valid: {EXECUTION_MODES}"}
    return await freefall_engine.run_single_command(command, mode_override=mode)


@mcp_app.tool()
async def yoo_screenshot(private_mode: bool | None = None) -> dict[str, Any]:
    """Capture a privacy-masked JPEG screenshot (base64) and return display dimensions."""
    prev_private = config_manager.settings.private_mode
    if private_mode is not None and private_mode != prev_private:
        config_manager.update(ConfigUpdateRequest(private_mode=private_mode))
    try:
        frame = await asyncio.to_thread(screen_stream.capture, 1280, 72, True)
        return {
            "ok": True,
            "width": frame.width,
            "height": frame.height,
            "redacted_count": frame.redacted_count,
            "image_base64": frame.to_base64(),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        if private_mode is not None and private_mode != prev_private:
            config_manager.update(ConfigUpdateRequest(private_mode=prev_private))


@mcp_app.tool()
async def yoo_set_mode(mode: str) -> dict[str, Any]:
    """Switch Yoo execution mode: dry_run, background, drive, or guide."""
    if mode not in EXECUTION_MODES:
        return {"ok": False, "error": f"Invalid mode '{mode}'. Valid: {EXECUTION_MODES}"}
    updated = config_manager.update(ConfigUpdateRequest(execution_mode=mode))  # type: ignore[arg-type]
    await event_hub.emit({"type": "mode_changed", "execution_mode": mode})
    return {"ok": True, "execution_mode": updated.execution_mode}


@mcp_app.tool()
async def yoo_locate_and_click(target: str, action: str = "click", mode: str | None = None) -> dict[str, Any]:
    """Capture locked CaptureRect target, ground Set-of-Mark ID via OmniParser v2, render reticle, and click."""
    if mode is not None and mode not in EXECUTION_MODES:
        return {"ok": False, "error": f"Invalid mode '{mode}'. Valid: {EXECUTION_MODES}"}
    return await locate_and_click(target_description=target, action=action, mode=mode)


@mcp_app.tool()
async def yoo_observe_screen(max_captions: int = 20, use_omniparser: bool = True) -> dict[str, Any]:
    """Capture active X11 display via xcap and run OmniParser v2 Set-of-Mark UI detection."""
    return await observe_screen(max_captions=max_captions, save_annotated=True, use_omniparser=use_omniparser)


@mcp_app.tool()
async def yoo_execute_gui_action(
    action: str,
    x: int | None = None,
    y: int | None = None,
    end_x: int | None = None,
    end_y: int | None = None,
    text: str | None = None,
    keys: list[str] | None = None,
    button: str = "left",
    dx: int = 0,
    dy: int = 0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute a structured X11 mouse/keyboard action via native Rust enigo (or dry-run)."""
    payload: dict[str, Any] = {"action": action, "button": button, "dx": dx, "dy": dy, "dry_run": dry_run}
    if x is not None:
        payload["x"] = x
    if y is not None:
        payload["y"] = y
    if end_x is not None:
        payload["end_x"] = end_x
    if end_y is not None:
        payload["end_y"] = end_y
    if text is not None:
        payload["text"] = text
    if keys is not None:
        payload["keys"] = keys
    win_title, wm_cls = await asyncio.to_thread(get_active_window_info)
    guard_res = await safety_guard.guard_action(
        op=action,
        text=text or "",
        app_name=wm_cls or "",
        window_title=win_title or "",
        dry_run=dry_run,
    )
    if not guard_res.get("allowed") and not dry_run:
        verdict = guard_res.get("verdict") or {}
        return {
            "ok": False,
            "blocked": True,
            "error": verdict.get("reason") or "Action blocked by safety gate.",
            "safety": guard_res,
        }
    clearance = SafetyClearance(
        source="mcp:yoo_execute_gui_action",
        action=action,
        epoch=0,
        tier=int(guard_res.get("tier", 1)),
        allowed=True,
        reason=str((guard_res.get("verdict") or {}).get("reason") or "dry_run" if dry_run else "allowed"),
    )
    return await execute_gui_action(payload, clearance=clearance)


@mcp_app.tool()
async def yoo_list_skills() -> dict[str, Any]:
    """List installed/bundled skills and which ones match the current OS and active window."""
    env_p = environment_cache.get()
    win_title, wm_cls = get_active_window_info()
    active = [
        doc.to_summary(score=sc)
        for doc, sc in skill_registry.match_skills(env=env_p, wm_class=wm_cls, window_title=win_title, limit=5)
    ]
    return {
        "ok": True,
        "environment": env_p.to_dict(),
        "active": active,
        "skills": [s.to_summary() for s in skill_registry.list_skills()],
    }


@mcp_app.tool()
async def yoo_teach_rule(
    scope_key: str,
    rule: str,
    scope_type: str = "app",
    wrong_action: str = "",
    right_action: str = "",
) -> dict[str, Any]:
    """Teach Yoo a persistent OS, app, or website navigation rule saved to SQLite and ~/.yoo/skills/learned/."""
    res = teach_rule(
        scope_type=scope_type,
        scope_key=scope_key,
        rule_text=rule,
        wrong_action=wrong_action,
        right_action=right_action,
    )
    await event_hub.emit({"type": "lesson_updated", "lesson": res.get("lesson")})
    return res


@mcp_app.tool()
async def yoo_web_fetch(
    url: str,
    allowed_domains: list[str] | None = None,
    follow_redirects: bool = True,
    max_chars: int = 24000,
    format: str = "raw",
) -> dict[str, Any]:
    """Fetch static HTML/JSON in the background without launching a browser or using cloud API keys.

    Set format='markdown' or 'text' to strip scripts, styles, nav, and raw HTML attributes.
    """
    from yoo_brain.browser_controller import fetch_url

    return await fetch_url(
        url,
        allowed_domains=allowed_domains,
        follow_redirects=follow_redirects,
        max_chars=max_chars,
        format=format,
    )


@mcp_app.tool()
async def yoo_browse(
    action: str,
    args: list[str] | None = None,
    mode: str = "local",
    cdp_url: str | None = None,
    allowed_domains: list[str] | None = None,
    allow_kill_attached: bool = False,
    snapshot_max_chars: int = 6000,
) -> dict[str, Any]:
    """Run a local-first `browse` CLI command for background/headless or explicit CDP tasks.

    Blocks cloud calls (`--remote`, `env remote`, `cloud`) and blocks `browse stop` on
    `auto-connect`/`cdp` unless `allow_kill_attached=True`. Prefer `get` `["markdown"]`
    over `snapshot` when reading content; snapshots are capped to `snapshot_max_chars`.
    """
    from yoo_brain.browser_controller import browse_cli

    return await browse_cli.run(
        action,
        args or [],
        mode=mode,
        cdp_url=cdp_url,
        allowed_domains=allowed_domains,
        allow_kill_attached=allow_kill_attached,
        snapshot_max_chars=snapshot_max_chars,
    )


def run_mcp_server(transport: str = "stdio", port: int = 8769) -> None:
    """Start the Yoo MCP server over stdio or streamable-http."""
    if transport == "http":
        mcp_app.settings.host = "127.0.0.1"
        mcp_app.settings.port = port
        mcp_app.run(transport="streamable-http")
    else:
        mcp_app.run(transport="stdio")
