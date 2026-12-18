"""OS automation execution engine exposed as Gemini Function Calling tools."""

from __future__ import annotations

import asyncio
import urllib.parse
import webbrowser
from typing import Any, Awaitable, Callable

from google.genai import types

from app.config import config_manager
from app.safety import is_destructive_command, safety_controller
from app.tools.screen import capture_screen, locate_ui_element


def _get_pyautogui():
    import pyautogui

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0.05
    return pyautogui


async def run_mouse_action(
    action: str,
    x: int | None = None,
    y: int | None = None,
    button: str = "left",
    scroll_amount: int = 0,
) -> dict[str, Any]:
    """Execute mouse movement, clicks, drag, or scroll."""
    if safety_controller.is_killed:
        return {"ok": False, "error": "Aborted by global kill switch."}

    def _exec() -> dict[str, Any]:
        pg = _get_pyautogui()
        act = action.lower().strip()
        if act == "move" and x is not None and y is not None:
            pg.moveTo(x, y, duration=0.15)
        elif act == "click":
            if x is not None and y is not None:
                pg.click(x=x, y=y, button=button)
            else:
                pg.click(button=button)
        elif act == "double_click":
            if x is not None and y is not None:
                pg.doubleClick(x=x, y=y, button=button)
            else:
                pg.doubleClick(button=button)
        elif act == "right_click":
            if x is not None and y is not None:
                pg.rightClick(x=x, y=y)
            else:
                pg.rightClick()
        elif act == "drag" and x is not None and y is not None:
            pg.dragTo(x, y, duration=0.25, button=button)
        elif act == "scroll":
            if x is not None and y is not None:
                pg.moveTo(x, y)
            pg.scroll(scroll_amount)
        else:
            return {"ok": False, "error": f"Unsupported mouse action or missing coordinates: {action}"}
        pos = pg.position()
        return {"ok": True, "action": act, "cursor": {"x": pos.x, "y": pos.y}}

    try:
        return await asyncio.to_thread(_exec)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def run_keyboard_action(
    action: str,
    text: str | None = None,
    keys: list[str] | None = None,
) -> dict[str, Any]:
    """Execute keyboard typing, key presses, or hotkeys."""
    if safety_controller.is_killed:
        return {"ok": False, "error": "Aborted by global kill switch."}

    def _exec() -> dict[str, Any]:
        pg = _get_pyautogui()
        act = action.lower().strip()
        if act == "type" and text is not None:
            pg.write(text, interval=0.015)
            return {"ok": True, "action": "type", "length": len(text)}
        if act == "press" and keys:
            for k in keys:
                pg.press(k)
            return {"ok": True, "action": "press", "keys": keys}
        if act == "hotkey" and keys:
            pg.hotkey(*keys)
            return {"ok": True, "action": "hotkey", "keys": keys}
        if act == "hold" and keys:
            for k in keys:
                pg.keyDown(k)
            return {"ok": True, "action": "hold", "keys": keys}
        if act == "release" and keys:
            for k in keys:
                pg.keyUp(k)
            return {"ok": True, "action": "release", "keys": keys}
        return {"ok": False, "error": f"Unsupported keyboard action or missing args: {action}"}

    try:
        return await asyncio.to_thread(_exec)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def run_shell_command(
    command: str,
    notify_ui: Callable[[dict[str, Any]], Awaitable[None]],
) -> dict[str, Any]:
    """Execute a shell command, gated by settings and destructive-command confirmation."""
    if safety_controller.is_killed:
        return {"ok": False, "error": "Aborted by global kill switch."}

    if not config_manager.settings.allow_shell:
        return {"ok": False, "error": "Shell execution is disabled in Yoo Settings."}

    destructive, reason = is_destructive_command(command)
    if destructive and config_manager.settings.require_confirmation:
        approved = await safety_controller.request_confirmation(
            tool_name="shell_command",
            summary=f"Run potentially destructive command: {command}",
            details={"command": command, "reason": reason},
            notify_ui=notify_ui,
        )
        if not approved:
            return {"ok": False, "error": "User denied or timed out confirmation for destructive command."}

    proc = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=30.0)
    except asyncio.TimeoutError:
        proc.kill()
        return {"ok": False, "error": "Command timed out after 30 seconds."}

    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": stdout_b.decode("utf-8", errors="replace")[:4000],
        "stderr": stderr_b.decode("utf-8", errors="replace")[:2000],
    }


async def run_browser_control(url: str, action: str = "open") -> dict[str, Any]:
    """Open a URL or perform a web search in the default desktop browser."""
    if safety_controller.is_killed:
        return {"ok": False, "error": "Aborted by global kill switch."}

    act = action.lower().strip()
    target = url.strip()
    if act == "search" and not target.startswith(("http://", "https://")):
        target = f"https://www.google.com/search?q={urllib.parse.quote_plus(target)}"
    elif not target.startswith(("http://", "https://")):
        target = f"https://{target}"

    opened = await asyncio.to_thread(webbrowser.open, target)
    return {"ok": bool(opened), "action": act, "url": target}


async def run_screen_capture(notify_ui: Callable[[dict[str, Any]], Awaitable[None]]) -> dict[str, Any]:
    """Capture the current screen and push a preview thumbnail to the UI."""
    try:
        frame = await asyncio.to_thread(capture_screen, 1024, 70)
        await notify_ui(
            {
                "type": "screen_preview",
                "image_base64": frame.to_base64(),
                "width": frame.width,
                "height": frame.height,
            }
        )
        return {
            "ok": True,
            "width": frame.width,
            "height": frame.height,
            "note": "Screen captured and preview updated.",
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


async def run_locate_and_click(description: str, button: str = "left") -> dict[str, Any]:
    """Use the VLM planner to locate a UI element by description and click it."""
    if safety_controller.is_killed:
        return {"ok": False, "error": "Aborted by global kill switch."}
    try:
        loc = await locate_ui_element(description)
        if not loc.get("found"):
            return {"ok": False, "error": f"Could not locate '{description}' on screen.", "details": loc}
        x, y = int(loc["x"]), int(loc["y"])
        click_res = await run_mouse_action(action="click", x=x, y=y, button=button)
        return {"ok": click_res.get("ok", False), "located": loc, "click": click_res}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


AGENT_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="mouse_action",
            description="Control the OS mouse cursor: move, click, double_click, right_click, drag, or scroll.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "action": types.Schema(
                        type=types.Type.STRING,
                        enum=["move", "click", "double_click", "right_click", "drag", "scroll"],
                    ),
                    "x": types.Schema(type=types.Type.INTEGER, description="Screen X coordinate in pixels."),
                    "y": types.Schema(type=types.Type.INTEGER, description="Screen Y coordinate in pixels."),
                    "button": types.Schema(type=types.Type.STRING, enum=["left", "middle", "right"]),
                    "scroll_amount": types.Schema(type=types.Type.INTEGER, description="Positive=up, negative=down."),
                },
                required=["action"],
            ),
        ),
        types.FunctionDeclaration(
            name="keyboard_action",
            description="Type text or press keyboard keys/hotkeys (e.g. ['ctrl', 'c'], ['alt', 'tab'], ['super']).",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "action": types.Schema(
                        type=types.Type.STRING,
                        enum=["type", "press", "hotkey", "hold", "release"],
                    ),
                    "text": types.Schema(type=types.Type.STRING, description="Text to type when action is 'type'."),
                    "keys": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Key names for press/hotkey/hold/release.",
                    ),
                },
                required=["action"],
            ),
        ),
        types.FunctionDeclaration(
            name="shell_command",
            description="Execute a terminal/bash command on the host OS. Destructive commands require user confirmation.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "command": types.Schema(type=types.Type.STRING, description="Shell command to execute."),
                },
                required=["command"],
            ),
        ),
        types.FunctionDeclaration(
            name="browser_control",
            description="Open a URL or search the web in the user's default browser.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "url": types.Schema(type=types.Type.STRING, description="Target URL or search query."),
                    "action": types.Schema(type=types.Type.STRING, enum=["open", "search"]),
                },
                required=["url"],
            ),
        ),
        types.FunctionDeclaration(
            name="screen_capture",
            description="Capture the current desktop screen and refresh the UI preview.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="locate_and_click",
            description="Visually locate a UI element by natural-language description and click it.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "description": types.Schema(type=types.Type.STRING, description="UI element description."),
                    "button": types.Schema(type=types.Type.STRING, enum=["left", "right"]),
                },
                required=["description"],
            ),
        ),
    ]
)


async def execute_tool_call(
    name: str,
    args: dict[str, Any],
    notify_ui: Callable[[dict[str, Any]], Awaitable[None]],
) -> dict[str, Any]:
    """Dispatch a Gemini function call to the matching OS control handler."""
    if name == "mouse_action":
        return await run_mouse_action(**args)
    if name == "keyboard_action":
        return await run_keyboard_action(**args)
    if name == "shell_command":
        return await run_shell_command(command=args.get("command", ""), notify_ui=notify_ui)
    if name == "browser_control":
        return await run_browser_control(url=args.get("url", ""), action=args.get("action", "open"))
    if name == "screen_capture":
        return await run_screen_capture(notify_ui=notify_ui)
    if name == "locate_and_click":
        return await run_locate_and_click(
            description=args.get("description", ""),
            button=args.get("button", "left"),
        )
    return {"ok": False, "error": f"Unknown tool: {name}"}
