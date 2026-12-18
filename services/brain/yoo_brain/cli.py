"""Command-line interface for Yoo: `yoo serve`, `yoo doctor`, and `yoo mcp`."""

from __future__ import annotations

from yoo_brain.dpi import enable_per_monitor_dpi_awareness

enable_per_monitor_dpi_awareness()

import argparse
import os
import platform
import shutil
import sys

import httpx
import mss
import uvicorn

from yoo_brain.a11y import a11y_engine
from yoo_brain.config import config_manager
from yoo_brain.wake_word import wake_word_service


def run_doctor() -> int:
    """Print diagnostic checks for Yoo's Python brain, display, input, A11y, and providers."""
    print("Yoo Brain Diagnostics (`yoo doctor`)")
    print("=" * 44)
    print(f"Python:        {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"Session type:  {os.environ.get('XDG_SESSION_TYPE', 'unset')} | DISPLAY={os.environ.get('DISPLAY', 'unset')}")

    try:
        with mss.MSS() as sct:
            mons = len(sct.monitors) - 1
            primary = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            print(f"Monitors:      {mons} display(s) ({primary['width']}x{primary['height']})")
    except Exception as exc:
        print(f"Monitors:      unavailable ({exc})")

    tools = [t for t in ("xdotool", "ydotool", "xprop") if shutil.which(t)]
    print(f"OS CLI tools:  {', '.join(tools) if tools else 'none (using python-xlib/pyautogui)'}")
    print(f"Accessibility: {a11y_engine.backend_name()}")

    from yoo_brain.actuation import find_actuate_binary
    from yoo_brain.config import YOO_DIR
    from yoo_brain.perception import omniparser_available
    from yoo_brain.targets import target_manager

    actuate_bin = find_actuate_binary()
    print(f"Rust Actuate:  {actuate_bin if actuate_bin else 'missing (build services/actuation-rs)'}")
    det_v3 = (YOO_DIR / "models" / "omniparser-v2" / "icon_detect_v3" / "model.pt").is_file()
    print(
        f"OmniParser v2: {'ready (' + ('icon_detect_v3' if det_v3 else 'icon_detect') + ' + icon_caption)' if omniparser_available() else 'missing weights/venv'}"
    )
    active_rect = target_manager.get_capture_rect()
    print(
        f"Vision Target: {active_rect.target_id} [{active_rect.left},{active_rect.top} {active_rect.width}x{active_rect.height} scale={active_rect.dpi_scale}]"
    )

    s = config_manager.settings
    key_status = f"configured ({config_manager.to_public().masked_api_key})" if s.gemini_api_key else "missing"
    print(f"Gemini Key:    {key_status} [~/.yoo/.env]")
    print(f"Provider Mode: {s.provider_mode} | Execution Mode: {s.execution_mode} | Grounding: {s.grounding_backend}")
    print(f"Models:        live={s.live_model}, decider={s.decider_model}, planner={s.planner_model}")
    ww = wake_word_service.status()
    print(f"Wake Word:     enabled={ww['enabled']} | backend={ww['backend']} | sensitivity={ww['sensitivity']}")

    try:
        r = httpx.get(f"{s.ollama_base_url.rstrip('/')}/api/tags", timeout=1.5)
        if r.status_code == 200:
            all_models = [m.get("name") for m in r.json().get("models", [])]
            models = all_models[:5]
            ui_tars_ready = any("ui-tars" in str(m).lower() for m in all_models)
            print(f"Ollama:        online ({', '.join(models) if models else 'no models pulled'})")
            print(f"UI-TARS-7B:    {'ready (' + s.ui_tars_model + ')' if ui_tars_ready else 'not pulled (optional; fallback VLM active)'}")
        else:
            print(f"Ollama:        HTTP {r.status_code}")
    except Exception:
        print(f"Ollama:        offline ({s.ollama_base_url})")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="yoo", description="Yoo Freefall OS Agent Brain CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the local FastAPI + WebSocket Brain server.")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8765)

    sub.add_parser("doctor", help="Check system dependencies, display, accessibility, and model providers.")

    mcp_p = sub.add_parser("mcp", help="Run the built-in MCP server.")
    mcp_p.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    mcp_p.add_argument("--port", type=int, default=8769)

    args = parser.parse_args()
    if args.command == "doctor":
        raise SystemExit(run_doctor())
    if args.command == "serve":
        uvicorn.run("yoo_brain.server:app", host=args.host, port=args.port, log_level="info")
    if args.command == "mcp":
        from yoo_brain.mcp_server import run_mcp_server

        run_mcp_server(transport=args.transport, port=args.port)


if __name__ == "__main__":
    main()
