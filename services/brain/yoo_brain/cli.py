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
    from yoo_brain.browser_controller import browse_cli
    from yoo_brain.config import YOO_DIR
    from yoo_brain.perception import omniparser_available
    from yoo_brain.targets import target_manager

    actuate_bin = find_actuate_binary()
    print(f"Rust Actuate:  {actuate_bin if actuate_bin else 'missing (build services/actuation-rs)'}")
    b_status = browse_cli.status()
    if b_status["installed"]:
        print(f"Browse CLI:    {b_status['binary']} (default=--{b_status['default_mode']}, browser={b_status['local_browser'] or 'missing'})")
    else:
        col = " [Note: /usr/bin/browse is xdg-open]" if b_status.get("xdg_open_collision") else ""
        print(f"Browse CLI:    missing{col} — install: npm install -g browse (browser={b_status['local_browser'] or 'missing'})")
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

    skills_p = sub.add_parser("skills", help="Manage portable SKILL.md playbooks.")
    skills_sub = skills_p.add_subparsers(dest="skills_cmd", required=True)
    skills_sub.add_parser("list", help="List all discovered skills.")
    skills_sub.add_parser("active", help="Show skills matching current OS and active window.")
    sk_inst = skills_sub.add_parser("install", help="Install a skill from a local .md/.zip path or https:// URL.")
    sk_inst.add_argument("source")
    sk_exp = skills_sub.add_parser("export", help="Print a skill as portable SKILL.md.")
    sk_exp.add_argument("skill_id")
    sk_rm = skills_sub.add_parser("remove", help="Remove an installed or learned skill.")
    sk_rm.add_argument("skill_id")

    lessons_p = sub.add_parser("lessons", help="Inspect and approve learned lessons.")
    lessons_sub = lessons_p.add_subparsers(dest="lessons_cmd", required=True)
    l_list = lessons_sub.add_parser("list", help="List lessons.")
    l_list.add_argument("--status", choices=["candidate", "active", "disabled"], default=None)
    l_app = lessons_sub.add_parser("approve", help="Promote a candidate lesson to active.")
    l_app.add_argument("lesson_id")
    l_dis = lessons_sub.add_parser("disable", help="Disable a lesson.")
    l_dis.add_argument("lesson_id")

    teach_p = sub.add_parser("teach", help="Teach Yoo a persistent OS/app/site rule.")
    teach_p.add_argument("scope_key", help="Target app, site, or OS key (e.g. spotify, zorin)")
    teach_p.add_argument("rule", help="Reusable rule to remember")
    teach_p.add_argument("--scope-type", choices=["os", "app", "site", "global"], default="app")

    args = parser.parse_args()
    if args.command == "doctor":
        raise SystemExit(run_doctor())
    if args.command == "serve":
        uvicorn.run("yoo_brain.server:app", host=args.host, port=args.port, log_level="info")
    if args.command == "mcp":
        from yoo_brain.mcp_server import run_mcp_server

        run_mcp_server(transport=args.transport, port=args.port)
    if args.command == "skills":
        import asyncio
        from yoo_brain.environment import environment_cache
        from yoo_brain.memory import memory_store
        from yoo_brain.screen import get_active_window_info
        from yoo_brain.skills import skill_registry

        if args.skills_cmd == "list":
            for s in skill_registry.list_skills():
                state = "on" if s.enabled else "off"
                print(f"[{state}] {s.id} ({s.source}/{s.category}, prio={s.priority}) — {s.name}")
        elif args.skills_cmd == "active":
            env_p = environment_cache.get()
            win, wm = get_active_window_info()
            print(f"OS: {env_p.distro_pretty} | traits={env_p.shell_traits} | window={win!r} ({wm!r})")
            for doc, sc in skill_registry.match_skills(env=env_p, wm_class=wm, window_title=win, limit=5):
                print(f"- {doc.id} (score={sc:.1f}): {doc.name}")
        elif args.skills_cmd == "install":
            src = args.source.strip()
            docs = asyncio.run(skill_registry.import_from_url(src)) if src.startswith("https://") else skill_registry.import_from_path(src)
            for d in docs:
                memory_store.set_skill_state(d.id, enabled=True, source_url=d.source_url, checksum=d.checksum)
                print(f"Installed: {d.id} ({d.name})")
        elif args.skills_cmd == "export":
            print(skill_registry.export_skill(args.skill_id))
        elif args.skills_cmd == "remove":
            ok = skill_registry.remove_skill(args.skill_id)
            print("Removed." if ok else "Not found or bundled read-only skill.")
    if args.command == "lessons":
        from yoo_brain.memory import memory_store

        if args.lessons_cmd == "list":
            for l in memory_store.list_lessons(status=args.status):
                print(f"[{l['status']}] {l['id']} ({l['scope_type']}:{l['scope_key']}, conf={l['confidence']}, ev={l['evidence_count']}) — {l['rule_text']}")
        elif args.lessons_cmd == "approve":
            res = memory_store.update_lesson_status(args.lesson_id, "active")
            print(f"Approved {args.lesson_id}." if res else "Lesson not found.")
        elif args.lessons_cmd == "disable":
            res = memory_store.update_lesson_status(args.lesson_id, "disabled")
            print(f"Disabled {args.lesson_id}." if res else "Lesson not found.")
    if args.command == "teach":
        from yoo_brain.learner import teach_rule

        res = teach_rule(scope_type=args.scope_type, scope_key=args.scope_key, rule_text=args.rule)
        print(f"Saved active rule for {args.scope_type}:{args.scope_key} (lesson={res['lesson']['id']})")


if __name__ == "__main__":
    main()
