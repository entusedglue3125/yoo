#!/usr/bin/env python3
"""Standalone X11 perception + Rust actuation smoke test for Yo.

1. Verifies native Rust cursor query (`yo-actuate cursor` via enigo-x11rb).
2. Captures the active X11 display (`yo-actuate capture` via xcap) and runs
   OmniParser v2 (`observe_screen`) to detect UI elements with Set-of-Mark IDs
   and pixel centers.
3. Prints top detected interactive targets with bounding boxes and `(x, y)` centers.
4. Performs a safe `dry_run` cursor move via `execute_gui_action` (and restores
   nothing since `dry_run=True` simulates without clicking or mutating windows).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

BRAIN_DIR = Path(__file__).resolve().parents[1] / "services" / "brain"
if str(BRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(BRAIN_DIR))

from yoo_brain.actuation import execute_gui_action, find_actuate_binary, get_cursor_position
from yoo_brain.perception import omniparser_available, observe_screen


async def main() -> int:
    actuate_bin = find_actuate_binary()
    print(f"[1/4] Rust actuation binary: {actuate_bin}")
    if actuate_bin is None:
        print("FAIL: yo-actuate binary not found. Build services/actuation-rs first.")
        return 1

    cursor = await get_cursor_position()
    print(f"[2/4] Current X11 cursor position: {json.dumps(cursor)}")
    if not cursor.get("ok"):
        print("FAIL: Unable to query X11 cursor via enigo.")
        return 1

    print(f"[3/4] Running observe_screen() (xcap + OmniParser v2, weights_ready={omniparser_available()})...")
    obs = await observe_screen(max_captions=15, save_annotated=True, use_omniparser=True)
    if not obs.get("ok"):
        print(f"FAIL: observe_screen failed: {obs}")
        return 1

    cap = obs.get("capture", {})
    print(
        f"      Capture: backend={cap.get('backend')} monitor={cap.get('monitor')} "
        f"res={obs.get('width')}x{obs.get('height')}"
    )
    print(
        f"      Parser:  backend={obs.get('parser_backend')} device={obs.get('device')} "
        f"vram_alloc={obs.get('vram_allocated_mb')}MB vram_reserved={obs.get('vram_reserved_mb')}MB "
        f"latency={obs.get('latency_ms')}ms elements={obs.get('element_count')}"
    )
    print(f"      Annotated SoM image: {obs.get('annotated_path')}")

    elements = obs.get("elements") or []
    print("      Top 12 detected interactive targets:")
    for el in elements[:12]:
        center = el.get("center") or {}
        bbox = el.get("bbox") or {}
        print(
            f"        #{el.get('id'):>2} [{el.get('type'):<4}] "
            f"center=({center.get('x')},{center.get('y')}) "
            f"box=({bbox.get('left')},{bbox.get('top')},{bbox.get('width')}x{bbox.get('height')}) "
            f"conf={el.get('confidence')} label={el.get('label')!r}"
        )

    target_x = 960
    target_y = 540
    if elements:
        first_center = elements[0].get("center") or {}
        target_x = int(first_center.get("x", 960))
        target_y = int(first_center.get("y", 540))

    print(f"[4/4] Executing safe dry_run cursor move payload -> ({target_x}, {target_y}) via enigo...")
    dry_res = await execute_gui_action(
        {
            "action": "move",
            "x": target_x,
            "y": target_y,
            "dry_run": True,
        }
    )
    print(f"      Result: {json.dumps(dry_res)}")
    if not dry_res.get("ok"):
        print("FAIL: dry_run GUI action failed.")
        return 1

    print("PASS: X11 perception (xcap + OmniParser v2) and actuation (enigo) verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
