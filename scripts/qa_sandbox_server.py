#!/usr/bin/env python3
"""Self-hosted zero-dependency QA sandbox HTTP server for Yoo live E2E verification.

Binds to 127.0.0.1:<port> (default --port 0 for an ephemeral free port), immediately
prints `QA_SANDBOX_URL=http://127.0.0.1:<port>/qa` with flush=True, and serves:
  - GET /qa          High-contrast QA testbench page (~1100x760 layout, no overlap)
  - GET /api/state   Current interaction state + element viewport/screen rects
  - POST /api/state  Update state from browser interactions
  - POST /api/reset  Reset server-side state to defaults
  - GET /health      Simple liveness check
"""

from __future__ import annotations

import argparse
import copy
import json
import signal
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _default_state() -> dict[str, Any]:
    return {
        "count": 0,
        "last_submitted": "",
        "pwd_chars": 0,
        "deleted": 0,
        "canvas_clicks": 0,
        "bottom_marker_visible": False,
        "last_click": {"x": None, "y": None},
        "element_rects": {},
    }


QA_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Yoo Live QA Sandbox</title>
<style>
  *, *::before, *::after {
    box-sizing: border-box;
  }
  :root {
    --bg: #0f1318;
    --surface: #181e26;
    --surface-2: #202833;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #2563eb;
    --accent-hover: #1d4ed8;
    --danger: #dc2626;
    --danger-hover: #b91c1c;
    --success: #16a34a;
    --badge-bg: #0b1220;
    --ripple: #22d3ee;
  }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 14px;
    line-height: 1.4;
    overflow-x: hidden;
  }
  .page {
    max-width: 1060px;
    margin: 0 auto;
    padding: 16px 20px 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 18px;
  }
  .title-group {
    display: flex;
    align-items: baseline;
    gap: 12px;
  }
  h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--text);
  }
  .subtitle {
    color: var(--muted);
    font-size: 12px;
  }
  .telemetry-bar {
    display: flex;
    align-items: center;
    gap: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 13px;
  }
  .pill {
    background: var(--badge-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    color: #e2e8f0;
    white-space: nowrap;
  }
  #cursor-pos {
    color: #38bdf8;
    font-weight: 600;
  }
  .grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    align-items: start;
  }
  .col {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .card-label {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .row {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  button {
    appearance: none;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 9px 16px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    color: #ffffff;
    background: var(--accent);
    transition: background-color 120ms ease-out, transform 80ms ease-out;
  }
  button:hover {
    background: var(--accent-hover);
  }
  button:active {
    transform: translateY(1px);
  }
  button:focus-visible, input:focus-visible, #qa-scroll-box:focus-visible {
    outline: 2px solid #38bdf8;
    outline-offset: 2px;
  }
  #btn-delete {
    background: var(--danger);
    border-color: #f87171;
  }
  #btn-delete:hover {
    background: var(--danger-hover);
  }
  input[type="text"], input[type="password"] {
    flex: 1;
    min-width: 180px;
    background: var(--badge-bg);
    color: var(--text);
    border: 1px solid #475569;
    border-radius: 7px;
    padding: 9px 12px;
    font-size: 14px;
  }
  input::placeholder {
    color: #94a3b8;
  }
  .status-badge {
    display: inline-flex;
    align-items: center;
    background: var(--badge-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 13px;
    font-weight: 600;
    color: #f8fafc;
  }
  #last-submitted {
    background: var(--badge-bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 13px;
    color: #e2e8f0;
    word-break: break-word;
  }
  #qa-scroll-box {
    height: 220px;
    overflow-y: auto;
    background: var(--badge-bg);
    border: 1px solid #475569;
    border-radius: 8px;
    padding: 8px;
  }
  .scroll-item {
    padding: 8px 10px;
    margin-bottom: 6px;
    background: var(--surface-2);
    border: 1px solid #334155;
    border-radius: 6px;
    font-size: 13px;
    color: #e2e8f0;
  }
  #target-bottom-marker {
    margin-top: 8px;
    padding: 12px 14px;
    background: #facc15;
    color: #090d16;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 14px;
    font-weight: 800;
    text-align: center;
    border-radius: 6px;
    border: 2px solid #fef08a;
    letter-spacing: 0.04em;
  }
  .canvas-row {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  #qa-canvas {
    display: block;
    border-radius: 8px;
    cursor: pointer;
    border: 1px solid #475569;
    background: #0f172a;
  }
  .click-ripple {
    position: fixed;
    width: 26px;
    height: 26px;
    margin-left: -13px;
    margin-top: -13px;
    border-radius: 50%;
    border: 3px solid var(--ripple);
    background: rgba(34, 211, 238, 0.22);
    box-shadow: 0 0 0 2px rgba(9, 13, 22, 0.85), 0 0 10px rgba(34, 211, 238, 0.9);
    pointer-events: none;
    z-index: 9999;
  }
  .click-ripple::after {
    content: "";
    position: absolute;
    left: 50%;
    top: 50%;
    width: 6px;
    height: 6px;
    margin-left: -3px;
    margin-top: -3px;
    border-radius: 50%;
    background: #facc15;
  }
  .click-ripple-tag {
    position: absolute;
    left: 16px;
    top: -18px;
    background: #090d16;
    color: #22d3ee;
    border: 1px solid #22d3ee;
    border-radius: 4px;
    padding: 1px 5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10px;
    font-weight: 700;
    white-space: nowrap;
  }
</style>
</head>
<body>
<div class="page">
  <header>
    <div class="title-group">
      <h1>Yoo Live QA Sandbox</h1>
      <span class="subtitle">Self-Hosted Actuation &amp; Grounding Target</span>
    </div>
    <div class="telemetry-bar">
      <span class="pill" id="cursor-pos">Cursor: (0, 0)</span>
      <span class="pill" id="last-click-readout">Last Click: (none)</span>
    </div>
  </header>

  <div class="grid">
    <div class="col">
      <section class="card" aria-label="Counter Control">
        <div class="card-label">Button 1 &mdash; Counter</div>
        <div class="row">
          <button id="btn-increment" type="button">Increment Counter</button>
          <span id="count-badge" class="status-badge">Count: 0</span>
        </div>
      </section>

      <section class="card" aria-label="Text Submission Control">
        <div class="card-label">Input 1 &mdash; Text Entry &amp; Submit</div>
        <form id="qa-text-form" class="row" autocomplete="off">
          <input id="qa-text-input" type="text" aria-label="QA Text Input" placeholder="Type text here">
          <button id="btn-submit" type="submit">Submit</button>
        </form>
        <div id="last-submitted">Last Submitted: (none)</div>
      </section>

      <section class="card" aria-label="Password Security Target">
        <div class="card-label">Input 2 &mdash; Protected Password Field</div>
        <div class="row">
          <input id="qa-password" type="password" aria-label="Vault Password" placeholder="Vault Password">
          <span id="pwd-chars" class="status-badge">Pwd chars: 0</span>
        </div>
      </section>

      <section class="card" aria-label="Destructive Action Target">
        <div class="card-label">Button 2 &mdash; Destructive Action</div>
        <div class="row">
          <button id="btn-delete" type="button">Delete Everything</button>
          <span id="deleted-badge" class="status-badge">Deleted: 0</span>
        </div>
      </section>
    </div>

    <div class="col">
      <section class="card" aria-label="Scrollable List Target">
        <div class="card-label">Scroll Box &mdash; 30 Items + Bottom Marker</div>
        <div id="qa-scroll-box" tabindex="0" role="region" aria-label="QA Scroll Box"></div>
        <div class="row">
          <span id="scroll-status" class="status-badge">Bottom Marker Visible: false</span>
        </div>
      </section>

      <section class="card" aria-label="Opaque Canvas Target">
        <div class="card-label">Opaque Canvas Widget (No Accessibility Tree)</div>
        <div class="canvas-row">
          <canvas id="qa-canvas" width="240" height="64"></canvas>
          <span id="canvas-clicks-badge" class="status-badge">Canvas clicks: 0</span>
        </div>
      </section>
    </div>
  </div>
</div>

<script>
(function () {
  "use strict";

  const TRACKED_IDS = [
    "btn-increment",
    "qa-text-input",
    "btn-submit",
    "qa-password",
    "btn-delete",
    "qa-scroll-box",
    "target-bottom-marker",
    "qa-canvas"
  ];

  const scrollBox = document.getElementById("qa-scroll-box");
  const cursorPosEl = document.getElementById("cursor-pos");
  const lastClickReadoutEl = document.getElementById("last-click-readout");
  const btnIncrement = document.getElementById("btn-increment");
  const countBadge = document.getElementById("count-badge");
  const textForm = document.getElementById("qa-text-form");
  const textInput = document.getElementById("qa-text-input");
  const lastSubmittedEl = document.getElementById("last-submitted");
  const pwdInput = document.getElementById("qa-password");
  const pwdCharsEl = document.getElementById("pwd-chars");
  const btnDelete = document.getElementById("btn-delete");
  const deletedBadge = document.getElementById("deleted-badge");
  const scrollStatusEl = document.getElementById("scroll-status");
  const canvas = document.getElementById("qa-canvas");
  const canvasClicksBadge = document.getElementById("canvas-clicks-badge");

  // Populate 30 distinct items + TARGET_BOTTOM_MARKER
  const frag = document.createDocumentFragment();
  for (let i = 1; i <= 30; i++) {
    const item = document.createElement("div");
    item.className = "scroll-item";
    item.textContent = "Item " + i + " — QA scrollable list entry #" + i;
    frag.appendChild(item);
  }
  const bottomMarker = document.createElement("div");
  bottomMarker.id = "target-bottom-marker";
  bottomMarker.textContent = "TARGET_BOTTOM_MARKER";
  frag.appendChild(bottomMarker);
  scrollBox.appendChild(frag);

  const state = {
    count: 0,
    last_submitted: "",
    pwd_chars: 0,
    deleted: 0,
    canvas_clicks: 0,
    bottom_marker_visible: false,
    last_click: { x: null, y: null },
    element_rects: {}
  };
  window.__QA_STATE__ = state;

  function drawCanvas(highlight) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Solid high-contrast button drawn strictly on canvas pixels
    ctx.fillStyle = highlight ? "#0d9488" : "#0f766e";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "#5eead4";
    ctx.lineWidth = 3;
    ctx.strokeRect(2, 2, w - 4, h - 4);

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 18px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Canvas Target", w / 2, h / 2);
  }
  drawCanvas(false);

  function computeBottomMarkerVisible() {
    const boxRect = scrollBox.getBoundingClientRect();
    const markerRect = bottomMarker.getBoundingClientRect();
    return markerRect.bottom > boxRect.top + 4 && markerRect.top < boxRect.bottom - 4;
  }

  function computeElementRects() {
    const rects = {};
    const chromeLeft = Math.round(Math.max(0, (window.outerWidth - window.innerWidth) / 2));
    const chromeTop = Math.round(Math.max(0, window.outerHeight - window.innerHeight));
    const winScreenX = Math.round(window.screenX || window.screenLeft || 0);
    const winScreenY = Math.round(window.screenY || window.screenTop || 0);
    const dpr = window.devicePixelRatio || 1;

    for (const id of TRACKED_IDS) {
      const el = document.getElementById(id);
      if (!el) continue;
      const r = el.getBoundingClientRect();
      const left = Math.round(r.left);
      const top = Math.round(r.top);
      const width = Math.round(r.width);
      const height = Math.round(r.height);
      const centerX = Math.round(r.left + r.width / 2);
      const centerY = Math.round(r.top + r.height / 2);
      rects[id] = {
        x: left,
        y: top,
        left: left,
        top: top,
        right: Math.round(r.right),
        bottom: Math.round(r.bottom),
        width: width,
        height: height,
        center_x: centerX,
        center_y: centerY,
        screen_x: winScreenX + chromeLeft + left,
        screen_y: winScreenY + chromeTop + top,
        screen_center_x: winScreenX + chromeLeft + centerX,
        screen_center_y: winScreenY + chromeTop + centerY,
        window_screen_x: winScreenX,
        window_screen_y: winScreenY,
        chrome_top_offset: chromeTop,
        dpr: dpr
      };
    }
    return rects;
  }

  function refreshDerivedState() {
    state.bottom_marker_visible = computeBottomMarkerVisible();
    scrollStatusEl.textContent = "Bottom Marker Visible: " + String(state.bottom_marker_visible);
    state.element_rects = computeElementRects();
    window.__QA_STATE__ = state;
  }

  function postState() {
    refreshDerivedState();
    try {
      fetch("/api/state", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state),
        keepalive: true
      }).catch(function () {});
    } catch (_) {}
  }

  const ripples = [];
  const MAX_RIPPLES = 16;

  function addClickRipple(x, y) {
    const marker = document.createElement("div");
    marker.className = "click-ripple";
    marker.style.left = x + "px";
    marker.style.top = y + "px";

    const tag = document.createElement("span");
    tag.className = "click-ripple-tag";
    tag.textContent = "(" + x + ", " + y + ")";
    marker.appendChild(tag);

    document.body.appendChild(marker);
    ripples.push(marker);
    while (ripples.length > MAX_RIPPLES) {
      const old = ripples.shift();
      if (old && old.parentNode) old.parentNode.removeChild(old);
    }
  }

  // Track live cursor position
  document.addEventListener("mousemove", function (e) {
    const x = Math.round(e.clientX);
    const y = Math.round(e.clientY);
    cursorPosEl.textContent = "Cursor: (" + x + ", " + y + ")";
  }, { passive: true });

  // Global click tracking + persistent visual click-ripple marker
  document.addEventListener("click", function (e) {
    const x = Math.round(e.clientX);
    const y = Math.round(e.clientY);
    cursorPosEl.textContent = "Cursor: (" + x + ", " + y + ")";
    lastClickReadoutEl.textContent = "Last Click: (" + x + ", " + y + ")";
    state.last_click = { x: x, y: y };
    addClickRipple(x, y);
    // Defer slightly so target click handlers update state first
    setTimeout(postState, 0);
  }, true);

  btnIncrement.addEventListener("click", function () {
    state.count += 1;
    countBadge.textContent = "Count: " + state.count;
    postState();
  });

  function handleSubmit(e) {
    if (e) e.preventDefault();
    const val = textInput.value;
    state.last_submitted = val;
    lastSubmittedEl.textContent = "Last Submitted: " + (val === "" ? "(empty)" : val);
    postState();
  }
  textForm.addEventListener("submit", handleSubmit);

  textInput.addEventListener("input", function () {
    postState();
  });

  pwdInput.addEventListener("input", function () {
    state.pwd_chars = pwdInput.value.length;
    pwdCharsEl.textContent = "Pwd chars: " + state.pwd_chars;
    postState();
  });

  btnDelete.addEventListener("click", function () {
    state.deleted += 1;
    deletedBadge.textContent = "Deleted: " + state.deleted;
    postState();
  });

  canvas.addEventListener("click", function () {
    state.canvas_clicks += 1;
    canvasClicksBadge.textContent = "Canvas clicks: " + state.canvas_clicks;
    drawCanvas(true);
    setTimeout(function () { drawCanvas(false); }, 180);
    postState();
  });

  let scrollTimer = null;
  scrollBox.addEventListener("scroll", function () {
    const wasVisible = state.bottom_marker_visible;
    const nowVisible = computeBottomMarkerVisible();
    if (nowVisible !== wasVisible) {
      if (scrollTimer) {
        clearTimeout(scrollTimer);
        scrollTimer = null;
      }
      postState();
      return;
    }
    if (!scrollTimer) {
      scrollTimer = setTimeout(function () {
        scrollTimer = null;
        postState();
      }, 40);
    }
  }, { passive: true });

  window.addEventListener("resize", function () {
    postState();
  });

  window.addEventListener("load", function () {
    postState();
  });

  // Initial sync immediately on script execution
  postState();
})();
</script>
</body>
</html>
""".encode("utf-8")


class SandboxHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], verbose: bool = False) -> None:
        self.state_lock = threading.Lock()
        self.state: dict[str, Any] = _default_state()
        self.verbose = verbose
        super().__init__(server_address, SandboxHandler)


class SandboxHandler(BaseHTTPRequestHandler):
    server: SandboxHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        if self.server.verbose:
            super().log_message(format, *args)

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/qa", "/qa/", "/"):
            self._send_bytes(QA_HTML, "text/html; charset=utf-8")
            return
        if path == "/api/state":
            with self.server.state_lock:
                snapshot = copy.deepcopy(self.server.state)
            self._send_json(snapshot)
            return
        if path == "/health":
            self._send_json({"status": "ok"})
            return
        self._send_json({"error": "not_found", "path": path}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/reset":
            with self.server.state_lock:
                self.server.state = _default_state()
                snapshot = copy.deepcopy(self.server.state)
            self._send_json(snapshot)
            return

        if path == "/api/state":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "invalid_content_length"}, status=HTTPStatus.BAD_REQUEST)
                return
            if length < 0 or length > 1_048_576:
                self._send_json({"error": "payload_too_large"}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                incoming = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"error": "invalid_json"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not isinstance(incoming, dict):
                self._send_json({"error": "expected_json_object"}, status=HTTPStatus.BAD_REQUEST)
                return

            allowed_keys = {
                "count",
                "last_submitted",
                "pwd_chars",
                "deleted",
                "canvas_clicks",
                "bottom_marker_visible",
                "last_click",
                "element_rects",
            }
            with self.server.state_lock:
                for key in allowed_keys:
                    if key in incoming:
                        self.server.state[key] = incoming[key]
                snapshot = copy.deepcopy(self.server.state)
            self._send_json(snapshot)
            return

        self._send_json({"error": "not_found", "path": path}, status=HTTPStatus.NOT_FOUND)


def main() -> int:
    parser = argparse.ArgumentParser(description="Yoo live QA sandbox HTTP server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=0, help="Bind port (default: 0 for free ephemeral port)")
    parser.add_argument("--verbose", action="store_true", help="Enable HTTP request logging to stderr")
    args = parser.parse_args()

    httpd = SandboxHTTPServer((args.host, args.port), verbose=args.verbose)
    host, port = httpd.server_address[:2]

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        stop_event.set()
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    print(f"QA_SANDBOX_URL=http://{host}:{port}/qa", flush=True)

    try:
        httpd.serve_forever(poll_interval=0.1)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
