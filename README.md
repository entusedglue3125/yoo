# Yoo — Freefall-Engineered Dynamic Notch OS Agent

**Yoo** is a cross-platform autonomous voice-and-screen OS agent built on a two-tier streaming Freefall architecture, wrapped in a top-center `boring.notch`-style Dynamic Island UI, and powered by the **Google Gemini API** (`google-genai`) with local Ollama and offline Demo fallbacks.

## Architecture

- `/services/brain` (`yoo` CLI, FastAPI + WebSockets + MCP):
  - `yoo_brain/config.py`: `~/.yoo/.env` + OS keyring persistence, key masking, and hot-reloadable `genai.Client` (`v1beta`).
  - `yoo_brain/screen.py`: Changed-frame `mss.MSS()` screen stream with private/excluded-app redaction and `0-1000` -> physical DPI coordinate calibration.
  - `yoo_brain/a11y.py`: OS Accessibility tree lookup & background action adapter (AT-SPI on Linux).
  - `yoo_brain/line_parser.py`: Streaming `LineParser` executing atomic commands the instant each newline completes.
  - `yoo_brain/grounding.py`: Hybrid `find` pipeline (OS Accessibility -> Gemini Vision / Ollama / Demo).
  - `yoo_brain/engine.py`: Two-tier `decide` + streaming `planner` engine supporting **Dry-Run**, **Background**, **Drive**, and **Guide** modes.
  - `yoo_brain/safety.py`: Deterministic code-enforced safety gate (outbound messages, deletions, payments, passwords, destructive shell), global **Double-`Esc`** kill switch, and **Instant Human Mouse Takeover**.
  - `yoo_brain/live_bridge.py`: Full-duplex Gemini Live (`gemini-4-live`) bidirectional PCM WebSocket (`16kHz` in / `24kHz` out) with barge-in flush.
  - `yoo_brain/mcp_server.py`: Built-in MCP server (`yoo mcp`) exposing `yoo_find`, `yoo_act`, `yoo_screenshot`, and `yoo_set_mode`.
- `/apps/notch-ui` (Electron + React + TypeScript + Tailwind + Framer Motion):
  - Top-center `#000000` Dynamic Notch pill (`180x32` idle, `320x42` live compact, `560px` expanded drawer).
  - Fullscreen click-through targeting reticle overlay (`?view=reticle`).
  - First-run onboarding wizard (`Test & Save Key` + safe Dry-Run reticle demo, `Use Local Ollama`, `Try Demo Mode`) and Drop Shelf.

## Commands

```bash
make doctor   # Check display, OS tools, A11y, Gemini key, and Ollama
make test     # Run brain pytest suite
make build    # Type-check and build notch-ui
make run      # Launch Brain + Dynamic Notch UI (./start.sh)
make mcp      # Start Yoo MCP server over stdio
```

Hotkeys:
- `Alt+Space` (or `Ctrl+Shift+Space`): Toggle Notch drawer.
- `Esc` × 2 (Double-`Esc`) or `Ctrl+Shift+Esc`: Global emergency kill switch.
