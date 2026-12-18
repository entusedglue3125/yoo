#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BRAIN_DIR="$ROOT_DIR/services/brain"
NOTCH_DIR="$ROOT_DIR/apps/notch-ui"

YOO_PORT="${YOO_PORT:-8765}"
while "$BRAIN_DIR/.venv/bin/python" -c "import socket, sys; s = socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1', int(sys.argv[1]))) == 0 else 1)" "$YOO_PORT" 2>/dev/null; do
  YOO_PORT=$((YOO_PORT + 1))
done

export YOO_AGENT_URL="http://127.0.0.1:${YOO_PORT}"
export VITE_AGENT_URL="$YOO_AGENT_URL"

cleanup() {
  if [[ -n "${BRAIN_PID:-}" ]]; then
    kill "$BRAIN_PID" 2>/dev/null || true
  fi
  if [[ -n "${AEC_PID:-}" ]]; then
    kill "$AEC_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if command -v pipewire >/dev/null 2>&1 && [[ -f "$ROOT_DIR/scripts/yoo-aec.conf" ]]; then
  if ! pw-cli ls Node 2>/dev/null | grep -q 'node.name = "yoo_aec_source"'; then
    echo "[yoo] Starting PipeWire WebRTC echo-cancelled mic source (yoo_aec_source)..."
    pipewire -c "$ROOT_DIR/scripts/yoo-aec.conf" >/dev/null 2>&1 &
    AEC_PID=$!
    sleep 0.6
  fi
fi

echo "[yoo] Starting Yoo Brain server on $YOO_AGENT_URL..."
(
  cd "$BRAIN_DIR"
  exec "$BRAIN_DIR/.venv/bin/yoo" serve --host 127.0.0.1 --port "$YOO_PORT"
) &
BRAIN_PID=$!

for _ in $(seq 1 30); do
  if curl -fsS "$YOO_AGENT_URL/health" >/dev/null 2>&1; then
    echo "[yoo] Brain server ready."
    break
  fi
  sleep 0.4
done

echo "[yoo] Launching Yoo Dynamic Notch UI..."
cd "$NOTCH_DIR"
npm run electron:dev
