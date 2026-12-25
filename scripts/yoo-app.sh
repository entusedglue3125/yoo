#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
BRAIN_DIR="$ROOT_DIR/services/brain"
NOTCH_DIR="$ROOT_DIR/apps/notch-ui"
PY_BIN="$BRAIN_DIR/.venv/bin/python"
YOO_BIN="$BRAIN_DIR/.venv/bin/yoo"
ELECTRON_BIN="$NOTCH_DIR/node_modules/.bin/electron"
LOG_DIR="$HOME/.yoo"
LOG_FILE="$LOG_DIR/yoo.log"
MAX_LOG_BYTES=$((5 * 1024 * 1024))

mkdir -p "$LOG_DIR"
if [[ -f "$LOG_FILE" ]]; then
  log_size="$(stat -c%s "$LOG_FILE" 2>/dev/null || echo 0)"
  if [[ "$log_size" -ge "$MAX_LOG_BYTES" ]]; then
    mv -f "$LOG_FILE" "${LOG_FILE}.1"
  fi
fi

exec > >(tee -a "$LOG_FILE") 2>&1

# Preflight checks
for bin in "$PY_BIN" "$YOO_BIN" "$ELECTRON_BIN"; do
  if [[ ! -x "$bin" ]]; then
    echo "[yoo-app] ERROR: Missing required executable: $bin" >&2
    exit 1
  fi
done
if ! command -v curl >/dev/null 2>&1; then
  echo "[yoo-app] ERROR: Missing required command on PATH: curl" >&2
  exit 1
fi

YOO_PORT="${YOO_PORT:-8765}"
while "$PY_BIN" -c "import socket, sys; s = socket.socket(); s.settimeout(0.2); sys.exit(0 if s.connect_ex(('127.0.0.1', int(sys.argv[1]))) == 0 else 1)" "$YOO_PORT"; do
  YOO_PORT=$((YOO_PORT + 1))
done

export YOO_AGENT_URL="http://127.0.0.1:${YOO_PORT}"
export YOO_PRODUCTION="1"
export YOO_CLIENT_TOKEN="${YOO_CLIENT_TOKEN:-$("$PY_BIN" -c 'import secrets; print(secrets.token_hex(32))')}"

CLEANUP_DONE=0
kill_group() {
  local pid="$1"
  local label="$2"
  [[ -n "$pid" ]] || return 0
  if ! kill -0 "$pid" 2>/dev/null; then
    wait "$pid" 2>/dev/null || true
    return 0
  fi
  echo "[yoo-app] Stopping $label (pid=$pid)..."
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return 0
    fi
    sleep 0.1
  done
  echo "[yoo-app] Escalating SIGKILL for $label (pid=$pid)..."
  kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

cleanup() {
  if [[ "$CLEANUP_DONE" -eq 1 ]]; then
    return 0
  fi
  CLEANUP_DONE=1
  kill_group "${BRAIN_PID:-}" "Brain server"
  kill_group "${AEC_PID:-}" "PipeWire AEC"
}
trap cleanup EXIT INT TERM

if command -v pipewire >/dev/null 2>&1 && command -v pw-cli >/dev/null 2>&1 && [[ -f "$ROOT_DIR/scripts/yoo-aec.conf" ]]; then
  if ! pw-cli ls Node 2>/dev/null | grep -q 'node.name = "yoo_aec_source"'; then
    echo "[yoo-app] Starting PipeWire WebRTC echo-cancelled mic source (yoo_aec_source)..."
    setsid pipewire -c "$ROOT_DIR/scripts/yoo-aec.conf" >/dev/null 2>&1 &
    AEC_PID=$!
    for _ in $(seq 1 15); do
      if pw-cli ls Node 2>/dev/null | grep -q 'node.name = "yoo_aec_source"'; then
        break
      fi
      if ! kill -0 "$AEC_PID" 2>/dev/null; then
        echo "[yoo-app] WARN: PipeWire AEC exited early; continuing without yoo_aec_source." >&2
        AEC_PID=""
        break
      fi
      sleep 0.1
    done
  fi
fi

echo "[yoo-app] Starting Brain server on $YOO_AGENT_URL..."
setsid env -C "$BRAIN_DIR" "$YOO_BIN" serve --host 127.0.0.1 --port "$YOO_PORT" &
BRAIN_PID=$!

ready=0
for _ in $(seq 1 40); do
  if ! kill -0 "$BRAIN_PID" 2>/dev/null; then
    echo "[yoo-app] ERROR: Brain server exited unexpectedly before becoming healthy." >&2
    exit 1
  fi
  if curl -fsS --max-time 1 "$YOO_AGENT_URL/health" >/dev/null 2>&1; then
    ready=1
    echo "[yoo-app] Brain server ready."
    break
  fi
  sleep 0.3
done

if [[ "$ready" -ne 1 ]]; then
  echo "[yoo-app] ERROR: Brain server failed to become healthy on $YOO_AGENT_URL within timeout." >&2
  exit 1
fi

echo "[yoo-app] Launching Yoo Dynamic Notch..."
"$ELECTRON_BIN" "$NOTCH_DIR"
