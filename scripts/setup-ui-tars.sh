#!/usr/bin/env bash
set -euo pipefail

# Register quantized 4-bit UI-TARS-1.5-7B (~4.6 GB VRAM, fits 6-8 GB GPUs) in local Ollama.
# Source: https://github.com/bytedance/UI-TARS (Q4_K_M GGUF)
MODEL_NAME="${YOO_UI_TARS_MODEL:-ui-tars-1.5:7b-q4_K_M}"
HF_REPO="${YOO_UI_TARS_GGUF_REPO:-mradermacher/UI-TARS-1.5-7B-GGUF}"
HF_FILE="${YOO_UI_TARS_GGUF_FILE:-UI-TARS-1.5-7B.Q4_K_M.gguf}"
TARGET_DIR="$HOME/.yoo/models/ui-tars"

mkdir -p "$TARGET_DIR"
echo "[ui-tars] Checking Ollama..."
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "[ui-tars] Ollama is not running on http://127.0.0.1:11434. Start ollama serve first."
  exit 1
fi

echo "[ui-tars] Downloading quantized $HF_FILE (~4.6 GB) into $TARGET_DIR..."
hf download "$HF_REPO" "$HF_FILE" --local-dir "$TARGET_DIR"

cat > "$TARGET_DIR/Modelfile" <<EOF
FROM $TARGET_DIR/$HF_FILE
PARAMETER temperature 0.1
PARAMETER num_ctx 4096
EOF

echo "[ui-tars] Creating Ollama model '$MODEL_NAME'..."
ollama create "$MODEL_NAME" -f "$TARGET_DIR/Modelfile"
echo "[ui-tars] Ready. Configure YOO_UI_TARS_MODEL=$MODEL_NAME in ~/.yoo/.env or Settings."
