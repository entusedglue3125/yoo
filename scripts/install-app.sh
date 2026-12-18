#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NOTCH_DIR="$ROOT_DIR/apps/notch-ui"
BRAIN_DIR="$ROOT_DIR/services/brain"

echo "[yoo-install] Building production Notch UI..."
(cd "$NOTCH_DIR" && npm run build)

chmod +x "$ROOT_DIR/scripts/yoo-app.sh" "$ROOT_DIR/scripts/uninstall-app.sh"

mkdir -p \
  "$HOME/.local/bin" \
  "$HOME/.local/share/applications" \
  "$HOME/.local/share/icons/hicolor/scalable/apps" \
  "$HOME/.local/share/icons/hicolor/256x256/apps"

ln -sf "$ROOT_DIR/scripts/yoo-app.sh" "$HOME/.local/bin/yoo-app"
ln -sf "$BRAIN_DIR/.venv/bin/yoo" "$HOME/.local/bin/yoo"

cp "$NOTCH_DIR/assets/yoo-icon.svg" "$HOME/.local/share/icons/hicolor/scalable/apps/yoo.svg"
cp "$NOTCH_DIR/assets/yoo-icon.png" "$HOME/.local/share/icons/hicolor/256x256/apps/yoo.png"

DESKTOP_FILE="$HOME/.local/share/applications/yoo.desktop"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Name=Yoo
GenericName=Autonomous OS Agent
Comment=Dynamic Notch OS Agent with Gemini Live Voice
Exec=$HOME/.local/bin/yoo-app
Icon=yoo
Terminal=false
Type=Application
Categories=Utility;Accessibility;
StartupWMClass=yoo-notch-ui
Keywords=AI;Gemini;Voice;Assistant;Notch;Automation;
EOF

chmod 644 "$DESKTOP_FILE"

if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "$DESKTOP_FILE"
fi

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$HOME/.local/share/applications" || true
fi

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor" || true
fi

echo "[yoo-install] Installed Yoo desktop application:"
echo "  Desktop entry: $DESKTOP_FILE"
echo "  App launcher:  $HOME/.local/bin/yoo-app"
echo "  CLI binary:    $HOME/.local/bin/yoo"
echo "  Icons:         $HOME/.local/share/icons/hicolor/{scalable,256x256}/apps/yoo.{svg,png}"
