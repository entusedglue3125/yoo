#!/usr/bin/env bash
set -euo pipefail

rm -f \
  "$HOME/.local/share/applications/yoo.desktop" \
  "$HOME/.local/bin/yoo-app" \
  "$HOME/.local/bin/yoo" \
  "$HOME/.local/share/icons/hicolor/scalable/apps/yoo.svg" \
  "$HOME/.local/share/icons/hicolor/256x256/apps/yoo.png"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$HOME/.local/share/applications" || true
fi

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "$HOME/.local/share/icons/hicolor" || true
fi

echo "[yoo-uninstall] Removed Yoo desktop application entries and symlinks."
