---
id: os-zorin-gnome-hotcorner
name: Zorin OS (GNOME / No-Taskbar Layout)
version: 1.0.0
category: os
source: bundled
os: [linux]
match:
  distro_contains: ["zorin"]
  desktop_contains: ["gnome", "zorin"]
  shell_traits: ["no_taskbar", "hot_corner"]
priority: 80
---

# Zorin OS Navigation Rules

## Opening Activities Overview & Switching Apps
- **Strongly prefer `press super`** to open the Activities Overview (shows open windows, workspace strip, dock, and app search instantly).
- **Fallback only:** `hover 0 0` → `wait 250` (top-left hot corner) — only use if `press super` is unavailable or fails, because `zorin-taskbar` and panel overlays can block the top-left hot-corner barrier.
- **Anti-pattern (DO NOT):** Search for a persistent bottom taskbar or panel icons when `no_taskbar` is active.
- **Direct window switching:** `press alt+tab` (between apps) or `press super+tab`.
- **Launching an app:** Emit `shell "nohup <app> >/dev/null 2>&1 &"` directly, or `press super` → `wait 250` → `type "<app>"` → `press enter`.
- **Switching workspaces:** `press ctrl+alt+left` or `press ctrl+alt+right`.
