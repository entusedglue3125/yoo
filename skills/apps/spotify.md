---
id: app-spotify-desktop
name: Spotify (Desktop & Web)
version: 1.0.0
category: app
source: bundled
os: [linux, macos, windows]
match:
  wm_class: [spotify, Spotify]
  window_title_contains: ["Spotify"]
  url_domains: ["open.spotify.com"]
  keywords: ["spotify", "song", "track", "playlist"]
priority: 92
---

# Spotify Interaction Rules

## Playing a Specific Track from a Playlist or Search Results
- **Anti-pattern (DO NOT):** Single-click the song **title text** — that opens the track/album detail/preview page instead of playing the track.
- **Preferred GUI flow:**
  1. `hover` over the track row's empty horizontal space or left track-index cell (avoid underlined title/artist/album text links).
  2. `wait 150` so the row highlights gray and reveals the inline Play triangle button.
  3. Either `click` the revealed inline Play button on the left side of the row, **OR** `double_click` the highlighted non-link row area.
- **Verification cue:** Bottom playback bar track title updates, Play turns to Pause, or playback status reports `Playing`.

## Search & Focus Shortcuts
- Quick search: `press ctrl+k` (or `press ctrl+l` to focus the search input).
- Toggle play/pause when Spotify is focused: `press space`.

## Optional Linux Background Shortcut (MPRIS / `playerctl`)
- When the user asks for playback control without picking a specific row (play/pause, next, previous, or checking what is playing), `playerctl -p spotify play-pause`, `next`, `previous`, or `status` may be used if `playerctl` is installed (still subject to Yoo's safety rules).
- Always use the GUI `hover` → `double_click` / inline Play flow above when selecting a specific track from a list.
