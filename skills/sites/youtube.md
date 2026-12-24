---
id: site-youtube
name: YouTube
version: 1.0.0
category: site
source: bundled
os: [linux, macos, windows]
match:
  window_title_contains: ["YouTube"]
  url_domains: ["youtube.com", "youtu.be"]
  keywords: ["youtube", "video"]
priority: 75
---

# YouTube Interaction Rules

- **Avoid hovering ads/auto-previews accidentally:** Click directly on the target video thumbnail or title to open the watch page.
- **Search:** Press `/` to focus the YouTube search bar when the page viewport is focused.
- **Playback shortcuts (watch page):** `press k` or `press space` toggles play/pause, `press m` toggles mute, `press f` toggles fullscreen.
- **Skip ad:** Check for a visible "Skip" / "Skip Ad" button before interacting with player controls.
