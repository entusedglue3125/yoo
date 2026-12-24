---
id: site-media-streaming
name: Media Streaming Sites
version: 1.0.0
category: site
source: bundled
os: [linux, macos, windows]
match:
  url_domains: ["youtube.com", "netflix.com", "twitch.tv", "soundcloud.com", "primevideo.com"]
priority: 75
---

# Media Streaming Interaction Rules

- **Open videos cleanly:** Click the video title or thumbnail center cleanly; avoid lingering and triggering >1s hover previews.
- **Reveal player controls:** `hover` center-bottom of the video player and `wait 200` to reveal hidden player controls before clicking buttons.
- **Keyboard shortcuts (when focused):**
  - YouTube: `k` (play/pause), `f` (fullscreen), `m` (mute), `l` (seek forward), `j` (seek back), `/` (focus search).
  - HTML5 players: `space` (play/pause) only after clicking a neutral player area so the page does not scroll instead.
