---
id: app-chromium-browser
name: Chromium / Chrome / Brave Browser
version: 1.0.0
category: app
source: bundled
os: [linux, macos, windows]
match:
  wm_class: [google-chrome, brave-browser, chromium, firefox, Brave-browser]
  window_title_contains: ["Chrome", "Brave", "Chromium", "Firefox"]
  keywords: ["tab", "address bar", "browser", "bookmark"]
priority: 60
---

# Browser Navigation Rules

- **Focus address bar:** `press ctrl+l` before typing a URL or search query.
- **New tab / close tab:** `press ctrl+t` / `press ctrl+w`.
- **Find text on page:** `press ctrl+f`.
- **Scrolling:** Always use `scroll <x> <y> down` or `scroll <x> <y> up` over the main page viewport; never click links to scroll.
- **Hover menus:** If a toolbar icon or nav item shows a dropdown only on hover, emit `hover` first and inspect the updated frame before clicking.
