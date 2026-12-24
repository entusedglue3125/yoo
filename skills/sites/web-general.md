---
id: site-web-general
name: Web General (Browser Fallback)
version: 1.0.0
category: site
source: bundled
os: [linux, macos, windows]
match:
  wm_class: [google-chrome, Google-chrome, brave-browser, firefox, chromium]
priority: 40
---

# General Web Interaction Rules

- **Routing (on-screen vs. background):** Use direct on-screen visual grounding (`hover`, `click`, `type`, shortcuts) when the browser window is focused or visible; reserve `fetch` / `browse` for background, headless, or read-only lookups.
- **Dismiss overlays first:** Dismiss cookie banners and login overlays (`Accept`, `Reject`, `Close`, or `press escape`) before clicking underlying page content.
- **Never click through dimmed backdrops:** Clear modal/dialog overlays before targeting elements behind them.
- **Navigation & finding text:** Use `press ctrl+l` for URL navigation and `press ctrl+f` to find text on the page.
- **Verify focus before typing:** Confirm the target input field is visibly focused before issuing `type`.
- **Sticky headers & bottom edges:** Scroll slightly (`scroll <x> <y> up` or `down`) if targets sit near sticky headers or bottom edges before clicking.
