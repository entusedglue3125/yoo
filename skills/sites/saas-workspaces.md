---
id: site-saas-workspaces
name: SaaS Workspaces
version: 1.0.0
category: site
source: bundled
os: [linux, macos, windows]
match:
  url_domains: ["mail.google.com", "docs.google.com", "drive.google.com", "github.com", "notion.so", "figma.com", "linear.app"]
priority: 75
---

# SaaS Workspace Interaction Rules

- **Prefer command/search palettes:** Use `press ctrl+k` or `/` instead of navigating nested sidebars whenever available.
- **Scroll the right pane:** `hover` inside the specific scrollable pane before issuing `scroll` so the outer window does not scroll instead.
- **Hover-revealed row actions:** For hover-revealed row actions (Gmail, Drive, Notion), `hover` the row → `wait 150` → click the revealed icon.
