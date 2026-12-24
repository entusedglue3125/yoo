---
id: site-social-feeds
name: Social Feeds
version: 1.0.0
category: site
source: bundled
os: [linux, macos, windows]
match:
  url_domains: ["x.com", "twitter.com", "reddit.com", "linkedin.com", "instagram.com"]
priority: 70
---

# Social Feed Interaction Rules

- **Target exact action icons:** Click the exact bottom action icons (like, reply, repost) instead of empty card space (which opens the thread or modal).
- **Wait after scrolling feeds:** After scrolling infinite feeds, `wait 300` for layout stabilization before clicking.
- **Close lightboxes safely:** Use `press escape` to close image or post lightboxes instead of browser Back.
