---
id: site-web-verification
name: Web Navigation & Verification Rules
version: 1.0.0
category: site
source: bundled
os: [linux, macos, windows]
match:
  keywords: ["filter", "sort", "verify", "address", "download", "checkout", "receipt", "order", "form", "submit", "compare", "results"]
priority: 42
---

# Web Navigation & Verification Rules (ported from NVIDIA/NOCA)

- **Refresh element targets after page changes:** Whenever navigation, modal open/close, filtering, or scrolling alters the DOM, re-observe before clicking indexed controls or cached coordinates.
- **Preserve case-sensitive values:** Normalized page text can drop capitalization. Read case-sensitive values (IDs, codes, filenames, URLs) directly from interactive element labels or screenshots.
- **Confirm filters and sort order:** After applying search filters or sort dropdowns, read the final visible page to confirm they actually took effect before reporting results.
- **Ignore partial downloads:** When checking browser downloads, wait until temporary suffixes (`.crdownload`, `.part`, `.tmp`) disappear before treating the file as complete.
- **On-screen vs. background routing:** Drive focused/visible browser windows directly with on-screen grounding; use `fetch` for background static HTML/JSON checks, and `browse` CLI / CDP DOM actions only for background automation or when an explicit CDP session is already attached.
- **Sensitive pages:** Pause immediately on login, MFA, or payment prompts so the user can complete them directly.

## Verification
- The address bar and visible final page content both match the user's requested destination, filters, and sort order.
- Any submitted form shows an explicit confirmation/receipt state on screen.
- Any downloaded file exists without `.crdownload`, `.part`, or `.tmp` suffix.
