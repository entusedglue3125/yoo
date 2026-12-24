---
id: workflow-autobrowse
name: AutoBrowse Trace-and-Improve Loop
version: 1.0.0
category: workflow
source: bundled
os: [linux, macos, windows]
match:
  keywords: ["autobrowse", "trace", "improve skill", "web workflow", "site skill", "self-improve", "retry"]
priority: 46
---

# AutoBrowse — Local Trace-and-Improve Loop

Continuously harden Yoo's website workflows using the existing reflection loop and `~/.yoo/memory.db` without bloating memory or requiring cloud services.

## Reflection Trigger Policy

Run reflection **only** when a web episode:
- Retried one or more steps (`had_retries=true`),
- Failed verification (`verified_ok=false`),
- Received negative user feedback (`user_feedback="negative"`), or
- Included an explicit user correction note (`correction_note` non-empty).

Clean single-pass successes never trigger reflection or write new rules.

## Single-Hypothesis Improvement Loop

1. **Inspect the compact trace** — Review the failed/retried episode steps in `~/.yoo/memory.db` (`command`, `op`, `verified`, `evidence`, `correction_hint`).
2. **Isolate one cause** — Identify the exact turn that broke (stale ref, missing wait, SPA shell fetched instead of rendered, overlay blocking clicks, wrong field interaction).
3. **Form one generalizable hypothesis** — Write one concise procedural rule:
   - **Fast path**: direct URL or shortcut to skip unnecessary navigation.
   - **Tool choice**: use direct on-screen visual grounding for active browser windows; use `fetch` (`format="markdown"`) for background static reads and `browse` CLI (`get markdown` for reading, `snapshot` for refs) only for background/headless/explicit CDP tasks.
   - **Selector / timing heuristic**: e.g., use `browse fill` instead of `type`, or wait for dropdown/spinner before `snapshot`.
   - **Failure recovery**: safe fallback when a selector or page load fails.
4. **Quarantine first, promote on corroboration** — Reflection-derived rules enter `~/.yoo/memory.db` as `status="candidate"`. Only after corroboration (2+ hits) or explicit user confirmation (`teach_rule`) are they promoted to `status="active"` and appended to `~/.yoo/skills/learned/learned-site-<domain>.md`.
5. **Keep memory compact** — Never store raw HTML dumps, cookies, session tokens, or screen pixel coordinates. Learned site skill files are deduplicated and capped to the most recent rules.

## Verification

- Confirmed `site` rules live in `~/.yoo/memory.db` (`status='active'`) and `~/.yoo/skills/learned/learned-site-<domain>.md`.
- Clean web tasks leave lesson count unchanged (`should_reflect=false`).
