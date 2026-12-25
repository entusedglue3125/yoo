#!/usr/bin/env python3
"""Offline Trace2Skill batch consolidation CLI (proposes SKILL.md diffs without overwriting files)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_BRAIN_DIR = Path(__file__).resolve().parents[1] / "services" / "brain"
if str(_BRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_BRAIN_DIR))

from yoo_brain.learner import consolidate_skills  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Propose conflict-free SKILL.md diffs from episode traces.")
    parser.add_argument("--limit", type=int, default=100, help="Maximum recent episodes to scan.")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON output.")
    args = parser.parse_args()

    result = consolidate_skills(limit=args.limit)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"Scanned {result['episodes_scanned']} episodes -> {result['proposal_count']} proposal(s).")
    for prop in result["proposals"]:
        print(f"\n=== {prop['scope_type']}:{prop['scope_key']} (errors={prop['error_count']}, slow_success={prop['success_count']}) ===")
        if prop["diff"]:
            print(prop["diff"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
