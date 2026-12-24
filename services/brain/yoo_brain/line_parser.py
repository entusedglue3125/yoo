"""Freefall streaming LineParser — executes atomic commands the instant each newline completes."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParsedCommand:
    op: str
    args: dict[str, Any]
    raw: str

    def format_badge(self) -> str:
        if self.op in {"click", "double_click", "right_click", "hover", "move"}:
            if "target" in self.args:
                return f'{self.op} "{self.args["target"]}"'
            return f'{self.op} {self.args.get("x")} {self.args.get("y")}'
        if self.op == "find":
            return f'find "{self.args.get("target", "")}"'
        if self.op == "type":
            txt = str(self.args.get("text", ""))
            preview = txt if len(txt) <= 22 else f"{txt[:19]}..."
            return f'type "{preview}"'
        if self.op == "click_id":
            return f'click_id:{self.args.get("som_id")}'
        if self.op == "fill_and_submit":
            txt = str(self.args.get("text", ""))
            preview = txt if len(txt) <= 18 else f"{txt[:15]}..."
            return f'fill_and_submit:{self.args.get("som_id")} "{preview}" submit={self.args.get("submit", True)}'
        if self.op == "scroll_until":
            return f'scroll_until:{self.args.get("target")} {self.args.get("direction", "down")} (max {self.args.get("max_scrolls", 5)})'
        if self.op == "ui_act":
            ops = self.args.get("ops", [])
            return f"ui_act[{len(ops)} ops]"
        if self.op == "key":
            return f'key {"+".join(self.args.get("keys", []))}'
        if self.op == "wait_settle":
            return f'wait_settle {self.args.get("ms", 150)}ms'
        if self.op == "press":
            return f'press {"+".join(self.args.get("keys", []))}'
        if self.op == "scroll":
            return f'scroll {self.args.get("dx", 0)} {self.args.get("dy", 0)}'
        if self.op == "drag":
            if "x" in self.args and "end_x" in self.args:
                return f'drag {self.args["x"]} {self.args["y"]} -> {self.args["end_x"]} {self.args["end_y"]}'
            return f'drag "{self.args.get("start_target", "")}" -> "{self.args.get("end_target", "")}"'
        if self.op == "copy_text":
            if "x" in self.args and "end_x" in self.args:
                return f'copy_text {self.args["x"]} {self.args["y"]} -> {self.args["end_x"]} {self.args["end_y"]}'
            return f'copy_text "{self.args.get("target", "")}"'
        if self.op == "paste_at":
            if "x" in self.args:
                return f'paste_at {self.args["x"]} {self.args["y"]}'
            return f'paste_at "{self.args.get("target", "")}"'
        if self.op == "guide":
            return f'guide "{self.args.get("target", "")}"'
        if self.op == "shell":
            return f'shell "{self.args.get("command", "")}"'
        if self.op == "open":
            return f'open {self.args.get("url", "")}'
        if self.op == "wait":
            return f'wait {self.args.get("ms", 0)}ms'
        if self.op == "say":
            return f'say "{self.args.get("text", "")}"'
        if self.op == "done":
            summary = str(self.args.get("summary") or "").strip()
            return f'done "{summary}"' if summary else "done"
        return self.raw


_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")
_MACRO_PREFIX_RE = re.compile(r"^(click_id|fill_and_submit|scroll_until|ui_act|wait_settle|key)\s*:\s*(.*)$", re.IGNORECASE)


def _strip_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
        return val[1:-1]
    return val


def _parse_bool(val: str | bool, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    lowered = val.strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _parse_som_id_or_label(raw: str) -> int | str:
    stripped = _strip_quotes(raw.strip()).lstrip("#")
    if stripped.isdigit():
        return int(stripped)
    return _strip_quotes(raw.strip())


def _split_ui_act_payload(payload: str) -> list[str]:
    stripped = payload.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            loaded = json.loads(stripped)
            if isinstance(loaded, list):
                return [str(item).strip() for item in loaded if str(item).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in stripped.split(";") if part.strip()]


def parse_command_line(line: str) -> ParsedCommand | None:
    """Parse one atomic Freefall command line into a structured ParsedCommand."""
    cleaned = line.strip()
    if not cleaned or cleaned.startswith("```") or cleaned.startswith("#"):
        return None
    cleaned = _LIST_PREFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return None

    # Handle colon-delimited micro-macros first (preserves spaces/pipes/JSON cleanly)
    macro_match = _MACRO_PREFIX_RE.match(cleaned)
    if macro_match:
        macro_op = macro_match.group(1).lower()
        payload = macro_match.group(2).strip()
        if macro_op == "click_id" and payload:
            som_id = _parse_som_id_or_label(payload)
            return ParsedCommand(op="click_id", args={"som_id": som_id}, raw=cleaned)
        if macro_op == "fill_and_submit" and payload:
            parts = payload.split("|")
            if len(parts) >= 2:
                som_id = _parse_som_id_or_label(parts[0])
                text = _strip_quotes(parts[1])
                submit = _parse_bool(parts[2], default=True) if len(parts) >= 3 else True
                return ParsedCommand(
                    op="fill_and_submit",
                    args={"som_id": som_id, "text": text, "submit": submit},
                    raw=cleaned,
                )
            return None
        if macro_op == "scroll_until" and payload:
            parts = payload.split("|")
            target = _parse_som_id_or_label(parts[0])
            direction = parts[1].strip().lower() if len(parts) >= 2 and parts[1].strip() else "down"
            if direction not in {"up", "down", "left", "right"}:
                direction = "down"
            try:
                max_scrolls = int(parts[2].strip()) if len(parts) >= 3 and parts[2].strip() else 5
            except ValueError:
                max_scrolls = 5
            return ParsedCommand(
                op="scroll_until",
                args={"target": target, "direction": direction, "max_scrolls": max(1, min(max_scrolls, 50))},
                raw=cleaned,
            )
        if macro_op == "ui_act":
            ops = _split_ui_act_payload(payload)
            return ParsedCommand(op="ui_act", args={"ops": ops}, raw=cleaned)
        if macro_op == "wait_settle":
            ms = int(payload) if payload.isdigit() else 150
            return ParsedCommand(op="wait_settle", args={"ms": max(0, min(ms, 10000))}, raw=cleaned)
        if macro_op == "key" and payload:
            combo = payload.lower()
            keys = [k.strip() for k in re.split(r"[\s+]+", combo) if k.strip()]
            return ParsedCommand(op="key", args={"keys": keys}, raw=cleaned)
        return None

    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        tokens = cleaned.split()

    if not tokens:
        return None

    op = tokens[0].lower().replace("-", "_")
    rest = tokens[1:]

    if op in {"click", "double_click", "right_click", "hover", "move"}:
        if len(rest) >= 2 and rest[0].lstrip("-").isdigit() and rest[1].lstrip("-").isdigit():
            label = " ".join(rest[2:]) if len(rest) > 2 else None
            args: dict[str, Any] = {"x": int(rest[0]), "y": int(rest[1])}
            if label:
                args["label"] = label
            return ParsedCommand(op=op, args=args, raw=cleaned)
        if rest:
            return ParsedCommand(op=op, args={"target": _strip_quotes(" ".join(rest))}, raw=cleaned)
        return None

    if op == "find" and rest:
        return ParsedCommand(op="find", args={"target": _strip_quotes(" ".join(rest))}, raw=cleaned)

    if op == "type" and rest:
        return ParsedCommand(op="type", args={"text": _strip_quotes(" ".join(rest))}, raw=cleaned)

    if op == "press" and rest:
        combo = rest[0].lower()
        keys = [k.strip() for k in combo.split("+") if k.strip()] if len(rest) == 1 else [k.lower() for k in rest]
        return ParsedCommand(op="press", args={"keys": keys}, raw=cleaned)

    if op == "key" and rest:
        combo = rest[0].lower()
        keys = [k.strip() for k in combo.split("+") if k.strip()] if len(rest) == 1 else [k.lower() for k in rest]
        return ParsedCommand(op="key", args={"keys": keys}, raw=cleaned)

    if op == "wait_settle":
        ms = int(rest[0]) if rest and rest[0].isdigit() else 150
        return ParsedCommand(op="wait_settle", args={"ms": max(0, min(ms, 10000))}, raw=cleaned)

    if op == "click_id" and rest:
        return ParsedCommand(op="click_id", args={"som_id": _parse_som_id_or_label(rest[0])}, raw=cleaned)

    if op == "ui_act" and rest:
        return ParsedCommand(op="ui_act", args={"ops": _split_ui_act_payload(" ".join(rest))}, raw=cleaned)

    if op == "scroll" and rest:
        dir_map = {"down": (0, -5), "up": (0, 5), "left": (-5, 0), "right": (5, 0)}

        def _is_int(tok: str) -> bool:
            return tok.lstrip("+-").isdigit()

        # scroll <x> <y> <down|up|dx> [dy]
        if len(rest) >= 3 and _is_int(rest[0]) and _is_int(rest[1]):
            px, py = int(rest[0]), int(rest[1])
            third = rest[2].lower()
            if third in dir_map:
                bx, by = dir_map[third]
                amt = int(rest[3]) if len(rest) >= 4 and _is_int(rest[3]) else 5
                dx = (amt if bx > 0 else -amt) if bx != 0 else 0
                dy = (amt if by > 0 else -amt) if by != 0 else 0
                return ParsedCommand(op="scroll", args={"x": px, "y": py, "dx": dx, "dy": dy}, raw=cleaned)
            if len(rest) >= 4 and _is_int(third) and _is_int(rest[3]):
                return ParsedCommand(op="scroll", args={"x": px, "y": py, "dx": int(third), "dy": int(rest[3])}, raw=cleaned)
            if _is_int(third):
                return ParsedCommand(op="scroll", args={"x": px, "y": py, "dx": 0, "dy": int(third)}, raw=cleaned)

        first = rest[0].lower()
        if first in dir_map:
            bx, by = dir_map[first]
            amt = int(rest[1]) if len(rest) >= 2 and _is_int(rest[1]) else 5
            dx = (amt if bx > 0 else -amt) if bx != 0 else 0
            dy = (amt if by > 0 else -amt) if by != 0 else 0
            return ParsedCommand(op="scroll", args={"dx": dx, "dy": dy}, raw=cleaned)
        if len(rest) >= 2 and _is_int(rest[0]) and _is_int(rest[1]):
            return ParsedCommand(op="scroll", args={"dx": int(rest[0]), "dy": int(rest[1])}, raw=cleaned)
        if len(rest) == 1 and _is_int(rest[0]):
            return ParsedCommand(op="scroll", args={"dx": 0, "dy": int(rest[0])}, raw=cleaned)
        return None

    if op in {"drag", "copy_text"} and rest:
        if len(rest) >= 4 and all(t.lstrip("+-").isdigit() for t in rest[:4]):
            return ParsedCommand(
                op=op,
                args={"x": int(rest[0]), "y": int(rest[1]), "end_x": int(rest[2]), "end_y": int(rest[3])},
                raw=cleaned,
            )
        if len(rest) >= 2:
            return ParsedCommand(
                op=op,
                args={"start_target": _strip_quotes(rest[0]), "end_target": _strip_quotes(rest[1])},
                raw=cleaned,
            )
        if op == "copy_text" and len(rest) == 1:
            return ParsedCommand(op="copy_text", args={"target": _strip_quotes(rest[0])}, raw=cleaned)
        return None

    if op == "paste_at" and rest:
        if len(rest) >= 2 and rest[0].lstrip("+-").isdigit() and rest[1].lstrip("+-").isdigit():
            return ParsedCommand(op="paste_at", args={"x": int(rest[0]), "y": int(rest[1])}, raw=cleaned)
        return ParsedCommand(op="paste_at", args={"target": _strip_quotes(" ".join(rest))}, raw=cleaned)

    if op == "wait":
        ms = int(rest[0]) if rest and rest[0].isdigit() else 300
        return ParsedCommand(op="wait", args={"ms": max(0, min(ms, 10000))}, raw=cleaned)

    if op == "shell" and rest:
        return ParsedCommand(op="shell", args={"command": _strip_quotes(" ".join(rest))}, raw=cleaned)

    if op == "open" and rest:
        return ParsedCommand(op="open", args={"url": _strip_quotes(rest[0])}, raw=cleaned)

    if op == "guide" and rest:
        target = _strip_quotes(rest[0])
        message = _strip_quotes(" ".join(rest[1:])) if len(rest) > 1 else f"Look at {target}"
        return ParsedCommand(op="guide", args={"target": target, "message": message}, raw=cleaned)

    if op == "say" and rest:
        return ParsedCommand(op="say", args={"text": _strip_quotes(" ".join(rest))}, raw=cleaned)

    if op == "done":
        summary = _strip_quotes(" ".join(rest)) if rest else ""
        return ParsedCommand(op="done", args={"summary": summary}, raw=cleaned)

    return None


class StreamingLineParser:
    """Incrementally parses streamed LLM text chunks into complete ParsedCommands."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk: str) -> list[ParsedCommand]:
        if not chunk:
            return []
        self._buffer += chunk
        commands: list[ParsedCommand] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            cmd = parse_command_line(line)
            if cmd is not None:
                commands.append(cmd)
        return commands

    def flush(self) -> list[ParsedCommand]:
        if not self._buffer.strip():
            self._buffer = ""
            return []
        cmd = parse_command_line(self._buffer)
        self._buffer = ""
        return [cmd] if cmd is not None else []


LineParser = StreamingLineParser


def parse_batch_ops(ops: list[str] | str) -> list[ParsedCommand]:
    """Parse a list (or JSON/semicolon string) of atomic/compound op strings into ParsedCommands."""
    raw_ops = _split_ui_act_payload(ops) if isinstance(ops, str) else list(ops)
    parsed: list[ParsedCommand] = []
    for item in raw_ops:
        if isinstance(item, ParsedCommand):
            parsed.append(item)
            continue
        cmd = parse_command_line(str(item))
        if cmd is not None:
            parsed.append(cmd)
    return parsed
