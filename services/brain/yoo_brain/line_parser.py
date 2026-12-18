"""Freefall streaming LineParser — executes atomic commands the instant each newline completes."""

from __future__ import annotations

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
        if self.op in {"click", "double_click", "right_click"}:
            if "target" in self.args:
                return f'{self.op} "{self.args["target"]}"'
            return f'{self.op} {self.args.get("x")} {self.args.get("y")}'
        if self.op == "find":
            return f'find "{self.args.get("target", "")}"'
        if self.op == "type":
            txt = str(self.args.get("text", ""))
            preview = txt if len(txt) <= 22 else f"{txt[:19]}..."
            return f'type "{preview}"'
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
        return self.raw


_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


def _strip_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
        return val[1:-1]
    return val


def parse_command_line(line: str) -> ParsedCommand | None:
    """Parse one atomic Freefall command line into a structured ParsedCommand."""
    cleaned = line.strip()
    if not cleaned or cleaned.startswith("```") or cleaned.startswith("#"):
        return None
    cleaned = _LIST_PREFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return None

    try:
        tokens = shlex.split(cleaned)
    except ValueError:
        tokens = cleaned.split()

    if not tokens:
        return None

    op = tokens[0].lower().replace("-", "_")
    rest = tokens[1:]

    if op in {"click", "double_click", "right_click"}:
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
