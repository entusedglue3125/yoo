"""KV-cache-friendly rolling context window ported from MiniSkydive.

Three-tier memory architecture:
1. Permanent immutable prefix (never evicted):
   - Message 0 (`role="system"`): immutable system prompt.
   - Early pinned prefix zone (`pin_prefix_tokens`, capped at 45% of `input_budget`):
     explicitly pinned anchor turns + opening `(user, assistant)` pairs locked at the front.
2. Short / medium window (<= `evict_high_ratio`, default 90% of `input_budget`):
   - Pure append-only alternating `user -> assistant -> ...` with zero mutation.
3. Long window (> `evict_high_ratio` -> hysteresis block compaction to `evict_target_ratio`, default 65%):
   - Compacts oldest unpinned middle `(user, assistant)` pairs into ONE timestamped text-only
     summary pair placed right after the pinned prefix zone while preserving strict alternation.
"""

from __future__ import annotations

import base64
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


def format_ts(ts: float | None = None) -> str:
    """Format a unix timestamp as `YYYY-MM-DD HH:MM:SS.mmm`."""
    t = ts if ts is not None else time.time()
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def estimate_text_tokens(text: str) -> int:
    """CJK-aware token estimate (~1.2 tokens/CJK char, ~0.25 tokens/other char, +4 overhead)."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, math.ceil(cjk * 1.2 + other / 4.0) + 4)


@dataclass
class FrameRef:
    """Lightweight image reference attached to a context turn."""

    seq: int
    data_b64: str = ""
    mime_type: str = "image/jpeg"
    width: int = 0
    height: int = 0
    ts: float = field(default_factory=time.time)
    token_estimate: int | None = None

    @classmethod
    def from_bytes(
        cls,
        seq: int,
        raw: bytes,
        *,
        mime_type: str = "image/jpeg",
        width: int = 0,
        height: int = 0,
        ts: float | None = None,
        token_estimate: int | None = None,
    ) -> "FrameRef":
        return cls(
            seq=seq,
            data_b64=base64.b64encode(raw).decode("ascii"),
            mime_type=mime_type,
            width=width,
            height=height,
            ts=ts if ts is not None else time.time(),
            token_estimate=token_estimate,
        )

    def data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.data_b64}"

    def estimate_image_tokens(self, default_tokens: int) -> int:
        if self.token_estimate is not None and self.token_estimate > 0:
            return self.token_estimate
        return default_tokens


@dataclass
class ContextConfig:
    """Budget and hysteresis configuration for `RollingContextWindow`."""

    max_tokens: int = 128_000
    reserve_output_tokens: int = 4_096
    pin_prefix_tokens: int = 4_096
    keep_initial_frame: bool = True
    evict_high_ratio: float = 0.90
    evict_target_ratio: float = 0.65
    rollover_idle_ratio: float = 0.85
    image_token_estimate: int = 1_200
    compact_evicted_summary: bool = True
    max_summary_chars: int = 2_400


@dataclass
class ContextTurn:
    role: str  # "user" | "assistant"
    text: str
    frame: FrameRef | None = None
    extra_frames: list[FrameRef] = field(default_factory=list)
    ts: float = field(default_factory=time.time)
    tag: str = ""
    pinned: bool = False

    def all_frames(self) -> list[FrameRef]:
        out: list[FrameRef] = []
        if self.frame is not None:
            out.append(self.frame)
        if self.extra_frames:
            out.extend(self.extra_frames)
        return out


def _compact_turn_snippet(turn: ContextTurn) -> str:
    """Produce a single compact timestamped text-only line summarizing an evicted turn."""
    ts_str = format_ts(turn.ts)
    lines = [ln.strip() for ln in turn.text.splitlines() if ln.strip()]
    keep = [
        ln
        for ln in lines
        if not ln.startswith(("Emit the next", "Return strict JSON", "Completed step:", "Timestamp:"))
    ]
    body = " | ".join(keep) if keep else turn.text.strip()
    body = re.sub(r"\s+", " ", body)
    if len(body) > 160:
        body = body[:157] + "..."
    if turn.frame is not None and turn.extra_frames:
        img_tag = f" [img seq={turn.frame.seq}..{turn.extra_frames[-1].seq}]"
    elif turn.frame is not None:
        img_tag = f" [img seq={turn.frame.seq}]"
    else:
        img_tag = ""
    return f"- [{ts_str}] ({turn.role}){img_tag}: {body}"


class RollingContextWindow:
    """Append-only KV-cache-friendly rolling multimodal context window."""

    def __init__(self, system_prompt: str, cfg: ContextConfig | None = None) -> None:
        self.system_prompt = system_prompt
        self.cfg = cfg or ContextConfig()
        self._effective_max_tokens: int = self.cfg.max_tokens
        self._turns: list[ContextTurn] = []
        self._evicted_turns: int = 0
        self._eviction_events: int = 0
        self._prefix_epoch: int = 0
        self._needs_prefill: bool = False
        self._prefill_count: int = 0
        self._last_prefill_ms: float | None = None
        self._archived_lines: list[str] = []
        self._last_reported_prompt_tokens: int | None = None
        self._last_cached_tokens: int | None = None

    @property
    def effective_max_tokens(self) -> int:
        return self._effective_max_tokens

    def set_server_max_model_len(self, server_max_len: int | None) -> int:
        """Clamp window to the deployed server's max_model_len if smaller."""
        if isinstance(server_max_len, int) and server_max_len >= 4096:
            self._effective_max_tokens = min(self.cfg.max_tokens, server_max_len)
        return self._effective_max_tokens

    @property
    def input_budget(self) -> int:
        return max(256, self._effective_max_tokens - self.cfg.reserve_output_tokens)

    @property
    def needs_prefill(self) -> bool:
        return self._needs_prefill

    def mark_prefilled(self, elapsed_ms: float) -> None:
        self._needs_prefill = False
        self._prefill_count += 1
        self._last_prefill_ms = round(elapsed_ms, 1)

    @property
    def prefix_epoch(self) -> int:
        return self._prefix_epoch

    @property
    def cache_hit_ratio(self) -> float | None:
        if (
            self._last_reported_prompt_tokens
            and self._last_reported_prompt_tokens > 0
            and self._last_cached_tokens is not None
        ):
            return self._last_cached_tokens / float(self._last_reported_prompt_tokens)
        return None

    def set_system_prompt(self, system_prompt: str) -> bool:
        """Update Message 0 only when the prompt text actually changes."""
        if system_prompt == self.system_prompt:
            return False
        self.system_prompt = system_prompt
        self._prefix_epoch += 1
        if self._turns:
            self._needs_prefill = True
        self._last_cached_tokens = None
        return True

    def clear(self) -> None:
        self._turns.clear()
        self._archived_lines.clear()
        self._evicted_turns = 0
        self._eviction_events = 0
        self._prefix_epoch += 1
        self._last_reported_prompt_tokens = None
        self._last_cached_tokens = None

    def record_usage(self, usage: dict[str, Any] | None) -> None:
        """Track reported `prompt_tokens` and `cached_tokens` / `prompt_cache_hit_tokens`."""
        if not isinstance(usage, dict):
            return
        pt = usage.get("prompt_tokens")
        if isinstance(pt, int) and pt > 0:
            self._last_reported_prompt_tokens = pt
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
            self._last_cached_tokens = details["cached_tokens"]
        elif isinstance(usage.get("prompt_cache_hit_tokens"), int):
            self._last_cached_tokens = usage["prompt_cache_hit_tokens"]

    def _turn_tokens(self, turn: ContextTurn) -> int:
        tok = estimate_text_tokens(turn.text)
        for fr in turn.all_frames():
            tok += fr.estimate_image_tokens(self.cfg.image_token_estimate)
        return tok

    def _total_tokens(self) -> int:
        return estimate_text_tokens(self.system_prompt) + sum(self._turn_tokens(t) for t in self._turns)

    def _pinned_prefix_end_index(self) -> int:
        """Index immediately after the permanently locked prefix zone.

        Guarantees:
        1. System prompt (Message 0) is always kept outside `self._turns`.
        2. Explicitly pinned anchor turns are kept when `cfg.keep_initial_frame` is True.
        3. Additional opening `(user, assistant)` pairs fitting within `pin_prefix_tokens`
           (capped at 45% of `input_budget`) are locked permanently.
        4. Never pins past `len(self._turns) - 2`.
        """
        sys_tokens = estimate_text_tokens(self.system_prompt)
        pin_budget = max(0, min(self.cfg.pin_prefix_tokens, int(self.input_budget * 0.45)))
        acc = sys_tokens
        idx = 0
        max_pin_idx = max(0, len(self._turns) - 2)

        while idx < max_pin_idx:
            t = self._turns[idx]
            if t.tag == "compaction_summary_user":
                break
            pair_len = (
                2
                if (t.role == "user" and idx + 1 < max_pin_idx and self._turns[idx + 1].role == "assistant")
                else 1
            )
            pair_tokens = sum(self._turn_tokens(self._turns[k]) for k in range(idx, idx + pair_len))
            explicitly_pinned = t.pinned and self.cfg.keep_initial_frame
            within_pin_budget = pin_budget > 0 and (acc + pair_tokens <= pin_budget)
            if explicitly_pinned or within_pin_budget:
                acc += pair_tokens
                idx += pair_len
            else:
                break
        return idx

    def append_user(
        self,
        text: str,
        *,
        frame: FrameRef | None = None,
        extra_frames: list[FrameRef] | None = None,
        tag: str = "",
        pinned: bool = False,
        ts: float | None = None,
    ) -> bool:
        """Append a user turn preserving strict user/assistant alternation.
        Returns True if hysteresis compaction ran."""
        if self._turns and self._turns[-1].role == "user":
            self._turns.append(
                ContextTurn(role="assistant", text="(interrupted before reply)", tag="interrupted")
            )
        stamp = format_ts(ts)
        stamped = text if text.startswith("[") else f"[{stamp}] {text}"
        self._turns.append(
            ContextTurn(
                role="user",
                text=stamped,
                frame=frame,
                extra_frames=list(extra_frames or []),
                ts=ts if ts is not None else time.time(),
                tag=tag,
                pinned=pinned,
            )
        )
        return self._maybe_block_evict()

    def append_assistant(self, text: str, *, tag: str = "", ts: float | None = None) -> None:
        """Append an assistant reply directly after the user turn it answered."""
        self._turns.append(
            ContextTurn(
                role="assistant",
                text=text,
                frame=None,
                ts=ts if ts is not None else time.time(),
                tag=tag,
            )
        )

    def _build_compaction_pair(self) -> list[ContextTurn]:
        max_chars = max(400, self.cfg.max_summary_chars)
        kept_lines: list[str] = []
        used = 0
        for line in reversed(self._archived_lines):
            if used + len(line) + 1 > max_chars and kept_lines:
                break
            kept_lines.append(line)
            used += len(line) + 1
        kept_lines.reverse()
        summary_text = (
            "[ARCHIVED MEMORY SUMMARY — older middle turns compacted to preserve KV-cache window budget; "
            "full verbatim log & screenshot paths are persisted in history.txt]\n"
            + "\n".join(kept_lines)
        )
        now = time.time()
        return [
            ContextTurn(role="user", text=summary_text, frame=None, ts=now, tag="compaction_summary_user"),
            ContextTurn(
                role="assistant",
                text="Acknowledged archived summary. Continuing with full awareness of earlier context and history.txt.",
                frame=None,
                ts=now,
                tag="compaction_summary_assistant",
            ),
        ]

    def _compact_to_target(self, total: int, *, keep_tail: int) -> bool:
        target_limit = int(self.input_budget * self.cfg.evict_target_ratio)
        pin_end = self._pinned_prefix_end_index()

        if (
            pin_end + 1 < len(self._turns)
            and self._turns[pin_end].tag == "compaction_summary_user"
            and self._turns[pin_end + 1].tag == "compaction_summary_assistant"
        ):
            total -= self._turn_tokens(self._turns[pin_end]) + self._turn_tokens(self._turns[pin_end + 1])
            del self._turns[pin_end : pin_end + 2]

        evicted_objs: list[ContextTurn] = []
        idx = pin_end
        while total > target_limit and idx + 2 <= len(self._turns) - keep_tail:
            t = self._turns[idx]
            if t.role == "user" and self._turns[idx + 1].role == "assistant":
                pair = self._turns[idx : idx + 2]
                total -= self._turn_tokens(pair[0]) + self._turn_tokens(pair[1])
                del self._turns[idx : idx + 2]
                evicted_objs.extend(pair)
            else:
                break

        if not evicted_objs:
            return False

        if self.cfg.compact_evicted_summary:
            for turn in evicted_objs:
                self._archived_lines.append(_compact_turn_snippet(turn))
            if len(self._archived_lines) > 200:
                self._archived_lines = self._archived_lines[-200:]
            self._turns[pin_end:pin_end] = self._build_compaction_pair()

        self._evicted_turns += len(evicted_objs)
        self._eviction_events += 1
        self._prefix_epoch += 1
        self._needs_prefill = True
        return True

    def _maybe_block_evict(self) -> bool:
        """Zero eviction below `evict_high_ratio`; hysteresis compaction back to `evict_target_ratio`."""
        total = self._total_tokens()
        high_limit = int(self.input_budget * self.cfg.evict_high_ratio)
        if total <= high_limit:
            return False
        return self._compact_to_target(total, keep_tail=1)

    def should_idle_rollover(self) -> bool:
        """True if context crossed `rollover_idle_ratio` (default 85% of input budget)."""
        return self._total_tokens() >= int(self.input_budget * self.cfg.rollover_idle_ratio)

    def rollover_for_prefill(self) -> bool:
        """Proactively compact older unpinned turns while idle after output completes."""
        total = self._total_tokens()
        idle_limit = int(self.input_budget * self.cfg.rollover_idle_ratio)
        if total < idle_limit:
            return False
        return self._compact_to_target(total, keep_tail=2)

    def prune_old_images(self, *, keep_recent_frames: int = 3) -> int:
        """Replace older inline base64 images with `[archived img seq=... in history.txt]` markers."""
        frames_seen = 0
        pruned = 0
        for turn in reversed(self._turns):
            turn_frames = turn.all_frames()
            if not turn_frames:
                continue
            if frames_seen < keep_recent_frames:
                frames_seen += len(turn_frames)
                continue
            seqs = ",".join(str(f.seq) for f in turn_frames)
            turn.frame = None
            turn.extra_frames.clear()
            marker = f"[archived img seq={seqs} in history.txt]"
            if marker not in turn.text:
                turn.text = f"{turn.text}\n{marker}"
            pruned += len(turn_frames)
        if pruned:
            self._prefix_epoch += 1
        return pruned

    def messages(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible multimodal message list aligned with KV-cache prefix."""
        out: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        for turn in self._turns:
            out.append(self._format_message(turn.role, turn.text, turn.all_frames()))
        return out

    def messages_with_ephemeral_user(
        self,
        text: str,
        *,
        frame: FrameRef | None = None,
        extra_frames: list[FrameRef] | None = None,
        ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return prompt messages with a trailing probe user turn WITHOUT mutating rolling state."""
        out = self.messages()
        if self._turns and self._turns[-1].role == "user":
            out.append({"role": "assistant", "content": "(interrupted before reply)"})
        stamp = format_ts(ts)
        stamped = text if text.startswith("[") else f"[{stamp}] {text}"
        frames: list[FrameRef] = []
        if frame is not None:
            frames.append(frame)
        if extra_frames:
            frames.extend(extra_frames)
        out.append(self._format_message("user", stamped, frames))
        return out

    @staticmethod
    def _format_message(role: str, text: str, frames: list[FrameRef] | FrameRef | None) -> dict[str, Any]:
        if frames is None:
            frame_list: list[FrameRef] = []
        elif isinstance(frames, FrameRef):
            frame_list = [frames]
        else:
            frame_list = list(frames)
        if not frame_list:
            return {"role": role, "content": text}
        parts: list[dict[str, Any]] = []
        if text:
            parts.append({"type": "text", "text": text})
        for fr in frame_list:
            parts.append({"type": "image_url", "image_url": {"url": fr.data_url()}})
        return {"role": role, "content": parts}

    def stats(self) -> dict[str, Any]:
        sys_tok = estimate_text_tokens(self.system_prompt)
        hist_tok = sum(self._turn_tokens(t) for t in self._turns)
        pin_end = self._pinned_prefix_end_index()
        pinned_tok = sys_tok + sum(self._turn_tokens(t) for t in self._turns[:pin_end])
        imgs = sum(len(t.all_frames()) for t in self._turns)
        return {
            "max_tokens": self.cfg.max_tokens,
            "effective_max_tokens": self._effective_max_tokens,
            "input_budget": self.input_budget,
            "pin_prefix_tokens": self.cfg.pin_prefix_tokens,
            "pinned_turns": pin_end,
            "pinned_tokens": pinned_tok,
            "estimated_tokens": sys_tok + hist_tok,
            "last_reported_prompt_tokens": self._last_reported_prompt_tokens,
            "last_cached_tokens": self._last_cached_tokens,
            "cache_hit_ratio": self.cache_hit_ratio,
            "kept_turns": len(self._turns),
            "attached_images": imgs,
            "initial_frame_pinned": any(t.pinned and t.frame is not None for t in self._turns),
            "has_compaction_summary": any(t.tag == "compaction_summary_user" for t in self._turns),
            "evicted_turns": self._evicted_turns,
            "eviction_events": self._eviction_events,
            "prefix_epoch": self._prefix_epoch,
            "needs_prefill": self._needs_prefill,
            "prefill_count": self._prefill_count,
            "last_prefill_ms": self._last_prefill_ms,
        }
