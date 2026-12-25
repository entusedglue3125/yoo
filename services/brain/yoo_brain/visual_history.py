"""Persistent visual history store (`frames/` + `history.txt` + `events.jsonl`) ported from MiniSkydive."""

from __future__ import annotations

import json
import re
import shlex
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from yoo_brain.context_window import format_ts

_LINE_TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)\]")
_SCREENSHOT_RE = re.compile(
    r"\[SCREENSHOT:([^\]]+)\]\s+seq=(\d+)\s+size=(\d+)x(\d+)\s+file=(\S+)"
)
_FULL_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_ONLY_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?$")
_REL_DUR_RE = re.compile(
    r"^(\d+(?:\.\d+)?)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)$",
    re.IGNORECASE,
)
_INT_RANGE_RE = re.compile(r"^(\d+)\s*(?:-|\.\.)\s*(\d+)$")


@dataclass
class StoredFrame:
    """Frame loaded back from persistent storage."""

    image_bytes: bytes
    width: int
    height: int
    seq: int
    ts: float
    mime_type: str = "image/jpeg"
    saved_path: str = ""

    @property
    def ts_str(self) -> str:
        return format_ts(self.ts)


@dataclass
class HistoryRecallResult:
    start_ts_str: str
    end_ts_str: str
    keyword: str = ""
    lines: list[str] = field(default_factory=list)
    frames: list[StoredFrame] = field(default_factory=list)
    total_matched_lines: int = 0
    total_matched_frames: int = 0
    range_desc: str = ""

    def format_text(self, max_chars: int = 3800) -> str:
        scope = self.range_desc or f"{self.start_ts_str} .. {self.end_ts_str}"
        header = (
            f"Window: {scope}"
            + (f" | filter={self.keyword!r}" if self.keyword else "")
            + f" | matched_lines={self.total_matched_lines} | attached_screenshots={len(self.frames)}/{self.total_matched_frames}"
        )
        if not self.lines:
            return header + "\n(No archived events found in this range.)"
        body_lines: list[str] = []
        used = len(header) + 1
        for ln in self.lines:
            if used + len(ln) + 1 > max_chars:
                body_lines.append("... (truncated; narrow the time/turn range)")
                break
            body_lines.append(ln)
            used += len(ln) + 1
        if self.frames:
            frame_list = ", ".join(
                f"seq={f.seq}@{f.ts_str}({f.width}x{f.height})" for f in self.frames
            )
            body_lines.append(f"[Attached recalled screenshots in chronological order: {frame_list}]")
        return header + "\n" + "\n".join(body_lines)


def _parse_ts_str(raw: str, *, default_date: datetime | None = None) -> datetime | None:
    s = raw.strip().replace("T", " ")
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    base = default_date or datetime.now()
    for fmt in ("%H:%M:%S.%f", "%H:%M:%S", "%H:%M"):
        try:
            t = datetime.strptime(s, fmt)
            return base.replace(hour=t.hour, minute=t.minute, second=t.second, microsecond=t.microsecond)
        except ValueError:
            pass
    return None


def _parse_relative_seconds(tok: str) -> float | None:
    m = _REL_DUR_RE.match(tok.strip())
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("d"):
        return val * 86400.0
    if unit.startswith("h"):
        return val * 3600.0
    if unit.startswith("m"):
        return val * 60.0
    return val


def _sample_evenly(items: list[StoredFrame], max_items: int) -> list[StoredFrame]:
    if max_items <= 0 or len(items) <= max_items:
        return items[: max(0, max_items)]
    if max_items == 1:
        return [items[-1]]
    n = len(items)
    indices = [round(i * (n - 1) / (max_items - 1)) for i in range(max_items)]
    seen: set[int] = set()
    out: list[StoredFrame] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            out.append(items[idx])
    return out


def parse_recall_directive(directive: str) -> dict[str, Any] | None:
    """Parse a recall directive (`last 5m`, `HH:MM:SS-HH:MM:SS`, `turns X-Y`, `seq X-Y`, or keyword)."""
    text = (directive or "").strip()
    if not text:
        return None
    first_line = text.splitlines()[0].strip()
    m = re.match(r"^(?:recall_history|search_history)\b(.*)$", first_line, re.IGNORECASE)
    rest = m.group(1).strip() if m else first_line

    base_res: dict[str, Any] = {
        "start": None,
        "end": None,
        "last_seconds": None,
        "keyword": "",
        "range_kind": None,
        "range_start": None,
        "range_end": None,
    }
    if not rest:
        return {**base_res, "last_seconds": 300.0}

    try:
        tokens = shlex.split(rest)
    except ValueError:
        tokens = rest.split()
    if not tokens:
        return {**base_res, "last_seconds": 300.0}

    # Form 0: `turns|entries|steps|seq|frames <A>-<B>` or `<A> <B>`
    if tokens[0].lower() in ("turn", "turns", "entry", "entries", "step", "steps", "seq", "frames") and len(tokens) >= 2:
        rk = "seq" if tokens[0].lower() in ("seq", "frames") else "entries"
        m_rng = _INT_RANGE_RE.match(tokens[1])
        if m_rng:
            a, b = int(m_rng.group(1)), int(m_rng.group(2))
            kw = " ".join(tokens[2:]).strip()
            return {**base_res, "range_kind": rk, "range_start": min(a, b), "range_end": max(a, b), "keyword": kw}
        if tokens[1].isdigit():
            a = int(tokens[1])
            idx_next = 2
            if idx_next < len(tokens) and tokens[idx_next].lower() in ("to", "~", "-", ".."):
                idx_next += 1
            if idx_next < len(tokens) and tokens[idx_next].isdigit():
                b = int(tokens[idx_next])
                kw = " ".join(tokens[idx_next + 1 :]).strip()
                return {**base_res, "range_kind": rk, "range_start": min(a, b), "range_end": max(a, b), "keyword": kw}
            kw = " ".join(tokens[2:]).strip()
            return {**base_res, "range_kind": rk, "range_start": a, "range_end": a, "keyword": kw}

    # Expand compact `HH:MM:SS-HH:MM:SS` or `HH:MM..HH:MM`
    expanded: list[str] = []
    for tok in tokens:
        if ".." in tok and not tok.startswith(".."):
            parts = [p for p in tok.split("..", 1) if p]
            if len(parts) == 2 and _TIME_ONLY_RE.match(parts[0]) and _TIME_ONLY_RE.match(parts[1]):
                expanded.extend(parts)
                continue
        if "-" in tok and not re.match(r"^\d{4}-\d{2}-\d{2}", tok):
            parts = [p for p in tok.split("-", 1) if p]
            if len(parts) == 2 and _TIME_ONLY_RE.match(parts[0]) and _TIME_ONLY_RE.match(parts[1]):
                expanded.extend(parts)
                continue
        expanded.append(tok)

    cleaned: list[str] = []
    i = 0
    while i < len(expanded):
        tok = expanded[i]
        if (
            re.match(r"^\d{4}-\d{2}-\d{2}$", tok)
            and i + 1 < len(expanded)
            and _TIME_ONLY_RE.match(expanded[i + 1])
        ):
            cleaned.append(f"{tok} {expanded[i + 1]}")
            i += 2
            continue
        if tok.lower() in ("to", "~", "->", "—", "–") and cleaned:
            i += 1
            continue
        cleaned.append(tok)
        i += 1

    # Form 1: `last <duration> [keyword...]`
    if cleaned and cleaned[0].lower() == "last" and len(cleaned) >= 2:
        secs = _parse_relative_seconds(cleaned[1])
        if secs is not None:
            kw = " ".join(cleaned[2:]).strip()
            return {**base_res, "last_seconds": secs, "keyword": kw}
        if len(cleaned) >= 3:
            secs = _parse_relative_seconds(cleaned[1] + cleaned[2])
            if secs is not None:
                kw = " ".join(cleaned[3:]).strip()
                return {**base_res, "last_seconds": secs, "keyword": kw}

    # Form 2: `<start_ts> [<end_ts>] [keyword...]`
    is_ts = lambda s: bool(_FULL_DT_RE.match(s) or _DATE_ONLY_RE.match(s) or _TIME_ONLY_RE.match(s))
    if cleaned and is_ts(cleaned[0]):
        start = cleaned[0]
        if len(cleaned) >= 2 and is_ts(cleaned[1]):
            end = cleaned[1]
            kw = " ".join(cleaned[2:]).strip()
        else:
            end = start if _DATE_ONLY_RE.match(start) else None
            kw = " ".join(cleaned[1:]).strip()
        return {**base_res, "start": start, "end": end, "keyword": kw}

    # Form 3: relative duration without `last` (e.g. `5m`)
    if cleaned:
        secs = _parse_relative_seconds(cleaned[0])
        if secs is not None:
            kw = " ".join(cleaned[1:]).strip()
            return {**base_res, "last_seconds": secs, "keyword": kw}

    # Form 4: keyword-only fallback
    return {**base_res, "keyword": " ".join(cleaned).strip()}


class VisualHistoryStore:
    """Append-only visual history store persisting `frames/`, `history.txt`, and `events.jsonl`."""

    def __init__(self, runs_dir: str | Path, session_id: str | None = None) -> None:
        self.session_id = session_id or (
            datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        )
        self.runs_root = Path(runs_dir).expanduser()
        self.session_dir = self.runs_root / self.session_id
        self.frames_dir = self.session_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.session_dir / "history.txt"
        self.events_path = self.session_dir / "events.jsonl"
        self._event_seq = 0
        self._writer_id = uuid.uuid4().hex
        self._entry_cache: dict[str, tuple[int, int, list[tuple[datetime, list[str], Path]]]] = {}
        self.last_frame_seq = 0
        if not self.history_path.exists():
            self._append_line(f"=== YO SESSION {self.session_id} STARTED AT {format_ts()} ===")
        else:
            self.last_frame_seq = self._scan_max_frame_seq(self.history_path)
            self._append_line(f"=== YO SESSION {self.session_id} RESUMED AT {format_ts()} ===")

    @staticmethod
    def _scan_max_frame_seq(path: Path) -> int:
        max_seq = 0
        try:
            for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
                m = _SCREENSHOT_RE.search(ln)
                if m:
                    max_seq = max(max_seq, int(m.group(2)))
        except OSError:
            pass
        return max_seq

    def _append_line(self, line: str) -> None:
        with self.history_path.open("a", encoding="utf-8") as fh:
            fh.write(line.rstrip("\n") + "\n")

    def _append_event(self, kind: str, *, ts: float | None = None, **fields: Any) -> None:
        self._event_seq += 1
        t = ts if ts is not None else time.time()
        rec = {
            "idx": self._event_seq,
            "event_id": uuid.uuid4().hex,
            "writer_id": self._writer_id,
            "ts": round(t, 3),
            "ts_str": format_ts(t),
            "kind": kind,
            **fields,
        }
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def save_frame(
        self,
        image_bytes: bytes,
        *,
        width: int = 0,
        height: int = 0,
        label: str = "frame",
        seq: int | None = None,
        ts: float | None = None,
        mime_type: str = "image/jpeg",
    ) -> StoredFrame:
        """Persist raw JPEG/PNG frame bytes to `frames/seq_XXXX_<label>_<stamp>.<ext>`."""
        t = ts if ts is not None else time.time()
        if seq is None:
            self.last_frame_seq += 1
            frame_seq = self.last_frame_seq
        else:
            frame_seq = seq
            if seq > self.last_frame_seq:
                self.last_frame_seq = seq

        safe_label = re.sub(r"[^a-zA-Z0-9_-]", "_", label)[:32] or "frame"
        stamp = datetime.fromtimestamp(t).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        ext = "png" if "png" in mime_type.lower() else "jpg"
        fname = f"seq_{frame_seq:04d}_{safe_label}_{stamp}.{ext}"
        fpath = self.frames_dir / fname
        fpath.write_bytes(image_bytes)
        rel = f"frames/{fname}"
        ts_str = format_ts(t)
        self._append_line(
            f"[{ts_str}] [SCREENSHOT:{safe_label}] seq={frame_seq} size={width}x{height} file={rel}"
        )
        self._append_event(
            "screenshot",
            ts=t,
            label=safe_label,
            seq=frame_seq,
            width=width,
            height=height,
            file=rel,
        )
        return StoredFrame(
            image_bytes=image_bytes,
            width=width,
            height=height,
            seq=frame_seq,
            ts=t,
            mime_type=mime_type,
            saved_path=str(fpath),
        )

    def log_user_input(self, text: str, *, source: str = "user", ts: float | None = None) -> None:
        self._append_line(f"[{format_ts(ts)}] [USER:{source}] {text}")
        self._append_event("user_input", ts=ts, source=source, text=text)

    def log_event(self, tag: str, message: str, *, ts: float | None = None, **fields: Any) -> None:
        self._append_line(f"[{format_ts(ts)}] [{tag}] {message}")
        self._append_event(tag.lower(), ts=ts, message=message, **fields)

    def _parse_entries(self) -> list[tuple[datetime, list[str], Path]]:
        if not self.history_path.is_file():
            return []
        try:
            st = self.history_path.stat()
        except OSError:
            return []
        key = str(self.history_path)
        cached = self._entry_cache.get(key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]

        entries: list[tuple[datetime, list[str], Path]] = []
        current_dt: datetime | None = None
        current_lines: list[str] = []
        try:
            raw_lines = self.history_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        for ln in raw_lines:
            m = _LINE_TS_RE.match(ln)
            if m:
                dt = _parse_ts_str(m.group(1))
                if dt is not None:
                    if current_dt is not None and current_lines:
                        entries.append((current_dt, current_lines, self.session_dir))
                    current_dt = dt
                    current_lines = [ln]
                    continue
            if ln.startswith("  ") and current_dt is not None:
                current_lines.append(ln)
        if current_dt is not None and current_lines:
            entries.append((current_dt, current_lines, self.session_dir))
        self._entry_cache[key] = (st.st_mtime_ns, st.st_size, entries)
        return entries

    def _load_frame_from_line(self, dt: datetime, line: str, *, owner_dir: Path | None = None) -> StoredFrame | None:
        m = _SCREENSHOT_RE.search(line)
        if not m:
            return None
        seq = int(m.group(2))
        w = int(m.group(3))
        h = int(m.group(4))
        rel = m.group(5)
        base_dir = (owner_dir or self.session_dir).resolve()
        fpath = (base_dir / rel).resolve()
        try:
            fpath.relative_to(base_dir)
        except ValueError:
            return None
        if not fpath.is_file():
            return None
        raw = fpath.read_bytes()
        mime = "image/png" if fpath.suffix.lower() == ".png" else "image/jpeg"
        return StoredFrame(
            image_bytes=raw,
            width=w,
            height=h,
            seq=seq,
            ts=dt.timestamp(),
            mime_type=mime,
            saved_path=str(fpath),
        )

    def recall_window(
        self,
        directive: str,
        *,
        max_frames: int = 5,
        max_lines: int = 80,
    ) -> HistoryRecallResult:
        """Recall archived events and evenly sampled frames for a directive string."""
        parsed = parse_recall_directive(directive) or {"last_seconds": 300.0, "keyword": ""}
        entries = self._parse_entries()
        if not entries:
            now_s = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return HistoryRecallResult(
                start_ts_str=parsed.get("start") or now_s,
                end_ts_str=parsed.get("end") or now_s,
                keyword=parsed.get("keyword", ""),
            )

        range_kind = parsed.get("range_kind")
        range_start = parsed.get("range_start")
        range_end = parsed.get("range_end")
        start = parsed.get("start")
        end = parsed.get("end")
        last_seconds = parsed.get("last_seconds")
        keyword = parsed.get("keyword", "") or ""
        range_desc = ""

        if range_kind == "entries" and range_start is not None and range_end is not None:
            lo = max(1, range_start)
            hi = min(len(entries), range_end)
            in_window = entries[lo - 1 : hi]
            start_dt = in_window[0][0] if in_window else entries[0][0]
            end_dt = in_window[-1][0] if in_window else entries[-1][0]
            range_desc = f"entries #{lo}..#{hi} ({start_dt.strftime('%H:%M:%S')}..{end_dt.strftime('%H:%M:%S')})"
        elif range_kind == "seq" and range_start is not None and range_end is not None:
            in_window = []
            seq_dts: list[datetime] = []
            for dt, blk, o in entries:
                m = _SCREENSHOT_RE.search(blk[0])
                if m and range_start <= int(m.group(2)) <= range_end:
                    in_window.append((dt, blk, o))
                    seq_dts.append(dt)
            start_dt = seq_dts[0] if seq_dts else entries[0][0]
            end_dt = seq_dts[-1] if seq_dts else entries[-1][0]
            range_desc = f"frame seq {range_start}..{range_end}"
        else:
            ref_date = entries[-1][0]
            start_dt = None
            end_dt = None
            if last_seconds is not None and last_seconds > 0:
                end_dt = entries[-1][0]
                start_dt = end_dt - timedelta(seconds=last_seconds)
            else:
                if start:
                    start_dt = _parse_ts_str(start, default_date=ref_date)
                if end:
                    end_dt = _parse_ts_str(end, default_date=ref_date)
                    if end_dt is not None and "." not in end:
                        if _DATE_ONLY_RE.match(end.strip()):
                            end_dt = end_dt + timedelta(hours=23, minutes=59, seconds=59, microseconds=999999)
                        elif len(end.strip().split(":")) == 2:
                            end_dt = end_dt + timedelta(seconds=59, microseconds=999999)
                        else:
                            end_dt = end_dt + timedelta(microseconds=999999)
                if start_dt is not None and end_dt is None:
                    end_dt = entries[-1][0]
                if start_dt is None and end_dt is None:
                    start_dt = entries[0][0]
                    end_dt = entries[-1][0]
                if start_dt is not None and end_dt is not None and start_dt > end_dt:
                    start_dt, end_dt = end_dt, start_dt

            assert start_dt is not None and end_dt is not None
            in_window = [(dt, block, o) for dt, block, o in entries if start_dt <= dt <= end_dt]

        kw = keyword.strip().lower()
        kw_tokens = [tok for tok in kw.split() if tok] if kw else []
        if kw_tokens:
            matched_idx: set[int] = set()
            for idx, (_dt, block, _o) in enumerate(in_window):
                joined = "\n".join(block).lower()
                if all(tok in joined for tok in kw_tokens):
                    matched_idx.add(idx)
            if not matched_idx and len(kw_tokens) > 1:
                for idx, (_dt, block, _o) in enumerate(in_window):
                    joined = "\n".join(block).lower()
                    if any(tok in joined for tok in kw_tokens):
                        matched_idx.add(idx)
            expanded_idx = set(matched_idx)
            for idx in matched_idx:
                for neighbor in (idx - 1, idx + 1):
                    if 0 <= neighbor < len(in_window) and "[SCREENSHOT:" in in_window[neighbor][1][0]:
                        expanded_idx.add(neighbor)
            selected = [in_window[i] for i in sorted(expanded_idx)]
        else:
            selected = in_window

        all_lines: list[str] = []
        all_frames: list[StoredFrame] = []
        for dt, block, owner_dir in selected:
            all_lines.extend(block)
            if "[SCREENSHOT:" in block[0]:
                fr = self._load_frame_from_line(dt, block[0], owner_dir=owner_dir)
                if fr is not None:
                    all_frames.append(fr)

        sampled_frames = _sample_evenly(all_frames, max_frames)
        kept_lines = all_lines[-max_lines:] if len(all_lines) > max_lines else all_lines
        return HistoryRecallResult(
            start_ts_str=start_dt.strftime("%Y-%m-%d %H:%M:%S"),
            end_ts_str=end_dt.strftime("%Y-%m-%d %H:%M:%S"),
            keyword=keyword.strip(),
            lines=kept_lines,
            frames=sampled_frames,
            total_matched_lines=len(all_lines),
            total_matched_frames=len(all_frames),
            range_desc=range_desc,
        )
