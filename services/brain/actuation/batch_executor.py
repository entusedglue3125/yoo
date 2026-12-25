"""Non-blocking batched GUI actuator with epoch barge-in and optional Tier-1 safety guard."""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any, Callable

from actuation.epoch import EpochController, epoch_controller
from yoo_brain.line_parser import (
    DEFAULT_SCROLL_NOTCHES,
    ParsedCommand,
    clamp_scroll_notches,
    parse_command_line,
)

_HEADLESS_CLI_OPS = {
    "shell",
    "open",
    "cli",
    "fetch",
    "web_fetch",
    "note",
    "answer",
    "http",
    "http_get",
    "curl",
    "wget",
    "browse_fetch",
    "read_file",
}

_DIRECTION_DELTAS = {
    "down": (0, -1),
    "up": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

_ROUTINE_OPS = {
    "click",
    "double_click",
    "right_click",
    "hover",
    "move",
    "click_id",
    "type",
    "press",
    "key",
    "scroll",
    "scroll_until",
    "fill_and_submit",
    "drag",
    "wait",
    "wait_settle",
}


def is_headless_cli_op(op: str | ParsedCommand) -> bool:
    """Return True when an op is a CLI/fetch fast-path operation that should bypass the visual stream."""
    if isinstance(op, ParsedCommand):
        return op.op.lower() in _HEADLESS_CLI_OPS
    raw = str(op).strip()
    if not raw:
        return False
    parsed = parse_command_line(raw)
    if parsed is not None:
        return parsed.op.lower() in _HEADLESS_CLI_OPS
    head = raw.split(None, 1)[0].split(":", 1)[0].lower().replace("-", "_")
    return head in _HEADLESS_CLI_OPS


async def _default_injector(payload: dict[str, Any], *, clearance: Any | None = None) -> dict[str, Any]:
    from yoo_brain.actuation import execute_gui_action

    return await execute_gui_action(payload, clearance=clearance)


class _BatchClearance:
    """Lightweight clearance token passed by BatchActuator after safety checks pass."""

    __slots__ = ("allowed", "reason", "risk_level", "source")

    def __init__(
        self,
        *,
        allowed: bool = True,
        reason: str = "batch_executor_approved",
        risk_level: str = "low",
        source: str = "batch_executor",
    ) -> None:
        self.allowed = allowed
        self.reason = reason
        self.risk_level = risk_level
        self.source = source


def _record_telemetry(stage: str, duration_ms: float, meta: dict[str, Any] | None = None) -> None:
    try:
        from yoo_brain import telemetry  # type: ignore[import-not-found]

        if hasattr(telemetry, "record_stage"):
            telemetry.record_stage(stage, duration_ms, meta=meta)
    except Exception:
        pass


def _extract_attr(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class BatchActuator:
    """Executes batched UI operations asynchronously without blocking the AV stream."""

    def __init__(
        self,
        grounder: Any | None = None,
        injector: Callable[[dict[str, Any]], Any] | None = None,
        safety_guard: Any | None = None,
        epoch_ctrl: EpochController | None = None,
        dry_run: bool = False,
        default_dpi_scale: float = 1.0,
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> None:
        self.grounder = grounder
        self.injector = injector or _default_injector
        self.safety_guard = safety_guard
        self.epoch_ctrl = epoch_ctrl or epoch_controller
        self.dry_run = bool(dry_run)
        self.default_dpi_scale = float(default_dpi_scale) if default_dpi_scale else 1.0
        self.offset_x = int(offset_x)
        self.offset_y = int(offset_y)
        self.last_dry_run_log: list[dict[str, Any]] = []

    def _apply_transform(self, x: int | float, y: int | float, elem: Any = None) -> tuple[int, int]:
        """Convert coordinates into canonical signed X11 physical screen pixels.

        Contract matches `yoo_brain.dpi.local_box_to_global()`:
          - `elem.is_global == True`: already canonical X11 physical screen pixels (pass-through).
          - `elem.scale_x` / `elem.scale_y` set: local image px -> physical px via division (`/ scale`).
          - Otherwise (logical coords with `dpi_scale` or `self.default_dpi_scale`): multiply by scale
            and add `offset_x` / `offset_y`.
        """
        if _extract_attr(elem, "is_global", False):
            return int(round(float(x))), int(round(float(y)))

        ox = _extract_attr(elem, "offset_x", None)
        if ox is None:
            ox = self.offset_x
        oy = _extract_attr(elem, "offset_y", None)
        if oy is None:
            oy = self.offset_y

        sx = _extract_attr(elem, "scale_x", None)
        sy = _extract_attr(elem, "scale_y", None)
        if sx is not None or sy is not None:
            eff_sx = float(sx) if sx and float(sx) > 0 else 1.0
            eff_sy = float(sy) if sy and float(sy) > 0 else 1.0
            return int(ox) + int(round(float(x) / eff_sx)), int(oy) + int(round(float(y) / eff_sy))

        scale = _extract_attr(elem, "dpi_scale", None)
        if scale is None:
            scale = self.default_dpi_scale
        eff_scale = float(scale) if scale and float(scale) > 0 else 1.0
        gx = int(ox) + int(round(float(x) * eff_scale))
        gy = int(oy) + int(round(float(y) * eff_scale))
        return gx, gy

    async def _lookup_target(self, query: int | str) -> Any | None:
        if self.grounder is None:
            return None
        lookup_fn = getattr(self.grounder, "lookup", None)
        if lookup_fn is None:
            return None
        t0 = time.perf_counter()
        result = lookup_fn(query)
        if inspect.isawaitable(result):
            result = await result
        _record_telemetry("ground_lookup_ms", (time.perf_counter() - t0) * 1000.0, {"query": str(query)})
        return result

    async def _check_safety(
        self,
        op: str,
        raw: str,
        target_label: str = "",
        text: str = "",
        elem: Any = None,
    ) -> dict[str, Any]:
        if self.safety_guard is None:
            return {"allowed": True, "risk_level": "none", "reason": None}
        check_fn = getattr(self.safety_guard, "check_tier1", None)
        if check_fn is None:
            return {"allowed": True, "risk_level": "none", "reason": None}

        effective_target = target_label or raw
        kwargs: dict[str, Any] = {
            "op": op,
            "target": effective_target,
            "target_label": effective_target,
            "text": text,
            "is_password": bool(_extract_attr(elem, "is_password", False)),
            "role": str(_extract_attr(elem, "role", "") or ""),
            "app_name": str(_extract_attr(elem, "app_name", "") or ""),
            "window_title": str(_extract_attr(elem, "window_title", "") or ""),
            "element": elem,
        }
        try:
            sig = inspect.signature(check_fn)
            has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            call_kwargs = kwargs if has_kwargs else {k: v for k, v in kwargs.items() if k in sig.parameters}
        except (TypeError, ValueError):
            call_kwargs = kwargs

        t0 = time.perf_counter()
        verdict = check_fn(**call_kwargs)
        if inspect.isawaitable(verdict):
            verdict = await verdict
        _record_telemetry("tier1_guard_ms", (time.perf_counter() - t0) * 1000.0, {"op": op})

        allowed = bool(_extract_attr(verdict, "allowed", True))
        return {
            "allowed": allowed,
            "risk_level": _extract_attr(verdict, "risk_level", "low" if allowed else "high"),
            "reason": _extract_attr(verdict, "reason", None),
            "matched_rule": _extract_attr(verdict, "matched_rule", None),
            "escalate_tier2": bool(_extract_attr(verdict, "escalate_tier2", not allowed)),
        }

    def _injector_accepts_clearance(self) -> bool:
        try:
            sig = inspect.signature(self.injector)
            return "clearance" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    async def _invoke_injector(
        self,
        payload: dict[str, Any],
        dry_run: bool,
        *,
        clearance: Any | None = None,
    ) -> dict[str, Any]:
        if dry_run:
            entry = {"planned_action": dict(payload), "dry_run": True, "injected": False}
            self.last_dry_run_log.append(entry)
            return {"ok": True, "dry_run": True, "planned_action": dict(payload)}
        eff_clearance = clearance if clearance is not None else _BatchClearance()
        t0 = time.perf_counter()
        if self._injector_accepts_clearance():
            res = self.injector(payload, clearance=eff_clearance)
        else:
            res = self.injector(payload)
        if inspect.isawaitable(res):
            res = await res
        _record_telemetry("actuate_ms", (time.perf_counter() - t0) * 1000.0, {"action": payload.get("action")})
        return res if isinstance(res, dict) else {"ok": bool(res)}

    def _aborted_response(
        self,
        call_epoch: int,
        completed_ops: list[dict[str, Any]],
        aborted_at_index: int,
        scheduling: str = "SILENT",
    ) -> dict[str, Any]:
        reason = self.epoch_ctrl.last_reason() or "epoch_mismatch"
        payload = {
            "status": "cancelled_by_barge_in",
            "completed_ops": completed_ops,
            "aborted_at_index": aborted_at_index,
            "reason": reason,
            "epoch": call_epoch,
            "current_epoch": self.epoch_ctrl.current(),
            "scheduling": scheduling,
        }
        payload["response"] = {
            "status": "cancelled_by_barge_in",
            "completed_count": len(completed_ops),
            "aborted_at_index": aborted_at_index,
            "reason": reason,
        }
        return payload

    async def _resolve_coords_or_error(
        self,
        args: dict[str, Any],
        key_id: str = "som_id",
        key_target: str = "target",
    ) -> tuple[int, int, Any] | dict[str, Any]:
        if "x" in args and "y" in args:
            gx, gy = self._apply_transform(args["x"], args["y"], None)
            return gx, gy, None
        query = args.get(key_id) if key_id in args else args.get(key_target)
        if query is None:
            return {"ok": False, "error": "missing_target"}
        elem = await self._lookup_target(query)
        if elem is None:
            return {"ok": False, "error": f"target_not_found:{query}"}
        ex = _extract_attr(elem, "x", None)
        ey = _extract_attr(elem, "y", None)
        if ex is None or ey is None:
            bbox = _extract_attr(elem, "bbox", None)
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                ex = (float(bbox[0]) + float(bbox[2])) / 2.0
                ey = (float(bbox[1]) + float(bbox[3])) / 2.0
        if ex is None or ey is None:
            return {"ok": False, "error": f"target_missing_coords:{query}"}
        gx, gy = self._apply_transform(ex, ey, elem)
        return gx, gy, elem

    async def ui_act(
        self,
        ops: list[str] | str,
        *,
        epoch: int | None = None,
        dry_run: bool | None = None,
        clearance: Any | None = None,
    ) -> dict[str, Any]:
        """Execute a batch of atomic/compound ops asynchronously with per-op epoch validation."""
        call_epoch = self.epoch_ctrl.current() if epoch is None else int(epoch)
        use_dry_run = self.dry_run if dry_run is None else bool(dry_run)
        if use_dry_run:
            self.last_dry_run_log = []

        raw_ops: list[Any]
        if isinstance(ops, str):
            stripped = ops.strip()
            if stripped.startswith("["):
                import json

                try:
                    loaded = json.loads(stripped)
                    raw_ops = loaded if isinstance(loaded, list) else [stripped]
                except json.JSONDecodeError:
                    raw_ops = [part.strip() for part in stripped.split(";") if part.strip()]
            else:
                raw_ops = [part.strip() for part in stripped.split(";") if part.strip()]
        else:
            raw_ops = list(ops)

        parsed_entries: list[tuple[str, ParsedCommand | None]] = []
        for item in raw_ops:
            if isinstance(item, ParsedCommand):
                parsed_entries.append((item.raw, item))
            else:
                raw_str = str(item).strip()
                if not raw_str:
                    continue
                parsed_entries.append((raw_str, parse_command_line(raw_str)))

        completed_ops: list[dict[str, Any]] = []
        t_start = time.perf_counter()

        scheduling = "SILENT"

        for idx, (raw_str, cmd) in enumerate(parsed_entries):
            # Mandatory pre-op epoch check for instant barge-in cancellation
            if not self.epoch_ctrl.is_valid(call_epoch):
                return self._aborted_response(call_epoch, completed_ops, idx, scheduling=scheduling)

            if is_headless_cli_op(cmd if cmd is not None else raw_str):
                op_name = cmd.op if cmd is not None else raw_str.split(None, 1)[0].split(":", 1)[0].lower().replace("-", "_")
                completed_ops.append(
                    {
                        "index": idx,
                        "op": op_name,
                        "raw": raw_str,
                        "ok": True,
                        "routed": "headless_cli",
                        "headless_cli": True,
                    }
                )
                continue

            if cmd is None:
                completed_ops.append({"index": idx, "op": "unknown", "raw": raw_str, "ok": False, "error": "unparseable_op"})
                continue

            if cmd.op == "wait" or cmd.op == "wait_settle":
                ms = int(cmd.args.get("ms", 150))
                settled = False
                if not use_dry_run and ms > 0:
                    if cmd.op == "wait_settle" and self.grounder is not None:
                        cap_ms = min(float(ms), 150.0)
                        async_wait = getattr(self.grounder, "async_wait_for_settle", None)
                        sync_wait = getattr(self.grounder, "wait_for_settle", None)
                        if callable(async_wait):
                            settled = bool(await async_wait(timeout_ms=cap_ms))
                        elif callable(sync_wait):
                            settled = bool(await asyncio.to_thread(sync_wait, timeout_ms=cap_ms))
                        else:
                            await asyncio.sleep(cap_ms / 1000.0)
                    else:
                        await asyncio.sleep(ms / 1000.0)
                completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, "ok": True, "ms": ms, "settled": settled})
                continue

            if cmd.op == "click_id":
                resolved = await self._resolve_coords_or_error(cmd.args, key_id="som_id")
                if isinstance(resolved, dict):
                    completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, **resolved})
                    continue
                gx, gy, elem = resolved
                verdict = await self._check_safety(
                    cmd.op, cmd.raw, target_label=str(_extract_attr(elem, "label", "") or cmd.args.get("som_id")), elem=elem
                )
                if not verdict["allowed"]:
                    completed_ops.append(
                        {"index": idx, "op": cmd.op, "raw": cmd.raw, "ok": False, "blocked_by_safety": True, "verdict": verdict}
                    )
                    if use_dry_run:
                        continue
                    return {
                        "status": "blocked_by_safety",
                        "completed_ops": completed_ops,
                        "blocked_at_index": idx,
                        "verdict": verdict,
                        "epoch": call_epoch,
                        "scheduling": scheduling,
                        "response": {"status": "blocked_by_safety", "reason": verdict.get("reason")},
                    }
                res = await self._invoke_injector({"action": "click", "x": gx, "y": gy, "button": "left"}, use_dry_run)
                completed_ops.append(
                    {"index": idx, "op": cmd.op, "raw": cmd.raw, "x": gx, "y": gy, "verdict": verdict, **res}
                )
                continue

            if cmd.op == "fill_and_submit":
                resolved = await self._resolve_coords_or_error(cmd.args, key_id="som_id")
                if isinstance(resolved, dict):
                    completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, **resolved})
                    continue
                gx, gy, elem = resolved
                text = str(cmd.args.get("text", ""))
                submit = bool(cmd.args.get("submit", True))
                verdict = await self._check_safety(
                    cmd.op,
                    cmd.raw,
                    target_label=str(_extract_attr(elem, "label", "") or cmd.args.get("som_id")),
                    text=text,
                    elem=elem,
                )
                if not verdict["allowed"]:
                    completed_ops.append(
                        {"index": idx, "op": cmd.op, "raw": cmd.raw, "ok": False, "blocked_by_safety": True, "verdict": verdict}
                    )
                    if use_dry_run:
                        continue
                    return {
                        "status": "blocked_by_safety",
                        "completed_ops": completed_ops,
                        "blocked_at_index": idx,
                        "verdict": verdict,
                        "epoch": call_epoch,
                        "scheduling": scheduling,
                        "response": {"status": "blocked_by_safety", "reason": verdict.get("reason")},
                    }
                click_res = await self._invoke_injector(
                    {"action": "click", "x": gx, "y": gy, "button": "left"}, use_dry_run, clearance=clearance
                )
                if not self.epoch_ctrl.is_valid(call_epoch):
                    completed_ops.append(
                        {
                            "index": idx,
                            "op": cmd.op,
                            "sub_op": "click",
                            "raw": cmd.raw,
                            "ok": bool(click_res.get("ok")),
                            "partial": True,
                            "x": gx,
                            "y": gy,
                            "verdict": verdict,
                            "dry_run": use_dry_run,
                        }
                    )
                    return self._aborted_response(call_epoch, completed_ops, idx, scheduling=scheduling)
                type_res = await self._invoke_injector(
                    {"action": "type_text", "text": text}, use_dry_run, clearance=clearance
                )
                submit_res = None
                if submit:
                    if not self.epoch_ctrl.is_valid(call_epoch):
                        completed_ops.append(
                            {
                                "index": idx,
                                "op": cmd.op,
                                "sub_op": "click+type",
                                "raw": cmd.raw,
                                "ok": bool(click_res.get("ok") and type_res.get("ok")),
                                "partial": True,
                                "x": gx,
                                "y": gy,
                                "text": text,
                                "submit": False,
                                "verdict": verdict,
                                "dry_run": use_dry_run,
                            }
                        )
                        return self._aborted_response(call_epoch, completed_ops, idx, scheduling=scheduling)
                    submit_res = await self._invoke_injector(
                        {"action": "hotkey", "keys": ["enter"]}, use_dry_run, clearance=clearance
                    )
                completed_ops.append(
                    {
                        "index": idx,
                        "op": cmd.op,
                        "raw": cmd.raw,
                        "ok": bool(click_res.get("ok") and type_res.get("ok") and (submit_res is None or submit_res.get("ok"))),
                        "x": gx,
                        "y": gy,
                        "text": text,
                        "submit": submit,
                        "verdict": verdict,
                        "dry_run": use_dry_run,
                    }
                )
                continue

            if cmd.op == "scroll_until":
                target = cmd.args.get("target")
                direction = str(cmd.args.get("direction", "down")).lower()
                max_scrolls = int(cmd.args.get("max_scrolls", 5))
                step_notches = max(1, clamp_scroll_notches(int(cmd.args.get("step", DEFAULT_SCROLL_NOTCHES))))
                ux, uy = _DIRECTION_DELTAS.get(direction, (0, -1))
                dx, dy = ux * step_notches, uy * step_notches
                found_elem = None
                scrolls_done = 0
                stopped_reason = "max_scrolls_reached"

                def _snapshot_sig() -> Any:
                    if self.grounder is None:
                        return None
                    snap_fn = getattr(self.grounder, "get_snapshot", None)
                    if not callable(snap_fn):
                        return None
                    snap = snap_fn()
                    if snap is None:
                        return None
                    if isinstance(snap, dict):
                        return (snap.get("frame_id"), snap.get("elements"))
                    return (getattr(snap, "frame_id", None), getattr(snap, "elements", None))

                for step in range(max_scrolls + 1):
                    if not self.epoch_ctrl.is_valid(call_epoch):
                        return self._aborted_response(call_epoch, completed_ops, idx, scheduling=scheduling)
                    found_elem = await self._lookup_target(target) if target is not None else None
                    if found_elem is not None:
                        stopped_reason = "target_found"
                        break
                    if step < max_scrolls:
                        prev_sig = _snapshot_sig()
                        await self._invoke_injector(
                            {"action": "scroll", "dx": dx, "dy": dy, "unit": "notches"},
                            use_dry_run,
                        )
                        scrolls_done += 1
                        if not use_dry_run:
                            settled: bool | None = None
                            if self.grounder is not None:
                                async_wait = getattr(self.grounder, "async_wait_for_settle", None)
                                sync_wait = getattr(self.grounder, "wait_for_settle", None)
                                if callable(async_wait):
                                    settled = bool(await async_wait(timeout_ms=150.0))
                                elif callable(sync_wait):
                                    settled = bool(await asyncio.to_thread(sync_wait, timeout_ms=150.0))
                                else:
                                    await asyncio.sleep(0.05)
                            else:
                                await asyncio.sleep(0.05)

                            if settled is False:
                                # Timeout with no pixel delta means page stopped moving.
                                stopped_reason = "page_unchanged"
                                break
                            curr_sig = _snapshot_sig()
                            if prev_sig is not None and curr_sig is not None and curr_sig == prev_sig:
                                stopped_reason = "page_unchanged"
                                break
                completed_ops.append(
                    {
                        "index": idx,
                        "op": cmd.op,
                        "raw": cmd.raw,
                        "ok": found_elem is not None,
                        "found": found_elem is not None,
                        "scrolls_done": scrolls_done,
                        "step_notches": step_notches,
                        "stopped_reason": stopped_reason,
                        "dry_run": use_dry_run,
                    }
                )
                continue

            if cmd.op in {"click", "double_click", "right_click", "hover", "move"}:
                resolved = await self._resolve_coords_or_error(cmd.args, key_id="som_id", key_target="target")
                if isinstance(resolved, dict):
                    completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, **resolved})
                    continue
                gx, gy, elem = resolved
                verdict = await self._check_safety(
                    cmd.op,
                    cmd.raw,
                    target_label=str(_extract_attr(elem, "label", "") or cmd.args.get("label") or cmd.args.get("target") or ""),
                    elem=elem,
                )
                if not verdict["allowed"]:
                    completed_ops.append(
                        {"index": idx, "op": cmd.op, "raw": cmd.raw, "ok": False, "blocked_by_safety": True, "verdict": verdict}
                    )
                    if use_dry_run:
                        continue
                    return {
                        "status": "blocked_by_safety",
                        "completed_ops": completed_ops,
                        "blocked_at_index": idx,
                        "verdict": verdict,
                        "epoch": call_epoch,
                        "scheduling": scheduling,
                        "response": {"status": "blocked_by_safety", "reason": verdict.get("reason")},
                    }
                action_name = "click" if cmd.op == "click" else cmd.op
                payload = {"action": action_name, "x": gx, "y": gy}
                if cmd.op == "click":
                    payload["button"] = "left"
                res = await self._invoke_injector(payload, use_dry_run)
                completed_ops.append(
                    {"index": idx, "op": cmd.op, "raw": cmd.raw, "x": gx, "y": gy, "verdict": verdict, **res}
                )
                continue

            if cmd.op == "type":
                text = str(cmd.args.get("text", ""))
                verdict = await self._check_safety(cmd.op, cmd.raw, text=text)
                if not verdict["allowed"]:
                    completed_ops.append(
                        {"index": idx, "op": cmd.op, "raw": cmd.raw, "ok": False, "blocked_by_safety": True, "verdict": verdict}
                    )
                    if use_dry_run:
                        continue
                    return {
                        "status": "blocked_by_safety",
                        "completed_ops": completed_ops,
                        "blocked_at_index": idx,
                        "verdict": verdict,
                        "epoch": call_epoch,
                        "scheduling": scheduling,
                        "response": {"status": "blocked_by_safety", "reason": verdict.get("reason")},
                    }
                res = await self._invoke_injector({"action": "type_text", "text": text}, use_dry_run)
                completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, "verdict": verdict, **res})
                continue

            if cmd.op in {"press", "key"}:
                keys = list(cmd.args.get("keys", []))
                verdict = await self._check_safety(cmd.op, cmd.raw, text="+".join(keys))
                if not verdict["allowed"]:
                    completed_ops.append(
                        {"index": idx, "op": cmd.op, "raw": cmd.raw, "ok": False, "blocked_by_safety": True, "verdict": verdict}
                    )
                    if use_dry_run:
                        continue
                    return {
                        "status": "blocked_by_safety",
                        "completed_ops": completed_ops,
                        "blocked_at_index": idx,
                        "verdict": verdict,
                        "epoch": call_epoch,
                        "scheduling": scheduling,
                        "response": {"status": "blocked_by_safety", "reason": verdict.get("reason")},
                    }
                res = await self._invoke_injector({"action": "hotkey", "keys": keys}, use_dry_run)
                completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, "verdict": verdict, **res})
                continue

            if cmd.op == "scroll":
                payload: dict[str, Any] = {
                    "action": "scroll",
                    "dx": clamp_scroll_notches(int(cmd.args.get("dx", 0))),
                    "dy": clamp_scroll_notches(int(cmd.args.get("dy", 0))),
                    "unit": "notches",
                }
                if "amount_spec" in cmd.args:
                    payload["amount_spec"] = cmd.args["amount_spec"]
                if "direction" in cmd.args:
                    payload["direction"] = cmd.args["direction"]
                if "x" in cmd.args and "y" in cmd.args:
                    gx, gy = self._apply_transform(cmd.args["x"], cmd.args["y"], None)
                    payload["x"] = gx
                    payload["y"] = gy
                res = await self._invoke_injector(payload, use_dry_run)
                completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, **res})
                continue

            if cmd.op == "drag":
                if "x" in cmd.args and "y" in cmd.args and "end_x" in cmd.args and "end_y" in cmd.args:
                    sx, sy = self._apply_transform(cmd.args["x"], cmd.args["y"], None)
                    ex, ey = self._apply_transform(cmd.args["end_x"], cmd.args["end_y"], None)
                else:
                    s_res = await self._resolve_coords_or_error(cmd.args, key_id="start_id", key_target="start_target")
                    e_res = await self._resolve_coords_or_error(cmd.args, key_id="end_id", key_target="end_target")
                    if isinstance(s_res, dict):
                        completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, **s_res})
                        continue
                    if isinstance(e_res, dict):
                        completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, **e_res})
                        continue
                    sx, sy, _ = s_res
                    ex, ey, _ = e_res
                res = await self._invoke_injector(
                    {"action": "drag", "x": sx, "y": sy, "end_x": ex, "end_y": ey},
                    use_dry_run,
                )
                completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, **res})
                continue

            completed_ops.append({"index": idx, "op": cmd.op, "raw": cmd.raw, "ok": False, "error": "unsupported_op"})

        duration_ms = (time.perf_counter() - t_start) * 1000.0
        _record_telemetry("e2e_turn_ms", duration_ms, {"op_count": len(completed_ops), "dry_run": use_dry_run})

        result: dict[str, Any] = {
            "status": "ok",
            "completed_ops": completed_ops,
            "epoch": call_epoch,
            "dry_run": use_dry_run,
            "scheduling": scheduling,
            "duration_ms": round(duration_ms, 3),
        }
        if use_dry_run:
            result["planned_ops"] = list(self.last_dry_run_log)
        result["response"] = {
            "status": "ok",
            "completed_count": len(completed_ops),
            "dry_run": use_dry_run,
        }
        return result
