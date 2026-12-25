"""Low-latency offline Ollama client with KV-cache pinning, reflex bypass, and delta diffs."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from local.delta_diff import DEFAULT_KEYFRAME_DELAY_MS, diff_ui_snapshots, should_send_keyframe
from local.reflex_router import ReflexMatch, ReflexRouter
from yoo_brain import telemetry

SUPPORTED_LOCAL_MODELS: tuple[str, ...] = ("qwen3.5:9b", "gemma4:e4b")
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LOCAL_MODEL = "qwen3.5:9b"

DEFAULT_SYSTEM_PROMPT = (
    "You are Yoo's offline local desktop control model. "
    "Given the user goal and compact UI snapshot deltas, reply ONLY with a JSON object "
    '{"ops": ["..."]} containing the minimal sequence of actions.'
)

TransportCallable = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass
class LocalInferenceResult:
    """Structured output from LocalOllamaClient."""

    ops: list[str]
    raw_text: str
    model: str
    source: str  # "reflex" | "ollama" | "noop"
    delta_text: str
    sent_keyframe: bool
    keep_alive: int
    latency_ms: float
    reflex: ReflexMatch | None = None
    payload: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _extract_ops(raw_text: str) -> list[str]:
    text = raw_text.strip()
    if not text:
        return []
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            ops = parsed.get("ops")
            if isinstance(ops, list):
                return [str(op).strip() for op in ops if str(op).strip()]
        except json.JSONDecodeError:
            pass
    return [line.strip() for line in text.splitlines() if line.strip()]


class LocalOllamaClient:
    """Offline fallback client targeting `qwen3.5:9b` / `gemma4:e4b` via Ollama."""

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        keep_alive: int = -1,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        reflex_router: ReflexRouter | None = None,
        memory_store: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
        transport_fn: TransportCallable | None = None,
        timeout_s: float = 30.0,
        keyframe_delay_ms: float = DEFAULT_KEYFRAME_DELAY_MS,
        vram_throttle: Any | None = None,
        fallback_model: str = "gemma4:e4b",
    ) -> None:
        self.model = (
            model
            or os.getenv("YOO_LOCAL_OLLAMA_MODEL")
            or os.getenv("OLLAMA_MODEL")
            or DEFAULT_LOCAL_MODEL
        )
        self.fallback_model = fallback_model
        self.vram_throttle = vram_throttle
        self.base_url = (
            base_url
            or os.getenv("YOO_OLLAMA_BASE_URL")
            or os.getenv("OLLAMA_BASE_URL")
            or DEFAULT_OLLAMA_BASE_URL
        ).rstrip("/")
        self.keep_alive = keep_alive
        self.system_prompt = system_prompt
        self.reflex_router = reflex_router or ReflexRouter(memory_store=memory_store)
        self._http_client = http_client
        self._transport_fn = transport_fn
        self.timeout_s = float(timeout_s)
        self.keyframe_delay_ms = float(keyframe_delay_ms)

    def select_model(self) -> str:
        """Select Ollama model, falling back to `gemma4:e4b` if VRAMThrottle reports tight VRAM."""
        throttle = self.vram_throttle
        if throttle is None:
            return self.model
        rec_fn = getattr(throttle, "recommended_ollama_model", None)
        if callable(rec_fn):
            try:
                return str(rec_fn(preferred=self.model, fallback=self.fallback_model))
            except TypeError:
                try:
                    return str(rec_fn(self.model, self.fallback_model))
                except Exception:
                    return self.model
            except Exception:
                return self.model
        return self.model

    def build_payload(
        self,
        goal: str,
        *,
        delta_text: str,
        image_b64: str | None = None,
        include_keyframe: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Build the Ollama `/api/generate` JSON payload with KV cache pinning."""
        if delta_text:
            prompt = f"Goal: {goal}\nUI Delta:\n{delta_text}"
        else:
            prompt = f"Goal: {goal}"

        payload: dict[str, Any] = {
            "model": model or self.model,
            "system": self.system_prompt,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
        }
        if include_keyframe and image_b64:
            payload["images"] = [image_b64]
        return payload

    async def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport_fn is not None:
            return await self._transport_fn(url, payload)
        if self._http_client is not None:
            resp = await self._http_client.post(url, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            return resp.json()
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()

    async def infer(
        self,
        goal: str,
        *,
        prev_snapshot: Any = None,
        curr_snapshot: Any = None,
        image_b64: str | None = None,
        keyframe: bool | None = None,
        last_actuation_settle_ts: float | None = None,
        now_ts: float | None = None,
        app_name: str | None = None,
    ) -> LocalInferenceResult:
        """Run pre-LLM reflex routing first, else query Ollama with compact UI deltas."""
        t0 = time.perf_counter()

        # 1. Pre-LLM deterministic reflex check (never wakes the 9B model).
        reflex = self.reflex_router.route(goal, app_name=app_name)
        if reflex is not None:
            total_ms = (time.perf_counter() - t0) * 1000.0
            telemetry.record_stage(
                "e2e_turn_ms",
                total_ms,
                meta={"source": "reflex", "intent": reflex.intent},
            )
            return LocalInferenceResult(
                ops=list(reflex.ops),
                raw_text="",
                model="reflex",
                source="reflex",
                delta_text="",
                sent_keyframe=False,
                keep_alive=self.keep_alive,
                latency_ms=total_ms,
                reflex=reflex,
                payload=None,
            )

        # 2. Compute compact text-only UI delta.
        diff_t0 = time.perf_counter()
        delta_text = (
            diff_ui_snapshots(prev_snapshot, curr_snapshot)
            if (prev_snapshot is not None or curr_snapshot is not None)
            else ""
        )
        telemetry.record_stage(
            "capture_diff_ms",
            (time.perf_counter() - diff_t0) * 1000.0,
            meta={"delta_bytes": len(delta_text)},
        )

        # 3. Event-driven keyframe decision (150 ms post-actuation, never fixed-FPS).
        if keyframe is not None:
            send_keyframe = bool(keyframe and image_b64)
        else:
            ts = now_ts if now_ts is not None else time.monotonic()
            send_keyframe = bool(
                image_b64
                and should_send_keyframe(
                    last_actuation_settle_ts,
                    ts,
                    delay_ms=self.keyframe_delay_ms,
                )
            )

        active_model = self.select_model()
        payload = self.build_payload(
            goal,
            delta_text=delta_text,
            image_b64=image_b64,
            include_keyframe=send_keyframe,
            model=active_model,
        )
        url = f"{self.base_url}/api/generate"
        data = await self._post(url, payload)
        raw_text = str(data.get("response") or "")
        ops = _extract_ops(raw_text)
        total_ms = (time.perf_counter() - t0) * 1000.0
        telemetry.record_stage(
            "e2e_turn_ms",
            total_ms,
            meta={"source": "ollama", "model": active_model, "sent_keyframe": send_keyframe},
        )
        return LocalInferenceResult(
            ops=ops,
            raw_text=raw_text,
            model=active_model,
            source="ollama",
            delta_text=delta_text,
            sent_keyframe=send_keyframe,
            keep_alive=self.keep_alive,
            latency_ms=total_ms,
            payload=payload,
        )


__all__ = [
    "DEFAULT_LOCAL_MODEL",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_SYSTEM_PROMPT",
    "SUPPORTED_LOCAL_MODELS",
    "LocalInferenceResult",
    "LocalOllamaClient",
]
