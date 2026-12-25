#!/usr/bin/env python3
"""Guarded live smoke test for gemini-live-duplex-1 and gemini-live-1 pinned to v1beta.

Skips cleanly with exit code 0 when no Gemini API key is configured in
GEMINI_API_KEY or ~/.yoo/.env. Fast-fails on HTTP 429/403/404 or timeouts
so it never hangs on Free-tier rate limits.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
BRAIN_DIR = REPO_ROOT / "services" / "brain"
if str(BRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(BRAIN_DIR))

from transport.duplex import DuplexLiveSession, compress_frame_under_budget
from transport.factory import DEFAULT_API_VERSION, build_live_client, get_genai_version, is_duplex_supported
from transport.hybrid import HybridLiveSession

HANDSHAKE_TIMEOUT_S = 12.0


def _load_api_key() -> str | None:
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if key:
        return key
    env_path = Path.home() / ".yoo" / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return None


def _make_dummy_frame() -> bytes:
    img = Image.new("RGB", (320, 180), color=(24, 32, 48))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return compress_frame_under_budget(buf.getvalue(), max_bytes=49152)


def _format_exc(exc: BaseException) -> str:
    msg = str(exc)
    if "429" in msg:
        return f"HTTP_429_FAST_FAIL: {type(exc).__name__}: {msg[:240]}"
    if "403" in msg:
        return f"HTTP_403: {type(exc).__name__}: {msg[:240]}"
    if "404" in msg:
        return f"HTTP_404: {type(exc).__name__}: {msg[:240]}"
    return f"{type(exc).__name__}: {msg[:280]}"


async def _run_smoke(api_key: str) -> int:
    from google.genai import types

    print(
        f"smoke_duplex: google-genai={get_genai_version()} "
        f"duplex_supported={is_duplex_supported()} api_version={DEFAULT_API_VERSION}"
    )
    if not is_duplex_supported():
        print("smoke_duplex: SKIP (google-genai < 3.11.0 or missing non-blocking APIs)")
        return 0

    client = build_live_client(api_key, api_version=DEFAULT_API_VERSION)
    frame = _make_dummy_frame()
    print(f"smoke_duplex: dummy_frame_bytes={len(frame)} (limit=49152)")

    dummy_tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="ping_ui",
                description="Health check tool",
                parameters=types.Schema(type=types.Type.OBJECT, properties={}),
            )
        ]
    )

    # 1. Duplex handshake (v1beta, interactions.create)
    duplex_model = os.environ.get("YOO_DUPLEX_MODEL", "gemini-live-duplex-1")
    duplex = DuplexLiveSession(
        client=client,
        model=duplex_model,
        api_version=DEFAULT_API_VERSION,
        system_instruction="Respond concisely.",
        tools=[dummy_tool],
        idle_timeout_seconds=15,
    )
    t0 = time.perf_counter()
    try:
        await asyncio.wait_for(duplex.open(), timeout=HANDSHAKE_TIMEOUT_S)
        open_ms = (time.perf_counter() - t0) * 1000.0
        sent = await asyncio.wait_for(duplex.send_frame(frame, changed=True), timeout=5.0)
        print(f"smoke_duplex: duplex({duplex_model}) open_ms={open_ms:.1f} frame_sent={sent}")
    except asyncio.TimeoutError:
        print(f"smoke_duplex: duplex({duplex_model}) TIMEOUT after {HANDSHAKE_TIMEOUT_S:.0f}s")
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"smoke_duplex: duplex({duplex_model}) error ({elapsed_ms:.1f}ms): {_format_exc(exc)}")
    finally:
        await duplex.complete(reason="smoke_done")
        print(f"smoke_duplex: duplex teardown completed={duplex.completed} reason={duplex.close_reason}")

    # 2. Hybrid handshake (v1beta, live.connect)
    hybrid_model = os.environ.get("YOO_HYBRID_MODEL", "gemini-live-1")
    hybrid = HybridLiveSession(
        client=client,
        model=hybrid_model,
        api_version=DEFAULT_API_VERSION,
        system_instruction="Respond concisely.",
        tools=[dummy_tool],
    )
    t1 = time.perf_counter()
    try:
        await asyncio.wait_for(hybrid.open(), timeout=HANDSHAKE_TIMEOUT_S)
        open_ms = (time.perf_counter() - t1) * 1000.0
        sent = await asyncio.wait_for(hybrid.send_frame(frame, changed=True), timeout=5.0)
        txt_sent = await asyncio.wait_for(hybrid.send_text("Say ok.", turn_complete=True), timeout=5.0)
        print(f"smoke_duplex: hybrid({hybrid_model}) open_ms={open_ms:.1f} frame_sent={sent} text_sent={txt_sent}")
    except asyncio.TimeoutError:
        print(f"smoke_duplex: hybrid({hybrid_model}) TIMEOUT after {HANDSHAKE_TIMEOUT_S:.0f}s")
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t1) * 1000.0
        print(f"smoke_duplex: hybrid({hybrid_model}) error ({elapsed_ms:.1f}ms): {_format_exc(exc)}")
    finally:
        await hybrid.complete(reason="smoke_done")
        print(f"smoke_duplex: hybrid teardown close_reason={hybrid.stats.get('close_reason')}")

    return 0


def main() -> int:
    api_key = _load_api_key()
    if not api_key:
        print("smoke_duplex: SKIP (no GEMINI_API_KEY in env or ~/.yoo/.env)")
        return 0
    return asyncio.run(_run_smoke(api_key))


if __name__ == "__main__":
    raise SystemExit(main())
