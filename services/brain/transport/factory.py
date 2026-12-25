"""Transport factory selecting duplex, hybrid, or legacy Live transport with safe fallbacks."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any, Literal

from google import genai
from google.genai import types

from transport.duplex import DEFAULT_DUPLEX_MODEL, DuplexLiveSession
from transport.hybrid import DEFAULT_HYBRID_MODEL, HybridLiveSession

logger = logging.getLogger("yoo_brain.transport.factory")

MIN_DUPLEX_GENAI_VERSION = "3.11.0"
DEFAULT_API_VERSION = "v1beta"
TransportMode = Literal["duplex", "hybrid", "legacy"]


def build_live_client(api_key: str, *, api_version: str = DEFAULT_API_VERSION) -> genai.Client:
    """Create a genai.Client pinned to api_version='v1beta' for Live transports."""
    return genai.Client(
        api_key=api_key.strip(),
        http_options={"api_version": api_version},
    )


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    nums = [int(n) for n in re.findall(r"\d+", version_str or "0")]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])


def get_genai_version() -> str:
    """Return installed google-genai version string safely."""
    try:
        return str(getattr(genai, "__version__", "0.0.0"))
    except Exception:
        return "0.0.0"


def is_duplex_supported(min_version: str = MIN_DUPLEX_GENAI_VERSION) -> bool:
    """Return True if google-genai meets version and API requirements for duplex/hybrid."""
    installed = _parse_version_tuple(get_genai_version())
    required = _parse_version_tuple(min_version)
    if installed < required:
        return False
    return hasattr(types, "Behavior") and hasattr(types, "FunctionResponseScheduling")


def resolve_transport_mode(
    requested_mode: str = "legacy",
    *,
    execution_mode: str = "drive",
    has_credentials: bool = True,
    client: Any = None,
) -> TransportMode:
    """Resolve effective transport mode with version and credential fallback to legacy."""
    mode = (requested_mode or "legacy").strip().lower()
    if mode not in {"duplex", "hybrid", "legacy"}:
        logger.warning("Unknown transport_mode=%r; falling back to legacy", requested_mode)
        return "legacy"
    if mode == "legacy":
        return "legacy"
    if not is_duplex_supported():
        logger.info(
            "google-genai=%s < %s or missing non-blocking APIs; falling back to legacy",
            get_genai_version(),
            MIN_DUPLEX_GENAI_VERSION,
        )
        return "legacy"
    if not has_credentials and client is None:
        logger.info("No Gemini credentials configured for %s; falling back to legacy", mode)
        return "legacy"
    if mode == "duplex":
        if execution_mode in {"drive", "guide"}:
            return "duplex"
        return "hybrid"
    return "hybrid"


def create_transport_session(
    *,
    requested_mode: str = "legacy",
    execution_mode: str = "drive",
    client: Any = None,
    client_factory: Callable[[], Any] | None = None,
    has_credentials: bool = True,
    duplex_model: str = DEFAULT_DUPLEX_MODEL,
    hybrid_model: str = DEFAULT_HYBRID_MODEL,
    system_instruction: str = "",
    tools: list[Any] | None = None,
    config: Any = None,
    voice_name: str = "Aoede",
    idle_timeout_seconds: int = 15,
    api_version: str = DEFAULT_API_VERSION,
    on_wake_pause: Callable[[], Any] | None = None,
    on_wake_resume: Callable[[], Any] | None = None,
) -> DuplexLiveSession | HybridLiveSession | None:
    """Construct a DuplexLiveSession, HybridLiveSession, or None (for legacy BidiGenerateContent).

    Returns ``None`` when the resolved mode is ``"legacy"`` so callers can stay on the
    existing ``client.aio.live.connect`` path with zero behavioral regression.
    """
    resolved = resolve_transport_mode(
        requested_mode,
        execution_mode=execution_mode,
        has_credentials=has_credentials,
        client=client or client_factory,
    )
    if resolved == "legacy":
        return None
    if resolved == "duplex":
        return DuplexLiveSession(
            client=client,
            client_factory=client_factory,
            model=duplex_model,
            system_instruction=system_instruction,
            tools=tools,
            voice_name=voice_name,
            idle_timeout_seconds=idle_timeout_seconds,
            api_version=api_version,
            on_wake_pause=on_wake_pause,
            on_wake_resume=on_wake_resume,
        )
    return HybridLiveSession(
        client=client,
        client_factory=client_factory,
        model=hybrid_model,
        config=config,
        system_instruction=system_instruction,
        tools=tools,
        voice_name=voice_name,
        api_version=api_version,
        on_wake_pause=on_wake_pause,
        on_wake_resume=on_wake_resume,
    )
