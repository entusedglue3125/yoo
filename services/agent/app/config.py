"""Configuration and Gemini API Key Manager with ~/.yoo/.env persistence and hot-reload."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values, set_key
from google import genai
from pydantic import BaseModel, Field

YOO_DIR = Path.home() / ".yoo"
ENV_FILE_PATH = YOO_DIR / ".env"

VOICE_PRESETS = ["Aoede", "Puck", "Charon", "Kore", "Fenrir"]
LIVE_MODELS = [
    "gemini-4-live",
    "gemini-3.8-live",
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-preview-12-2025",
]
PLANNER_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-pro",
    "gemini-2.5-flash",
    "ollama",
]


def mask_api_key(key: str | None) -> str:
    """Return a masked representation of a Gemini API key for safe UI display."""
    if not key:
        return ""
    stripped = key.strip()
    if len(stripped) <= 10:
        return "*" * len(stripped)
    return f"{stripped[:6]}...{stripped[-4:]}"


class YooSettings(BaseModel):
    """Runtime settings for Yoo persisted in ~/.yoo/.env."""

    gemini_api_key: str = ""
    live_model: str = "gemini-4-live"
    planner_model: Literal["gemini-3.5-flash", "gemini-3.5-pro", "gemini-2.5-flash", "ollama"] | str = "gemini-3.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-vl:7b"
    voice_name: str = "Aoede"
    allow_shell: bool = True
    require_confirmation: bool = True
    screen_stream_fps: float = Field(default=1.0, ge=0.2, le=5.0)


class PublicConfigResponse(BaseModel):
    """Sanitized configuration payload returned to the frontend."""

    has_api_key: bool
    masked_api_key: str
    live_model: str
    planner_model: str
    ollama_base_url: str
    ollama_model: str
    voice_name: str
    allow_shell: bool
    require_confirmation: bool
    screen_stream_fps: float
    env_path: str
    available_voices: list[str]
    available_live_models: list[str]
    available_planner_models: list[str]


class ConfigUpdateRequest(BaseModel):
    """Partial configuration update payload."""

    gemini_api_key: str | None = None
    live_model: str | None = None
    planner_model: str | None = None
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    voice_name: str | None = None
    allow_shell: bool | None = None
    require_confirmation: bool | None = None
    screen_stream_fps: float | None = None


class KeyTestRequest(BaseModel):
    """Payload for testing a Gemini API key."""

    api_key: str


class KeyTestResult(BaseModel):
    """Result of validating a Gemini API key against the Gemini API."""

    valid: bool
    latency_ms: int | None = None
    models_count: int = 0
    error: str | None = None


class ConfigManager:
    """Manages ~/.yoo/.env loading, saving, and hot-reloading the Gemini client."""

    def __init__(self, env_path: Path = ENV_FILE_PATH) -> None:
        self.env_path = env_path
        self._client: genai.Client | None = None
        self.settings = self._load_from_disk()
        self._rebuild_client()

    def _ensure_env_file(self) -> None:
        self.env_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.env_path.parent, 0o700)
        except OSError:
            pass
        if not self.env_path.exists():
            self.env_path.touch(mode=0o600)
        else:
            try:
                os.chmod(self.env_path, 0o600)
            except OSError:
                pass

    @staticmethod
    def _parse_bool(val: str | None, default: bool) -> bool:
        if val is None:
            return default
        return val.strip().lower() in {"1", "true", "yes", "on"}

    def _load_from_disk(self) -> YooSettings:
        values: dict[str, str | None] = {}
        if self.env_path.exists():
            values = dotenv_values(self.env_path)

        # Fallback to process environment if not yet in ~/.yoo/.env
        api_key = (values.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
        return YooSettings(
            gemini_api_key=api_key,
            live_model=(values.get("YOO_LIVE_MODEL") or "gemini-4-live").strip(),
            planner_model=(values.get("YOO_PLANNER_MODEL") or "gemini-3.5-flash").strip(),
            ollama_base_url=(values.get("YOO_OLLAMA_BASE_URL") or "http://localhost:11434").strip(),
            ollama_model=(values.get("YOO_OLLAMA_MODEL") or "qwen2.5-vl:7b").strip(),
            voice_name=(values.get("YOO_VOICE_NAME") or "Aoede").strip(),
            allow_shell=self._parse_bool(values.get("YOO_ALLOW_SHELL"), True),
            require_confirmation=self._parse_bool(values.get("YOO_REQUIRE_CONFIRMATION"), True),
            screen_stream_fps=float(values.get("YOO_SCREEN_STREAM_FPS") or 1.0),
        )

    def _save_to_disk(self) -> None:
        self._ensure_env_file()
        env_str = str(self.env_path)
        s = self.settings
        set_key(env_str, "GEMINI_API_KEY", s.gemini_api_key)
        set_key(env_str, "YOO_LIVE_MODEL", s.live_model)
        set_key(env_str, "YOO_PLANNER_MODEL", s.planner_model)
        set_key(env_str, "YOO_OLLAMA_BASE_URL", s.ollama_base_url)
        set_key(env_str, "YOO_OLLAMA_MODEL", s.ollama_model)
        set_key(env_str, "YOO_VOICE_NAME", s.voice_name)
        set_key(env_str, "YOO_ALLOW_SHELL", str(s.allow_shell).lower())
        set_key(env_str, "YOO_REQUIRE_CONFIRMATION", str(s.require_confirmation).lower())
        set_key(env_str, "YOO_SCREEN_STREAM_FPS", str(s.screen_stream_fps))
        if s.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = s.gemini_api_key

    def _rebuild_client(self) -> None:
        key = self.settings.gemini_api_key.strip()
        if not key:
            self._client = None
            return
        self._client = genai.Client(
            api_key=key,
            http_options={"api_version": "v1beta"},
        )

    def get_client(self) -> genai.Client:
        """Return the active hot-reloaded Gemini client or raise if unconfigured."""
        if self._client is None:
            raise RuntimeError("Gemini API key is not configured. Open Settings to add your key.")
        return self._client

    def update(self, patch: ConfigUpdateRequest) -> PublicConfigResponse:
        """Apply partial updates, persist to ~/.yoo/.env, and hot-reload genai.Client."""
        data = self.settings.model_dump()
        updates = patch.model_dump(exclude_none=True)
        if "gemini_api_key" in updates:
            updates["gemini_api_key"] = updates["gemini_api_key"].strip()
        data.update(updates)
        self.settings = YooSettings(**data)
        self._save_to_disk()
        self._rebuild_client()
        return self.to_public()

    def to_public(self) -> PublicConfigResponse:
        s = self.settings
        return PublicConfigResponse(
            has_api_key=bool(s.gemini_api_key.strip()),
            masked_api_key=mask_api_key(s.gemini_api_key),
            live_model=s.live_model,
            planner_model=s.planner_model,
            ollama_base_url=s.ollama_base_url,
            ollama_model=s.ollama_model,
            voice_name=s.voice_name,
            allow_shell=s.allow_shell,
            require_confirmation=s.require_confirmation,
            screen_stream_fps=s.screen_stream_fps,
            env_path=str(self.env_path),
            available_voices=VOICE_PRESETS,
            available_live_models=LIVE_MODELS,
            available_planner_models=PLANNER_MODELS,
        )


async def validate_gemini_api_key(api_key: str) -> KeyTestResult:
    """Send a lightweight models.list() ping to validate a Gemini API key and measure latency."""
    cleaned = api_key.strip()
    if not cleaned:
        return KeyTestResult(valid=False, error="API key cannot be empty.")

    start = time.perf_counter()
    try:
        test_client = genai.Client(
            api_key=cleaned,
            http_options={"api_version": "v1beta"},
        )
        models_pager = await test_client.aio.models.list(config={"page_size": 10})
        count = 0
        async for _ in models_pager:
            count += 1
            if count >= 10:
                break
        latency_ms = int((time.perf_counter() - start) * 1000)
        return KeyTestResult(valid=True, latency_ms=latency_ms, models_count=count)
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        return KeyTestResult(
            valid=False,
            latency_ms=latency_ms,
            error=str(exc) or exc.__class__.__name__,
        )


config_manager = ConfigManager()
