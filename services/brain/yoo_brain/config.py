"""Configuration and Gemini API Key Manager with ~/.yoo/.env + keyring persistence and hot-reload."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import keyring
from dotenv import dotenv_values
from google import genai
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("yoo_brain.config")

YOO_DIR = Path.home() / ".yoo"
ENV_FILE_PATH = YOO_DIR / ".env"
KEYRING_SERVICE = "yoo-os-agent"
KEYRING_USER = "gemini_api_key"

EXECUTION_MODES = ("dry_run", "background", "drive", "guide")
PROVIDER_MODES = ("gemini", "ollama", "demo")
TRANSPORT_MODES = ("duplex", "hybrid", "legacy")
DEFAULT_DUPLEX_MODEL = "gemini-live-duplex-1"
DEFAULT_HYBRID_MODEL = "gemini-live-1"
VOICE_PRESETS = ["Aoede", "Puck", "Charon", "Kore", "Fenrir"]
LIVE_MODELS = [
    "gemini-4-live",
    "gemini-3.8-live",
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-preview-12-2025",
]
DECIDER_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "ollama",
    "demo",
]
PLANNER_MODELS = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-pro",
    "ollama",
    "demo",
]
DEFAULT_EXCLUDED_APPS = [
    "1password",
    "bitwarden",
    "keepassxc",
    "gnome-keyring",
    "bank",
    "paypal",
    "wallet",
]


def mask_api_key(key: str | None) -> str:
    """Return a masked API key for safe display."""
    if not key:
        return ""
    stripped = key.strip()
    if len(stripped) <= 10:
        return "*" * len(stripped)
    return f"{stripped[:6]}...{stripped[-4:]}"


class YooSettings(BaseModel):
    """Runtime settings for Yoo persisted in ~/.yoo/.env."""

    gemini_api_key: str = ""
    provider_mode: Literal["gemini", "ollama", "demo"] = "gemini"
    execution_mode: Literal["dry_run", "background", "drive", "guide"] = "dry_run"
    decider_model: str = "gemini-3.5-flash-lite"
    planner_model: str = "gemini-2.5-flash"
    live_model: str = "gemini-4-live"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5vl:7b"
    voice_name: str = "Aoede"
    private_mode: bool = False
    excluded_apps: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDED_APPS))
    allow_shell: bool = True
    require_confirmation: bool = True
    screen_stream_fps: float = Field(default=1.0, ge=0.2, le=5.0)
    wake_word_enabled: bool = True
    wake_word_sensitivity: float = Field(default=0.55, ge=0.1, le=0.95)
    wake_word_onnx_path: str = str(YOO_DIR / "models" / "yoo.onnx")
    wake_word_whisper_model: str = "tiny.en"
    auto_sleep_seconds: int = Field(default=15, ge=5, le=120)
    hover_delay_ms: int = Field(default=200, ge=0, le=800)
    collapse_delay_ms: int = Field(default=300, ge=100, le=1200)
    grounding_backend: Literal["auto", "omniparser", "ui_tars", "gemini", "ollama"] = "auto"
    omniparser_url: str = "http://127.0.0.1:8770"
    ui_tars_model: str = "ui-tars-1.5:7b-q4_K_M"
    vision_target: str = "display:1"
    show_omniparser_boxes: bool = False
    transport_mode: Literal["duplex", "hybrid", "legacy"] = "legacy"
    duplex_model: str = DEFAULT_DUPLEX_MODEL
    hybrid_model: str = DEFAULT_HYBRID_MODEL
    som_overlay_enabled: bool = False
    ollama_keep_alive: int = -1

    @field_validator("ollama_base_url", "omniparser_url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("Service URL cannot be empty.")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Service URL must use http:// or https:// scheme: {cleaned!r}")
        return cleaned


class PublicConfigResponse(BaseModel):
    """Sanitized configuration payload returned to the Notch UI and MCP callers."""

    has_api_key: bool
    masked_api_key: str
    provider_mode: str
    execution_mode: str
    decider_model: str
    planner_model: str
    live_model: str
    ollama_base_url: str
    ollama_model: str
    voice_name: str
    private_mode: bool
    excluded_apps: list[str]
    allow_shell: bool
    require_confirmation: bool
    screen_stream_fps: float
    wake_word_enabled: bool
    wake_word_sensitivity: float
    wake_word_onnx_path: str
    wake_word_whisper_model: str
    auto_sleep_seconds: int
    hover_delay_ms: int
    collapse_delay_ms: int
    grounding_backend: str
    omniparser_url: str
    ui_tars_model: str
    vision_target: str
    show_omniparser_boxes: bool
    transport_mode: str = "legacy"
    duplex_model: str = DEFAULT_DUPLEX_MODEL
    hybrid_model: str = DEFAULT_HYBRID_MODEL
    som_overlay_enabled: bool = False
    ollama_keep_alive: int = -1
    env_path: str
    available_execution_modes: list[str]
    available_provider_modes: list[str]
    available_transport_modes: list[str] = Field(default_factory=lambda: list(TRANSPORT_MODES))
    available_voices: list[str]
    available_live_models: list[str]
    available_decider_models: list[str]
    available_planner_models: list[str]


class ConfigUpdateRequest(BaseModel):
    """Partial configuration update payload."""

    gemini_api_key: str | None = None
    provider_mode: Literal["gemini", "ollama", "demo"] | None = None
    execution_mode: Literal["dry_run", "background", "drive", "guide"] | None = None
    decider_model: str | None = None
    planner_model: str | None = None
    live_model: str | None = None
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    voice_name: str | None = None
    private_mode: bool | None = None
    excluded_apps: list[str] | None = None
    allow_shell: bool | None = None
    require_confirmation: bool | None = None
    screen_stream_fps: float | None = None
    wake_word_enabled: bool | None = None
    wake_word_sensitivity: float | None = None
    wake_word_onnx_path: str | None = None
    wake_word_whisper_model: str | None = None
    auto_sleep_seconds: int | None = None
    hover_delay_ms: int | None = None
    collapse_delay_ms: int | None = None
    grounding_backend: Literal["auto", "omniparser", "ui_tars", "gemini", "ollama"] | None = None
    omniparser_url: str | None = None
    ui_tars_model: str | None = None
    vision_target: str | None = None
    show_omniparser_boxes: bool | None = None
    transport_mode: Literal["duplex", "hybrid", "legacy"] | None = None
    duplex_model: str | None = None
    hybrid_model: str | None = None
    som_overlay_enabled: bool | None = None
    ollama_keep_alive: int | None = None


class KeyTestRequest(BaseModel):
    api_key: str


class KeyTestResult(BaseModel):
    valid: bool
    latency_ms: int | None = None
    models_count: int = 0
    error: str | None = None


class ConfigManager:
    """Manages ~/.yoo/.env + keyring persistence and hot-reloads genai.Client."""

    def __init__(self, env_path: Path = ENV_FILE_PATH, use_keyring: bool = True) -> None:
        self.env_path = env_path
        self.use_keyring = use_keyring
        self._lock = threading.RLock()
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

    def _read_keyring_key(self) -> str:
        if not self.use_keyring:
            return ""
        try:
            return (keyring.get_password(KEYRING_SERVICE, KEYRING_USER) or "").strip()
        except Exception as exc:
            logger.warning("Keyring read failed (%s); falling back to env/.env.", exc)
            return ""

    def _write_keyring_key(self, key: str) -> bool:
        if not self.use_keyring or not key:
            return False
        try:
            keyring.set_password(KEYRING_SERVICE, KEYRING_USER, key)
            return True
        except Exception as exc:
            logger.warning(
                "Keyring write failed (%s); falling back to plaintext GEMINI_API_KEY in %s.",
                exc,
                self.env_path,
            )
            return False

    def _delete_keyring_key(self) -> None:
        if not self.use_keyring:
            return
        try:
            keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)
        except Exception as exc:
            # Missing password is expected on clear; log only at debug level.
            logger.debug("Keyring delete skipped/failed: %s", exc)

    def _load_from_disk(self) -> YooSettings:
        values: dict[str, str | None] = {}
        if self.env_path.exists():
            values = dotenv_values(self.env_path)

        # Explicit environment variables take precedence over .env / keyring fallbacks.
        api_key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or self._read_keyring_key()
            or (values.get("GEMINI_API_KEY") or "").strip()
        )
        excluded_raw = values.get("YOO_EXCLUDED_APPS")
        excluded = (
            [item.strip() for item in excluded_raw.split(",") if item.strip()]
            if excluded_raw is not None
            else list(DEFAULT_EXCLUDED_APPS)
        )
        provider = (values.get("YOO_PROVIDER_MODE") or "gemini").strip()
        if provider not in PROVIDER_MODES:
            provider = "gemini"
        exec_mode = (values.get("YOO_EXECUTION_MODE") or "dry_run").strip()
        if exec_mode not in EXECUTION_MODES:
            exec_mode = "dry_run"
        transport_mode = (values.get("YOO_TRANSPORT_MODE") or "legacy").strip().lower()
        if transport_mode not in TRANSPORT_MODES:
            transport_mode = "legacy"
        try:
            ollama_keep_alive = int(values.get("YOO_OLLAMA_KEEP_ALIVE") or -1)
        except ValueError:
            ollama_keep_alive = -1

        def _safe_url(raw: str | None, fallback: str) -> str:
            cand = (raw or fallback).strip()
            parsed = urlparse(cand)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                logger.warning("Ignoring invalid URL scheme in config (%r); using %s.", cand, fallback)
                return fallback
            return cand

        return YooSettings(
            gemini_api_key=api_key,
            provider_mode=provider,  # type: ignore[arg-type]
            execution_mode=exec_mode,  # type: ignore[arg-type]
            decider_model=(values.get("YOO_DECIDER_MODEL") or "gemini-3.5-flash-lite").strip(),
            planner_model=(values.get("YOO_PLANNER_MODEL") or "gemini-2.5-flash").strip(),
            live_model=(values.get("YOO_LIVE_MODEL") or "gemini-4-live").strip(),
            ollama_base_url=_safe_url(values.get("YOO_OLLAMA_BASE_URL"), "http://localhost:11434"),
            ollama_model=(values.get("YOO_OLLAMA_MODEL") or "qwen2.5vl:7b").strip(),
            voice_name=(values.get("YOO_VOICE_NAME") or "Aoede").strip(),
            private_mode=self._parse_bool(values.get("YOO_PRIVATE_MODE"), False),
            excluded_apps=excluded,
            allow_shell=self._parse_bool(values.get("YOO_ALLOW_SHELL"), True),
            require_confirmation=self._parse_bool(values.get("YOO_REQUIRE_CONFIRMATION"), True),
            screen_stream_fps=float(values.get("YOO_SCREEN_STREAM_FPS") or 1.0),
            wake_word_enabled=self._parse_bool(values.get("YOO_WAKE_WORD_ENABLED"), True),
            wake_word_sensitivity=float(values.get("YOO_WAKE_WORD_SENSITIVITY") or 0.55),
            wake_word_onnx_path=(values.get("YOO_WAKE_WORD_ONNX_PATH") or str(YOO_DIR / "models" / "yoo.onnx")).strip(),
            wake_word_whisper_model=(values.get("YOO_WAKE_WORD_WHISPER_MODEL") or "tiny.en").strip(),
            auto_sleep_seconds=int(values.get("YOO_AUTO_SLEEP_SECONDS") or 15),
            hover_delay_ms=int(values.get("YOO_HOVER_DELAY_MS") or 200),
            collapse_delay_ms=int(values.get("YOO_COLLAPSE_DELAY_MS") or 300),
            grounding_backend=(values.get("YOO_GROUNDING_BACKEND") or "auto").strip(),  # type: ignore[arg-type]
            omniparser_url=_safe_url(values.get("YOO_OMNIPARSER_URL"), "http://127.0.0.1:8770"),
            ui_tars_model=(values.get("YOO_UI_TARS_MODEL") or "ui-tars-1.5:7b-q4_K_M").strip(),
            vision_target=(values.get("YOO_VISION_TARGET") or "display:1").strip(),
            show_omniparser_boxes=self._parse_bool(values.get("YOO_SHOW_OMNIPARSER_BOXES"), False),
            transport_mode=transport_mode,  # type: ignore[arg-type]
            duplex_model=(values.get("YOO_DUPLEX_MODEL") or DEFAULT_DUPLEX_MODEL).strip(),
            hybrid_model=(values.get("YOO_HYBRID_MODEL") or DEFAULT_HYBRID_MODEL).strip(),
            som_overlay_enabled=self._parse_bool(values.get("YOO_SOM_OVERLAY"), False),
            ollama_keep_alive=ollama_keep_alive,
        )

    @staticmethod
    def _format_env_value(val: str) -> str:
        safe = val.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{safe}'"

    def _save_to_disk(self) -> None:
        self._ensure_env_file()
        s = self.settings
        entries: list[tuple[str, str]] = [
            ("GEMINI_API_KEY", s.gemini_api_key),
            ("YOO_PROVIDER_MODE", s.provider_mode),
            ("YOO_EXECUTION_MODE", s.execution_mode),
            ("YOO_DECIDER_MODEL", s.decider_model),
            ("YOO_PLANNER_MODEL", s.planner_model),
            ("YOO_LIVE_MODEL", s.live_model),
            ("YOO_OLLAMA_BASE_URL", s.ollama_base_url),
            ("YOO_OLLAMA_MODEL", s.ollama_model),
            ("YOO_VOICE_NAME", s.voice_name),
            ("YOO_PRIVATE_MODE", str(s.private_mode).lower()),
            ("YOO_EXCLUDED_APPS", ",".join(s.excluded_apps)),
            ("YOO_ALLOW_SHELL", str(s.allow_shell).lower()),
            ("YOO_REQUIRE_CONFIRMATION", str(s.require_confirmation).lower()),
            ("YOO_SCREEN_STREAM_FPS", str(s.screen_stream_fps)),
            ("YOO_WAKE_WORD_ENABLED", str(s.wake_word_enabled).lower()),
            ("YOO_WAKE_WORD_SENSITIVITY", str(s.wake_word_sensitivity)),
            ("YOO_WAKE_WORD_ONNX_PATH", s.wake_word_onnx_path),
            ("YOO_WAKE_WORD_WHISPER_MODEL", s.wake_word_whisper_model),
            ("YOO_AUTO_SLEEP_SECONDS", str(s.auto_sleep_seconds)),
            ("YOO_HOVER_DELAY_MS", str(s.hover_delay_ms)),
            ("YOO_COLLAPSE_DELAY_MS", str(s.collapse_delay_ms)),
            ("YOO_GROUNDING_BACKEND", s.grounding_backend),
            ("YOO_OMNIPARSER_URL", s.omniparser_url),
            ("YOO_UI_TARS_MODEL", s.ui_tars_model),
            ("YOO_VISION_TARGET", s.vision_target),
            ("YOO_SHOW_OMNIPARSER_BOXES", str(s.show_omniparser_boxes).lower()),
            ("YOO_TRANSPORT_MODE", s.transport_mode),
            ("YOO_DUPLEX_MODEL", s.duplex_model),
            ("YOO_HYBRID_MODEL", s.hybrid_model),
            ("YOO_SOM_OVERLAY", str(s.som_overlay_enabled).lower()),
            ("YOO_OLLAMA_KEEP_ALIVE", str(s.ollama_keep_alive)),
        ]
        # Preserve any unknown custom keys already present in .env
        known = {k for k, _ in entries}
        existing_values = dotenv_values(self.env_path) if self.env_path.exists() else {}
        for k, v in existing_values.items():
            if k not in known and v is not None:
                entries.append((k, v))

        if s.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = s.gemini_api_key
            stored_in_keyring = self._write_keyring_key(s.gemini_api_key)
            if not stored_in_keyring and self.use_keyring:
                logger.warning("Storing GEMINI_API_KEY in plaintext %s (mode 0600).", self.env_path)
        else:
            os.environ.pop("GEMINI_API_KEY", None)
            self._delete_keyring_key()
            entries = [(k, v) for k, v in entries if k != "GEMINI_API_KEY"]

        content = "".join(f"{k}={self._format_env_value(v)}\n" for k, v in entries)
        fd, tmp_name = tempfile.mkstemp(prefix=".env.tmp.", dir=str(self.env_path.parent))
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(content)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_name, self.env_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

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
        """Return active Gemini client or raise if unconfigured."""
        if self._client is None:
            raise RuntimeError("Gemini API key is not configured. Open the Notch Setup to add your key.")
        return self._client

    def update(self, patch: ConfigUpdateRequest) -> PublicConfigResponse:
        """Apply partial updates atomically, persist to ~/.yoo/.env + keyring, and hot-reload genai.Client."""
        with self._lock:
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
            provider_mode=s.provider_mode,
            execution_mode=s.execution_mode,
            decider_model=s.decider_model,
            planner_model=s.planner_model,
            live_model=s.live_model,
            ollama_base_url=s.ollama_base_url,
            ollama_model=s.ollama_model,
            voice_name=s.voice_name,
            private_mode=s.private_mode,
            excluded_apps=list(s.excluded_apps),
            allow_shell=s.allow_shell,
            require_confirmation=s.require_confirmation,
            screen_stream_fps=s.screen_stream_fps,
            wake_word_enabled=s.wake_word_enabled,
            wake_word_sensitivity=s.wake_word_sensitivity,
            wake_word_onnx_path=s.wake_word_onnx_path,
            wake_word_whisper_model=s.wake_word_whisper_model,
            auto_sleep_seconds=s.auto_sleep_seconds,
            hover_delay_ms=s.hover_delay_ms,
            collapse_delay_ms=s.collapse_delay_ms,
            grounding_backend=s.grounding_backend,
            omniparser_url=s.omniparser_url,
            ui_tars_model=s.ui_tars_model,
            vision_target=s.vision_target,
            show_omniparser_boxes=s.show_omniparser_boxes,
            transport_mode=s.transport_mode,
            duplex_model=s.duplex_model,
            hybrid_model=s.hybrid_model,
            som_overlay_enabled=s.som_overlay_enabled,
            ollama_keep_alive=s.ollama_keep_alive,
            env_path=str(self.env_path),
            available_execution_modes=list(EXECUTION_MODES),
            available_provider_modes=list(PROVIDER_MODES),
            available_transport_modes=list(TRANSPORT_MODES),
            available_voices=VOICE_PRESETS,
            available_live_models=LIVE_MODELS,
            available_decider_models=DECIDER_MODELS,
            available_planner_models=PLANNER_MODELS,
        )


async def validate_gemini_api_key(api_key: str) -> KeyTestResult:
    """Validate a Gemini API key with a lightweight models.list() call and measure latency."""
    cleaned = api_key.strip()
    if not cleaned:
        return KeyTestResult(valid=False, error="API key cannot be empty.")

    start = time.perf_counter()
    try:
        test_client = genai.Client(
            api_key=cleaned,
            http_options={"api_version": "v1beta"},
        )
        pager = await test_client.aio.models.list(config={"page_size": 10})
        count = 0
        async for _ in pager:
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
