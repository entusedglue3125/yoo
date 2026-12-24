"""OS, desktop environment, shell traits (hot corner / taskbar), and tool fingerprinting."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_DOCK_EXTENSIONS = (
    "zorin-taskbar",
    "zorin-dash",
    "dash-to-dock",
    "dash-to-panel",
    "ubuntu-dock",
)
_OPTIONAL_TOOLS = ("playerctl", "wmctrl", "xdotool", "gsettings", "gnome-extensions")
_DOMAIN_RE = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|app|co|ai|tv|fm|in|so|be))\b", re.IGNORECASE)


@dataclass
class EnvironmentProfile:
    os_name: str
    distro_id: str = ""
    distro_pretty: str = ""
    desktop: str = ""
    session_type: str = ""
    hot_corners_enabled: bool | None = None
    has_persistent_taskbar: bool | None = None
    dock_extensions: list[str] = field(default_factory=list)
    enabled_extensions: list[str] = field(default_factory=list)
    shell_traits: list[str] = field(default_factory=list)
    available_tools: list[str] = field(default_factory=list)
    detected_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_prompt_block(self) -> str:
        lines = [
            f"- OS: {self.distro_pretty or self.os_name} ({self.session_type or 'unknown'})",
        ]
        if self.desktop:
            lines.append(f"- Desktop: {self.desktop}")
        if self.shell_traits:
            lines.append(f"- Shell traits: {', '.join(self.shell_traits)}")
        if self.dock_extensions:
            lines.append(f"- Active dock/taskbar: {', '.join(self.dock_extensions)}")
        elif self.os_name == "linux" and "gnome" in self.desktop.lower():
            lines.append("- Dock/taskbar: none persistent (use `press super` for Activities Overview)")
        if self.available_tools:
            lines.append(f"- Helper CLIs: {', '.join(self.available_tools)}")
        return "\n".join(lines)


def parse_os_release(text: str) -> tuple[str, str]:
    """Parse /etc/os-release content into (distro_id, pretty_name)."""
    distro_id = ""
    pretty = ""
    for line in text.splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip().strip('"').strip("'")
        if key == "ID":
            distro_id = val.lower()
        elif key == "PRETTY_NAME":
            pretty = val
    return distro_id, pretty


def _run_readonly(cmd: list[str], timeout: float = 1.5) -> str:
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def parse_gnome_traits(
    *,
    desktop: str,
    hot_corner_raw: str,
    extensions_raw: str,
) -> tuple[bool | None, bool | None, list[str], list[str], list[str]]:
    """Derive hot-corner/taskbar booleans and normalized shell_traits from GNOME CLI outputs."""
    hot_corners: bool | None = None
    hc = hot_corner_raw.strip().lower()
    if hc == "true":
        hot_corners = True
    elif hc == "false":
        hot_corners = False

    enabled_exts = [line.strip() for line in extensions_raw.splitlines() if line.strip()]
    dock_exts = [
        ext for ext in enabled_exts if any(marker in ext.lower() for marker in _DOCK_EXTENSIONS)
    ]

    has_taskbar: bool | None = None
    if extensions_raw.strip() or "gnome" in desktop.lower():
        has_taskbar = bool(dock_exts)

    traits: list[str] = []
    if has_taskbar is False:
        traits.append("no_taskbar")
    elif has_taskbar is True:
        traits.append("has_taskbar")
    if hot_corners is True:
        traits.append("hot_corner")
    if any("zorin-taskbar" in e.lower() for e in dock_exts):
        traits.append("zorin_taskbar_active")
    return hot_corners, has_taskbar, dock_exts, enabled_exts, traits


def extract_domain_hint(window_title: str) -> str:
    """Best-effort domain extraction from window title (or known web app titles)."""
    lower = (window_title or "").lower()
    if not lower:
        return ""
    if "spotify" in lower and any(b in lower for b in ("chrome", "brave", "firefox", "chromium", "edge")):
        return "open.spotify.com"
    if "youtube" in lower and any(b in lower for b in ("chrome", "brave", "firefox", "chromium", "edge")):
        return "youtube.com"
    m = _DOMAIN_RE.search(lower)
    return m.group(1).lower() if m else ""


def detect_environment() -> EnvironmentProfile:
    """Probe the local OS, distro, desktop shell traits, and helper CLIs (read-only)."""
    os_name = "linux" if sys.platform.startswith("linux") else ("macos" if sys.platform == "darwin" else "windows")
    distro_id = ""
    distro_pretty = platform.platform()
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").strip()
    session_type = os.environ.get("XDG_SESSION_TYPE", "").strip().lower()
    tools = [t for t in _OPTIONAL_TOOLS if shutil.which(t)]

    hot_corners: bool | None = None
    has_taskbar: bool | None = None
    dock_exts: list[str] = []
    enabled_exts: list[str] = []
    shell_traits: list[str] = []

    if os_name == "linux":
        os_rel = Path("/etc/os-release")
        if os_rel.is_file():
            try:
                distro_id, pretty = parse_os_release(os_rel.read_text(encoding="utf-8", errors="replace"))
                if pretty:
                    distro_pretty = pretty
            except OSError:
                pass

        if "gnome" in desktop.lower() or "zorin" in desktop.lower() or "zorin" in distro_id:
            hc_raw = _run_readonly(["gsettings", "get", "org.gnome.desktop.interface", "enable-hot-corners"]) if "gsettings" in tools else ""
            ext_raw = _run_readonly(["gnome-extensions", "list", "--enabled"]) if "gnome-extensions" in tools else ""
            hot_corners, has_taskbar, dock_exts, enabled_exts, shell_traits = parse_gnome_traits(
                desktop=desktop,
                hot_corner_raw=hc_raw,
                extensions_raw=ext_raw,
            )

    return EnvironmentProfile(
        os_name=os_name,
        distro_id=distro_id,
        distro_pretty=distro_pretty,
        desktop=desktop,
        session_type=session_type,
        hot_corners_enabled=hot_corners,
        has_persistent_taskbar=has_taskbar,
        dock_extensions=dock_exts,
        enabled_extensions=enabled_exts,
        shell_traits=shell_traits,
        available_tools=tools,
        detected_at=time.time(),
    )


class EnvironmentCache:
    def __init__(self, ttl_seconds: float = 120.0) -> None:
        self._ttl = ttl_seconds
        self._profile: EnvironmentProfile | None = None

    def get(self, refresh: bool = False) -> EnvironmentProfile:
        now = time.time()
        if refresh or self._profile is None or (now - self._profile.detected_at) > self._ttl:
            self._profile = detect_environment()
        return self._profile


environment_cache = EnvironmentCache()
