"""Cross-site request guard for Yoo's local Brain API (HTTP + WebSocket).

Ported from MiniSkydive's `skydive_agent.api.security` to protect Yoo's
loopback FastAPI server against:
  * DNS rebinding via strict `Host` header validation.
  * CSRF / cross-site WebSocket hijacking via `Origin` validation.
  * Cross-site subresource/fetch requests via `Sec-Fetch-Site` checks.

Native clients (Electron main process, curl, Python scripts) send no `Origin`
or `Sec-Fetch-*` headers and are unaffected. Blocked HTTP requests receive
HTTP 403 JSON; blocked WebSocket handshakes are closed with code 1008 before
`accept`.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
from collections.abc import Iterable
from typing import Any
from urllib.parse import parse_qs, urlsplit

_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}
_MAX_LOGGED = 50
_TEST_HOSTS = frozenset({"testserver", "testclient"})
DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
LOOPBACK_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"


def _env_list(name: str) -> list[str]:
    return [x.strip() for x in os.environ.get(name, "").split(",") if x.strip()]


def _as_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    return [str(x).strip() for x in value if str(x).strip()]


def _split_host(value: str) -> tuple[str, int | None]:
    """'Host' header -> (lower-case hostname without brackets, port or None)."""
    value = value.strip().lower()
    if value.startswith("["):  # [::1]:8765
        end = value.find("]")
        if end < 0:
            return value, -1
        host, rest = value[1:end], value[end + 1 :]
        if rest and not rest.startswith(":"):
            return host.rstrip("."), -1
        port_s = rest[1:] if rest.startswith(":") else ""
    elif value.count(":") == 1:
        host, port_s = value.split(":", 1)
    else:  # plain hostname or bare IPv6 literal
        host, port_s = value, ""
    if port_s:
        try:
            port = int(port_s)
        except ValueError:
            port = -1
        else:
            if not (1 <= port <= 65535):
                port = -1
    else:
        port = None
    return host.rstrip("."), port


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
        return True
    except ValueError:
        return False


def _norm_origin(origin: str) -> str | None:
    """'http://LocalHost:8765/' -> 'http://localhost:8765' (explicit port); None if invalid."""
    try:
        parts = urlsplit(origin.strip())
        scheme = (parts.scheme or "").lower()
        host = (parts.hostname or "").lower()
        port = parts.port or _DEFAULT_PORTS.get(scheme)
    except ValueError:
        return None
    if not scheme or not host or port is None:
        return None
    host_s = f"[{host}]" if ":" in host else host
    return f"{scheme}://{host_s}:{port}"


def get_allowed_origins(extra: Iterable[str] | str = ()) -> list[str]:
    """Return configured allowed CORS/API origins (default Vite dev + YOO_ALLOWED_ORIGINS)."""
    origins: list[str] = []
    seen: set[str] = set()
    for raw in [*DEFAULT_ALLOWED_ORIGINS, *_as_list(extra), *_env_list("YOO_ALLOWED_ORIGINS")]:
        if raw == "*":
            continue
        cleaned = raw.rstrip("/")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            origins.append(cleaned)
    return origins


def _is_file_or_null_origin(origin: str) -> bool:
    """Return True for Electron file:// or opaque 'null' origins."""
    low = origin.strip().lower()
    return low == "null" or low == "file://" or low.startswith("file://")


def _extract_client_token(headers: dict[str, str], scope: dict[str, Any]) -> str:
    """Extract client auth token from X-Yoo-Token header or query parameter `token`."""
    hdr = (headers.get("x-yoo-token") or "").strip()
    if hdr:
        return hdr
    raw_qs = scope.get("query_string") or b""
    if raw_qs:
        try:
            qs = parse_qs(raw_qs.decode("latin-1"), keep_blank_values=False)
            vals = qs.get("token")
            if vals:
                return vals[0].strip()
        except Exception:
            pass
    return ""


class LocalOriginGuard:
    """Pure ASGI middleware protecting both `http` and `websocket` scopes."""

    def __init__(
        self,
        app: Any,
        *,
        allowed_hosts: Iterable[str] | str = (),
        allowed_origins: Iterable[str] | str = (),
        client_token: str | None = None,
    ) -> None:
        self.app = app
        hosts = [h.lower() for h in [*_as_list(allowed_hosts), *_env_list("YOO_ALLOWED_HOSTS")]]
        self.any_host = "*" in hosts
        self.allowed_hosts = {_split_host(h)[0] for h in hosts if h != "*"}
        origins = [
            *DEFAULT_ALLOWED_ORIGINS,
            *_as_list(allowed_origins),
            *_env_list("YOO_ALLOWED_ORIGINS"),
        ]
        self.any_origin = "*" in origins
        self.allowed_origins = {n for n in (_norm_origin(o) for o in origins if o != "*") if n}
        self._explicit_client_token = client_token
        self._logged = 0

    def _expected_client_token(self) -> str:
        if self._explicit_client_token is not None:
            return self._explicit_client_token.strip()
        return os.environ.get("YOO_CLIENT_TOKEN", "").strip()

    def _token_ok(self, headers: dict[str, str], scope: dict[str, Any]) -> bool:
        expected = self._expected_client_token()
        if not expected:
            return False
        provided = _extract_client_token(headers, scope)
        if not provided:
            return False
        return hmac.compare_digest(provided, expected)

    def _host_ok(self, host_header: str | None) -> bool:
        if host_header is None or self.any_host:
            return True  # HTTP/1.0 clients without Host cannot come from a browser
        host, port = _split_host(host_header)
        if port == -1:
            return False
        return (
            host == "localhost"
            or host in _TEST_HOSTS
            or _is_ip_literal(host)
            or host in self.allowed_hosts
        )

    def _origin_ok(self, origin: str, host_header: str | None, scope_scheme: str) -> bool:
        if self.any_origin:
            return True
        norm = _norm_origin(origin)
        if norm is None:  # includes "null"
            return False
        if norm in self.allowed_origins:
            return True
        if host_header is None:
            return False
        http_scheme = {"ws": "http", "wss": "https"}.get(scope_scheme, scope_scheme)
        host, port = _split_host(host_header)
        if port == -1:
            return False
        port = port or _DEFAULT_PORTS.get(http_scheme)
        own = _norm_origin(f"{http_scheme}://{'[' + host + ']' if ':' in host else host}:{port}")
        return norm == own

    def check(self, scope: dict[str, Any]) -> str | None:
        """Return a block reason string, or None to allow the request."""
        headers: dict[str, str] = {}
        for k, v in scope.get("headers") or ():
            headers.setdefault(k.decode("latin-1").lower(), v.decode("latin-1"))
        host = headers.get("host")
        if not self._host_ok(host):
            return f"untrusted Host header {host!r} (possible DNS rebinding)"
        origin = headers.get("origin")
        token_trusted = False
        if origin is not None and _is_file_or_null_origin(origin):
            if self._token_ok(headers, scope):
                token_trusted = True
            else:
                return f"cross-origin request from {origin!r}"
        elif origin is not None and not self._origin_ok(origin, host, scope.get("scheme", "http")):
            return f"cross-origin request from {origin!r}"
        site = (headers.get("sec-fetch-site") or "").lower()
        if site and site not in ("same-origin", "none"):
            trusted_origin = token_trusted or (
                origin is not None
                and (self.any_origin or _norm_origin(origin) in self.allowed_origins)
            )
            navigation = (
                scope["type"] == "http"
                and scope.get("method") in ("GET", "HEAD")
                and headers.get("sec-fetch-mode") == "navigate"
            )
            if not (trusted_origin or navigation or self._token_ok(headers, scope)):
                return f"cross-site request (Sec-Fetch-Site: {site})"
        return None

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        reason = self.check(scope)
        if reason is None:
            await self.app(scope, receive, send)
            return
        self._log(scope, reason)
        if scope["type"] == "websocket":
            msg = await receive()
            if msg.get("type") == "websocket.connect":
                await send({"type": "websocket.close", "code": 1008, "reason": "forbidden"})
            return
        body = json.dumps(
            {
                "error": "forbidden",
                "detail": (
                    f"Blocked by Yoo local API guard: {reason}. "
                    "Native clients are unaffected; to allow a trusted web page add its "
                    "origin to YOO_ALLOWED_ORIGINS."
                ),
            }
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    def _log(self, scope: dict[str, Any], reason: str) -> None:
        if self._logged >= _MAX_LOGGED:
            return
        self._logged += 1
        kind = "WS" if scope["type"] == "websocket" else scope.get("method", "?")
        tail = " (further blocked requests are not logged)" if self._logged == _MAX_LOGGED else ""
        print(f"[Yoo] Security: blocked {kind} {scope.get('path', '')}: {reason}{tail}", flush=True)


def is_loopback_host(host: str) -> bool:
    """Return True if host is localhost or a loopback IP literal (IPv4/IPv6)."""
    host = host.strip().strip("[]").split("%", 1)[0].lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
