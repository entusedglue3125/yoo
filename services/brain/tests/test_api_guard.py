"""Tests for Yoo's local API cross-site/DNS-rebinding guard (`api_guard.py`)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from yoo_brain.api_guard import LocalOriginGuard, is_loopback_host


def _make_app(*, allowed_hosts=(), allowed_origins=()) -> FastAPI:
    app = FastAPI()
    app.add_middleware(
        LocalOriginGuard,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )

    @app.get("/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/api/kill-switch")
    async def kill_switch(request: Request) -> dict[str, bool]:
        return {"ok": True}

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_json({"ok": True})
        await websocket.close()

    return app


def test_is_loopback_host() -> None:
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("[::1]") is True
    assert is_loopback_host("::1") is True
    assert is_loopback_host("::1%lo0") is True
    assert is_loopback_host("192.168.1.5") is False
    assert is_loopback_host("evil.example") is False
    assert is_loopback_host("testclient") is False


def test_valid_loopback_and_same_origin_allowed() -> None:
    client = TestClient(_make_app())
    r = client.get("/health", headers={"Host": "127.0.0.1:8765"})
    assert r.status_code == 200

    r = client.get(
        "/health",
        headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
    )
    assert r.status_code == 200

    r = client.get("/health", headers={"Host": "[::1]:8765"})
    assert r.status_code == 200

    r = client.get("/health", headers={"Host": "[fe80::1%eth0]:8765"})
    assert r.status_code == 200


def test_evil_host_and_malformed_port_rejected() -> None:
    client = TestClient(_make_app())
    r = client.get("/health", headers={"Host": "evil.attacker.test:8765"})
    assert r.status_code == 403
    assert r.json()["error"] == "forbidden"

    r = client.get("/health", headers={"Host": "127.0.0.1:notaport"})
    assert r.status_code == 403

    r = client.get("/health", headers={"Host": "[::1]:99999"})
    assert r.status_code == 403


def test_evil_origin_and_null_origin_rejected_http_and_ws() -> None:
    client = TestClient(_make_app())

    for bad_origin in ("https://evil.example", "null"):
        r = client.post(
            "/api/kill-switch",
            headers={"Host": "127.0.0.1:8765", "Origin": bad_origin},
        )
        assert r.status_code == 403
        assert r.json()["error"] == "forbidden"

        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(
                "/ws/events",
                headers={"Host": "127.0.0.1:8765", "Origin": bad_origin},
            ):
                pass
        assert exc_info.value.code == 1008


def test_cross_site_sec_fetch_site_rejected_except_navigation() -> None:
    client = TestClient(_make_app())

    r = client.get(
        "/health",
        headers={"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "cross-site"},
    )
    assert r.status_code == 403

    r = client.get(
        "/health",
        headers={
            "Host": "127.0.0.1:8765",
            "Sec-Fetch-Site": "cross-site",
            "Sec-Fetch-Mode": "navigate",
        },
    )
    assert r.status_code == 200

    r = client.get(
        "/health",
        headers={"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "same-origin"},
    )
    assert r.status_code == 200


def test_allowlisted_origin_and_ws_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOO_ALLOWED_ORIGINS", "https://trusted.local:8443")
    monkeypatch.setenv("YOO_ALLOWED_HOSTS", "brain.local")
    client = TestClient(_make_app())

    r = client.get(
        "/health",
        headers={
            "Host": "brain.local:8765",
            "Origin": "https://trusted.local:8443",
            "Sec-Fetch-Site": "cross-site",
        },
    )
    assert r.status_code == 200

    with client.websocket_connect(
        "/ws/events",
        headers={"Host": "127.0.0.1:8765", "Origin": "https://trusted.local:8443"},
    ) as ws:
        assert ws.receive_json() == {"ok": True}
