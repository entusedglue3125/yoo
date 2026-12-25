"""Microsoft OmniParser v2 singleton wrapper with CaptureRect global coordinate mapping."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
import logging
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from yoo_brain.config import YOO_DIR, config_manager
from yoo_brain.dpi import CaptureRect, local_box_to_global

logger = logging.getLogger("yoo_brain.omniparser")

_REPO_ROOT = Path(__file__).resolve().parents[3]
_OMNIPARSER_PYTHON = _REPO_ROOT / "services" / "omniparser" / ".venv" / "bin" / "python"
_OMNIPARSER_SCRIPT = _REPO_ROOT / "services" / "omniparser" / "omniparser_server.py"
_OMNIPARSER_DIR = _REPO_ROOT / "services" / "omniparser"
_WEIGHTS_ROOT = YOO_DIR / "models" / "omniparser-v2"


@dataclass(frozen=True)
class OmniElement:
    """Single detected UI element with local box, global CaptureRect center/bbox, OCR & Florence-2 caption."""

    id: int
    bbox: list[int]
    global_center: tuple[int, int]
    global_bbox: dict[str, int]
    ocr_text: str
    icon_description: str
    label: str
    type: str
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "label": self.label,
            "ocr_text": self.ocr_text,
            "icon_description": self.icon_description,
            "confidence": self.confidence,
            "bbox_xyxy": list(self.bbox),
            "bbox": dict(self.global_bbox),
            "center": {"x": self.global_center[0], "y": self.global_center[1]},
        }


@dataclass
class OmniParserResult:
    """Structured OmniParser v2 output aligned to a specific CaptureRect."""

    annotated_image_base64: str
    elements_map: dict[int, OmniElement]
    elements: list[dict[str, Any]]
    capture_rect: CaptureRect
    device: str
    detector_version: str
    latency_ms: int
    annotated_path: str | None = None

    def format_elements_text(self, limit: int = 120) -> str:
        """Render a compact Set-of-Mark table for Gemini ID-based grounding."""
        items = list(self.elements_map.values())
        if len(items) > limit:
            prioritized = [el for el in items if el.label != "icon" or el.global_center[1] - self.capture_rect.top > 60]
            chosen = prioritized[:limit] if len(prioritized) >= limit // 2 else items[:limit]
        else:
            chosen = items
        lines: list[str] = []
        for el in chosen:
            desc = (el.ocr_text or el.icon_description or el.label or "").replace("\n", " ").strip()[:64]
            lines.append(
                f"[{el.id}] {el.type} box={el.bbox} center=({el.global_center[0]},{el.global_center[1]}) {desc!r}"
            )
        return "\n".join(lines)


class OmniParserV2:
    """Singleton OmniParser v2 client supporting in-process CUDA/CPU loading or warm sidecar."""

    def __init__(self) -> None:
        self._inproc_engine: Any = None
        self._sidecar_proc: subprocess.Popen[bytes] | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()

    @staticmethod
    def _weights_ready() -> bool:
        has_det = (_WEIGHTS_ROOT / "icon_detect_v3" / "model.pt").is_file() or (
            _WEIGHTS_ROOT / "icon_detect" / "model.pt"
        ).is_file()
        has_cap = (_WEIGHTS_ROOT / "icon_caption" / "model.safetensors").is_file()
        return has_det and has_cap

    @staticmethod
    def _inprocess_ml_available() -> bool:
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("ultralytics") is not None
            and importlib.util.find_spec("transformers") is not None
        )

    def is_ready(self) -> bool:
        if not self._weights_ready():
            return False
        if self._inprocess_ml_available():
            return True
        return _OMNIPARSER_PYTHON.is_file() and _OMNIPARSER_SCRIPT.is_file()

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=45.0)
        return self._http_client

    def _ensure_inprocess_engine(self) -> Any:
        if self._inproc_engine is not None:
            return self._inproc_engine
        if str(_OMNIPARSER_DIR) not in sys.path:
            sys.path.insert(0, str(_OMNIPARSER_DIR))
        from omniparser_server import OmniParserEngine  # type: ignore[import-not-found]

        eng = OmniParserEngine(weights_root=_WEIGHTS_ROOT)
        eng.ensure_loaded()
        self._inproc_engine = eng
        return eng

    async def ensure_warm(self, sidecar_url: str | None = None) -> bool:
        """Ensure OmniParser v2 singleton (in-process or warm HTTP sidecar) is ready in memory."""
        if not self._weights_ready():
            return False
        if self._inprocess_ml_available():
            await asyncio.to_thread(self._ensure_inprocess_engine)
            return True

        url = (sidecar_url or config_manager.settings.omniparser_url).rstrip("/")
        client = self._get_http_client()
        try:
            r = await client.get(f"{url}/health", timeout=0.8)
            if r.status_code == 200:
                return True
        except Exception:
            pass

        parsed_url = urlparse(url)
        host = parsed_url.hostname or "127.0.0.1"
        if host not in {"127.0.0.1", "localhost"}:
            return False
        port = parsed_url.port or 8770

        async with self._lock:
            try:
                r = await client.get(f"{url}/health", timeout=0.8)
                if r.status_code == 200:
                    return True
            except Exception:
                pass

            if not (_OMNIPARSER_PYTHON.is_file() and _OMNIPARSER_SCRIPT.is_file()):
                return False

            if self._sidecar_proc is None or self._sidecar_proc.poll() is not None:
                logger.info("Starting singleton OmniParser v2 sidecar on %s:%s", host, port)
                self._sidecar_proc = subprocess.Popen(
                    [
                        str(_OMNIPARSER_PYTHON),
                        str(_OMNIPARSER_SCRIPT),
                        "--serve",
                        "--host",
                        host,
                        "--port",
                        str(port),
                        "--idle-unload",
                        "0",
                    ],
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

            for _ in range(20):
                await asyncio.sleep(0.25)
                try:
                    r = await client.get(f"{url}/health", timeout=0.8)
                    if r.status_code == 200:
                        return True
                except Exception:
                    pass
        return False

    async def parse_image_bytes(
        self,
        image_bytes: bytes,
        capture_rect: CaptureRect,
        max_captions: int = 14,
        save_annotated_path: Path | None = None,
    ) -> OmniParserResult:
        """Run OmniParser v2 on native CaptureRect image bytes and map every box to global OS coords."""
        t0 = time.perf_counter()
        raw_parsed: dict[str, Any] | None = None
        ann_str = str(save_annotated_path) if save_annotated_path else None

        if self._inprocess_ml_available() and self._weights_ready():
            from PIL import Image

            def _run_inproc() -> dict[str, Any]:
                eng = self._ensure_inprocess_engine()
                img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                return eng.parse_image(
                    img,
                    max_captions=max_captions,
                    output_annotated=ann_str,
                )

            raw_parsed = await asyncio.to_thread(_run_inproc)
        else:
            sidecar_url = config_manager.settings.omniparser_url.rstrip("/")
            warm = await self.ensure_warm(sidecar_url)
            b64_img = base64.b64encode(image_bytes).decode("ascii")
            if warm:
                try:
                    client = self._get_http_client()
                    resp = await client.post(
                        f"{sidecar_url}/parse",
                        json={
                            "image_base64": b64_img,
                            "max_captions": max_captions,
                            "output_annotated": ann_str,
                        },
                    )
                    if resp.status_code == 200:
                        raw_parsed = resp.json()
                except Exception as exc:
                    logger.warning("OmniParser sidecar /parse failed, falling back to CLI: %s", exc)
                    raw_parsed = None

            if raw_parsed is None:
                tmp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                tmp_path = Path(tmp_file.name)
                try:
                    tmp_file.write(image_bytes)
                    tmp_file.close()
                    cmd = [
                        str(_OMNIPARSER_PYTHON),
                        str(_OMNIPARSER_SCRIPT),
                        "--image",
                        str(tmp_path),
                        "--max-captions",
                        str(max_captions),
                    ]
                    if ann_str:
                        cmd.extend(["--output-annotated", ann_str])

                    def _run_cli() -> dict[str, Any]:
                        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=90.0)
                        lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
                        if proc.returncode != 0 or not lines:
                            raise RuntimeError(proc.stderr.strip() or f"OmniParser CLI failed ({proc.returncode})")
                        return json.loads(lines[-1])

                    raw_parsed = await asyncio.to_thread(_run_cli)
                finally:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except Exception:
                        pass

        elements_map: dict[int, OmniElement] = {}
        global_elements: list[dict[str, Any]] = []
        raw_map = raw_parsed.get("elements_map") or {}

        # Prefer elements_map, fallback to elements list
        raw_items = list(raw_map.values()) if isinstance(raw_map, dict) and raw_map else (raw_parsed.get("elements") or [])
        for idx_fallback, item in enumerate(raw_items):
            el_id = int(item.get("id", idx_fallback))
            if "bbox" in item and isinstance(item["bbox"], list) and len(item["bbox"]) == 4:
                local_xyxy = [int(v) for v in item["bbox"]]
            elif "bbox_xyxy" in item and isinstance(item["bbox_xyxy"], list) and len(item["bbox_xyxy"]) == 4:
                local_xyxy = [int(v) for v in item["bbox_xyxy"]]
            else:
                b = item.get("bbox") or {}
                bx, by = int(b.get("left", 0)), int(b.get("top", 0))
                bw, bh = int(b.get("width", 1)), int(b.get("height", 1))
                local_xyxy = [bx, by, bx + bw, by + bh]

            gx, gy, gbbox = local_box_to_global(local_xyxy, capture_rect)
            el = OmniElement(
                id=el_id,
                bbox=local_xyxy,
                global_center=(gx, gy),
                global_bbox=gbbox,
                ocr_text=str(item.get("ocr_text") or (item.get("label") if item.get("type") == "text" else "") or ""),
                icon_description=str(item.get("icon_description") or (item.get("label") if item.get("type") == "icon" else "") or ""),
                label=str(item.get("label") or ""),
                type=str(item.get("type") or "icon"),
                confidence=float(item.get("confidence", 0.5) or 0.5),
            )
            elements_map[el_id] = el
            d = el.to_dict()
            d["bbox_norm_1000"] = item.get("bbox_norm_1000")
            global_elements.append(d)

        return OmniParserResult(
            annotated_image_base64=str(raw_parsed.get("annotated_image_base64") or ""),
            elements_map=elements_map,
            elements=global_elements,
            capture_rect=capture_rect,
            device=str(raw_parsed.get("device") or "unknown"),
            detector_version=str(raw_parsed.get("detector_version") or "icon_detect_v3"),
            latency_ms=int(raw_parsed.get("latency_ms") or int((time.perf_counter() - t0) * 1000)),
            annotated_path=raw_parsed.get("annotated_path"),
        )

    def evict(self, sidecar_url: str | None = None) -> dict[str, Any]:
        """Synchronously evict OmniParser v2 GPU weights to free VRAM (for VRAMThrottle callbacks)."""
        evicted_inproc = False
        evicted_sidecar = False

        eng = self._inproc_engine
        if eng is not None:
            try:
                unload_fn = getattr(eng, "unload", None)
                if callable(unload_fn):
                    unload_fn()
                self._inproc_engine = None
                evicted_inproc = True
            except Exception as exc:
                logger.debug("OmniParser in-process unload failed: %s", exc)
            try:
                import torch  # type: ignore[import-not-found]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        if self._sidecar_proc is not None and self._sidecar_proc.poll() is None:
            url = (sidecar_url or config_manager.settings.omniparser_url).rstrip("/")
            try:
                r = httpx.post(f"{url}/unload", timeout=2.5)
                evicted_sidecar = r.status_code == 200
            except Exception as exc:
                logger.debug("OmniParser sidecar /unload failed: %s", exc)
            if not evicted_sidecar:
                try:
                    self._sidecar_proc.terminate()
                    self._sidecar_proc.wait(timeout=2.0)
                    evicted_sidecar = True
                except Exception:
                    try:
                        self._sidecar_proc.kill()
                        evicted_sidecar = True
                    except Exception:
                        pass
                self._sidecar_proc = None

        return {
            "ok": True,
            "evicted_inproc": evicted_inproc,
            "evicted_sidecar": evicted_sidecar,
        }

    async def unload(self, sidecar_url: str | None = None) -> dict[str, Any]:
        """Async wrapper around evict()."""
        return await asyncio.to_thread(self.evict, sidecar_url)


omniparser_v2 = OmniParserV2()
