"""Local OmniParser v2 sidecar & CLI: Set-of-Mark UI detection + Florence-2 icon captioning."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

WEIGHTS_ROOT = Path.home() / ".yoo" / "models" / "omniparser-v2"


class ParseReq(BaseModel):
    image_path: str | None = None
    image_base64: str | None = None
    max_captions: int = 14
    box_threshold: float = 0.05
    iou_threshold: float = 0.15
    output_annotated: str | None = None


def select_device(min_free_mb: int = 1800) -> tuple[str, torch.dtype]:
    """Select CUDA FP16 if sufficient free VRAM is available, otherwise CPU FP32."""
    if torch.cuda.is_available():
        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info()
            if free_bytes >= min_free_mb * 1024 * 1024:
                return "cuda", torch.float16
        except Exception:
            pass
    return "cpu", torch.float32


def _iou(box1: list[int], box2: list[int]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    a1 = max(1, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    a2 = max(1, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    return inter / float(a1 + a2 - inter)


def _is_inside(inner: list[int], outer: list[int]) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


class OmniParserEngine:
    """VRAM-guarded OmniParser v2 (icon_detect_v3 YOLOv9-E + RapidOCR + Florence-2 icon_caption)."""

    def __init__(self, weights_root: Path = WEIGHTS_ROOT) -> None:
        self.weights_root = weights_root
        self.device: str = "cpu"
        self.dtype: torch.dtype = torch.float32
        self.detector_version: str = "unloaded"
        self._lock = threading.Lock()
        self._yolo: Any = None
        self._ocr: Any = None
        self._caption_model: Any = None
        self._caption_processor: Any = None

    def ensure_loaded(self) -> None:
        with self._lock:
            self._ensure_loaded_unlocked()

    def _ensure_loaded_unlocked(self) -> None:
        if self._yolo is None:
            self.device, self.dtype = select_device()
            v3_pt = self.weights_root / "icon_detect_v3" / "model.pt"
            v2_pt = self.weights_root / "icon_detect" / "model.pt"
            if v3_pt.is_file() and v3_pt.stat().st_size > 0:
                repo_util_dir = Path(__file__).resolve().parents[2] / "vendor" / "OmniParser"
                if str(repo_util_dir) not in sys.path:
                    sys.path.insert(0, str(repo_util_dir))
                from util.yolov9 import YOLOv9Detector  # type: ignore[import-not-found]

                self.detector_version = "icon_detect_v3"
                self._yolo = YOLOv9Detector(str(v3_pt), device=self.device)
            elif v2_pt.is_file() and v2_pt.stat().st_size > 0:
                from ultralytics import YOLO

                self.detector_version = "icon_detect"
                self._yolo = YOLO(str(v2_pt))
            else:
                raise FileNotFoundError(f"OmniParser icon_detect weights missing in {self.weights_root}")

        if self._ocr is None:
            from rapidocr_onnxruntime import RapidOCR

            self._ocr = RapidOCR(use_cls=False, det_limit_side_len=640)

        if self._caption_model is None:
            caption_dir = self.weights_root / "icon_caption"
            if not (caption_dir / "model.safetensors").is_file():
                raise FileNotFoundError(f"OmniParser icon_caption weights missing at {caption_dir}")
            from transformers import AutoModelForCausalLM, AutoProcessor

            proc_src = str(caption_dir) if (caption_dir / "preprocessor_config.json").is_file() else "microsoft/Florence-2-base"
            self._caption_processor = AutoProcessor.from_pretrained(proc_src, trust_remote_code=True)
            self._caption_model = AutoModelForCausalLM.from_pretrained(
                str(caption_dir),
                torch_dtype=self.dtype,
                trust_remote_code=True,
                attn_implementation="eager",
            ).to(self.device)
            self._caption_model.eval()

    def unload(self) -> dict[str, Any]:
        """Unload GPU models and reclaim CUDA VRAM for other local models (e.g., Ollama)."""
        with self._lock:
            self._yolo = None
            self._caption_model = None
            self._caption_processor = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {"ok": True, "unloaded": True}

    def parse_image(
        self,
        image_input: Image.Image | str | Path,
        max_captions: int = 20,
        box_threshold: float = 0.05,
        iou_threshold: float = 0.15,
        output_annotated: str | Path | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_unlocked()
            return self._parse_image_unlocked(
                image_input,
                max_captions=max_captions,
                box_threshold=box_threshold,
                iou_threshold=iou_threshold,
                output_annotated=output_annotated,
                t0=t0,
            )

    def _parse_image_unlocked(
        self,
        image_input: Image.Image | str | Path,
        *,
        max_captions: int = 20,
        box_threshold: float = 0.05,
        iou_threshold: float = 0.15,
        output_annotated: str | Path | None = None,
        t0: float,
    ) -> dict[str, Any]:

        if isinstance(image_input, (str, Path)):
            pil_img = Image.open(image_input).convert("RGB")
        else:
            pil_img = image_input.convert("RGB")

        w, h = pil_img.size

        # 1 + 2. Run RapidOCR (CPU) concurrently with icon_detect_v3/v2 (CUDA)
        ocr_items: list[dict[str, Any]] = []
        max_ocr_w = 896
        if w > max_ocr_w:
            ocr_scale = w / float(max_ocr_w)
            ocr_w = max_ocr_w
            ocr_h = max(1, int(round(h / ocr_scale)))
            ocr_np = np.array(pil_img.resize((ocr_w, ocr_h), Image.Resampling.BILINEAR))
            scale_y = h / float(ocr_h)
            scale_x = w / float(ocr_w)
        else:
            ocr_np = np.array(pil_img)
            scale_x = 1.0
            scale_y = 1.0

        def _predict_icons():
            if self.detector_version == "icon_detect_v3":
                return self._yolo.predict(
                    source=pil_img,
                    conf=box_threshold,
                    iou=iou_threshold,
                    imgsz=960,
                )
            return self._yolo.predict(
                source=pil_img,
                conf=box_threshold,
                iou=iou_threshold,
                imgsz=960,
                device=self.device,
                verbose=False,
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            ocr_future = pool.submit(self._ocr, ocr_np)
            yolo_res = _predict_icons()
            ocr_res, _ = ocr_future.result()

        if ocr_res:
            for item in ocr_res:
                pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
                if not text:
                    continue
                xs = [int(round(p[0] * scale_x)) for p in pts]
                ys = [int(round(p[1] * scale_y)) for p in pts]
                x1, y1, x2, y2 = max(0, min(xs)), max(0, min(ys)), min(w, max(xs)), min(h, max(ys))
                if x2 > x1 and y2 > y1:
                    ocr_items.append(
                        {
                            "xyxy": [x1, y1, x2, y2],
                            "text": text,
                            "conf": conf,
                        }
                    )

        raw_boxes: list[tuple[list[int], float]] = []
        if yolo_res and yolo_res[0].boxes is not None and len(yolo_res[0].boxes.xyxy) > 0:
            boxes_xyxy = yolo_res[0].boxes.xyxy.cpu().numpy()
            confs = yolo_res[0].boxes.conf.cpu().numpy()
            for b, c in zip(boxes_xyxy, confs):
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 - x1 >= 6 and y2 - y1 >= 6:
                    raw_boxes.append(([x1, y1, x2, y2], float(c)))

        # 3. Merge OCR + icon boxes (deduplicate overlapping boxes)
        elements: list[dict[str, Any]] = []
        used_ocr: set[int] = set()
        icon_candidates: list[tuple[list[int], float]] = []

        for ybox, yconf in raw_boxes:
            matched_texts: list[str] = []
            for oidx, oitem in enumerate(ocr_items):
                obox = oitem["xyxy"]
                if _iou(ybox, obox) > 0.55 or _is_inside(obox, ybox):
                    matched_texts.append(oitem["text"])
                    used_ocr.add(oidx)
            if matched_texts:
                elements.append(
                    {
                        "type": "text",
                        "xyxy": ybox,
                        "label": " ".join(matched_texts),
                        "interactivity": True,
                        "confidence": round(yconf, 3),
                    }
                )
            else:
                # Filter duplicate icon boxes
                if not any(_iou(ybox, prev[0]) > 0.7 for prev in icon_candidates):
                    icon_candidates.append((ybox, yconf))

        # Add remaining OCR items not covered by YOLO boxes
        for oidx, oitem in enumerate(ocr_items):
            if oidx not in used_ocr:
                elements.append(
                    {
                        "type": "text",
                        "xyxy": oitem["xyxy"],
                        "label": oitem["text"],
                        "interactivity": True,
                        "confidence": round(oitem["conf"], 3),
                    }
                )

        # 4. Batch caption top `max_captions` icons with Florence-2
        icon_candidates.sort(key=lambda item: item[1], reverse=True)
        to_caption = icon_candidates[: max(0, max_captions)]
        rest_icons = icon_candidates[max(0, max_captions) :]

        captions: list[str] = []
        if to_caption:
            crops: list[Image.Image] = []
            for ybox, _ in to_caption:
                crop = pil_img.crop((ybox[0], ybox[1], ybox[2], ybox[3])).resize((64, 64), Image.Resampling.BILINEAR)
                crops.append(crop)

            batch_size = 16
            with torch.inference_mode():
                for start in range(0, len(crops), batch_size):
                    batch = crops[start : start + batch_size]
                    inputs = self._caption_processor(
                        images=batch,
                        text=["<CAPTION>"] * len(batch),
                        return_tensors="pt",
                        do_resize=False,
                    )
                    inputs = {
                        k: (v.to(device=self.device, dtype=self.dtype) if v.is_floating_point() else v.to(device=self.device))
                        for k, v in inputs.items()
                    }
                    gen_ids = self._caption_model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=20,
                        num_beams=1,
                        early_stopping=False,
                        do_sample=False,
                    )
                    decoded = self._caption_processor.batch_decode(gen_ids, skip_special_tokens=True)
                    captions.extend([d.strip() or "ui icon" for d in decoded])

        for (ybox, yconf), cap in zip(to_caption, captions):
            elements.append(
                {
                    "type": "icon",
                    "xyxy": ybox,
                    "label": cap,
                    "ocr_text": "",
                    "icon_description": cap,
                    "interactivity": True,
                    "confidence": round(yconf, 3),
                }
            )
        for ybox, yconf in rest_icons:
            elements.append(
                {
                    "type": "icon",
                    "xyxy": ybox,
                    "label": "icon",
                    "ocr_text": "",
                    "icon_description": "icon",
                    "interactivity": True,
                    "confidence": round(yconf, 3),
                }
            )

        # Sort top-to-bottom, left-to-right and assign 0-based Set-of-Mark IDs ([0], [1], [2], ...)
        elements.sort(key=lambda el: (el["xyxy"][1] // 24, el["xyxy"][0]))
        formatted: list[dict[str, Any]] = []
        elements_map: dict[str, dict[str, Any]] = {}
        annotated = pil_img.copy()
        draw = ImageDraw.Draw(annotated)
        font = ImageFont.load_default()

        for idx, el in enumerate(elements, start=0):
            x1, y1, x2, y2 = el["xyxy"]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            color = (16, 185, 129) if el["type"] == "icon" else (56, 189, 248)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            tag = f"[{idx}]"
            tag_w = 8 + len(tag) * 6
            tag_y = max(0, y1 - 14)
            draw.rectangle([x1, tag_y, x1 + tag_w, tag_y + 14], fill=color)
            draw.text((x1 + 3, tag_y + 1), tag, fill=(0, 0, 0), font=font)

            ocr_text = el.get("ocr_text") if el["type"] == "icon" else el["label"]
            icon_desc = el.get("icon_description", "")

            formatted.append(
                {
                    "id": idx,
                    "type": el["type"],
                    "label": el["label"],
                    "ocr_text": ocr_text,
                    "icon_description": icon_desc,
                    "interactivity": el["interactivity"],
                    "confidence": el["confidence"],
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "bbox": {
                        "left": x1,
                        "top": y1,
                        "width": max(1, x2 - x1),
                        "height": max(1, y2 - y1),
                    },
                    "bbox_norm_1000": [
                        int(round(y1 / h * 1000)),
                        int(round(x1 / w * 1000)),
                        int(round(y2 / h * 1000)),
                        int(round(x2 / w * 1000)),
                    ],
                    "center": {"x": cx, "y": cy},
                }
            )
            elements_map[str(idx)] = {
                "id": idx,
                "bbox": [x1, y1, x2, y2],
                "ocr_text": ocr_text,
                "icon_description": icon_desc,
                "label": el["label"],
                "type": el["type"],
                "confidence": el["confidence"],
                "center": {"x": cx, "y": cy},
            }

        annotated_path_str: str | None = None
        if output_annotated:
            out_p = Path(output_annotated)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            annotated.save(out_p, format="JPEG", quality=84)
            annotated_path_str = str(out_p)

        buf = io.BytesIO()
        annotated.save(buf, format="JPEG", quality=78)
        ann_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        vram_alloc_mb = 0.0
        vram_res_mb = 0.0
        if torch.cuda.is_available() and self.device == "cuda":
            vram_alloc_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            vram_res_mb = round(torch.cuda.memory_reserved() / (1024 * 1024), 1)
            torch.cuda.empty_cache()

        return {
            "ok": True,
            "width": w,
            "height": h,
            "device": self.device,
            "detector_version": self.detector_version,
            "vram_allocated_mb": vram_alloc_mb,
            "vram_reserved_mb": vram_res_mb,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "element_count": len(formatted),
            "elements": formatted,
            "elements_map": elements_map,
            "annotated_path": annotated_path_str,
            "annotated_image_base64": ann_b64,
        }


engine = OmniParserEngine()


def build_fastapi_app(idle_unload_sec: int = 0):
    from fastapi import FastAPI

    api = FastAPI(title="Yo OmniParser v2 Sidecar", version="0.1.0")
    last_used = [time.monotonic()]

    if idle_unload_sec > 0:
        def _idle_reaper() -> None:
            while True:
                time.sleep(15.0)
                if engine._caption_model is not None and (time.monotonic() - last_used[0]) >= idle_unload_sec:
                    engine.unload()

        threading.Thread(target=_idle_reaper, name="omniparser-idle-reaper", daemon=True).start()

    @api.get("/health")
    def health() -> dict[str, Any]:
        dev, _ = select_device()
        return {
            "ok": True,
            "recommended_device": dev,
            "detector_version": engine.detector_version,
            "loaded": engine._caption_model is not None,
            "weights_ready": (
                (WEIGHTS_ROOT / "icon_detect_v3" / "model.pt").is_file()
                or (WEIGHTS_ROOT / "icon_detect" / "model.pt").is_file()
            )
            and (WEIGHTS_ROOT / "icon_caption" / "model.safetensors").is_file(),
        }

    @api.post("/parse")
    def parse(req: ParseReq) -> dict[str, Any]:
        last_used[0] = time.monotonic()
        if req.image_base64:
            raw = base64.b64decode(req.image_base64)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            res = engine.parse_image(
                img,
                max_captions=req.max_captions,
                box_threshold=req.box_threshold,
                iou_threshold=req.iou_threshold,
                output_annotated=req.output_annotated,
            )
            last_used[0] = time.monotonic()
            return res
        if req.image_path:
            res = engine.parse_image(
                req.image_path,
                max_captions=req.max_captions,
                box_threshold=req.box_threshold,
                iou_threshold=req.iou_threshold,
                output_annotated=req.output_annotated,
            )
            last_used[0] = time.monotonic()
            return res
        return {"ok": False, "error": "Provide image_path or image_base64."}

    @api.post("/unload")
    def unload() -> dict[str, Any]:
        return engine.unload()

    return api


def main() -> None:
    parser = argparse.ArgumentParser(description="Yo OmniParser v2 sidecar & CLI")
    parser.add_argument("--serve", action="store_true", help="Run FastAPI HTTP sidecar.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--idle-unload", type=int, default=0, help="Seconds idle before unloading CUDA weights (0=singleton).")
    parser.add_argument("--image", help="Image path to parse once and output JSON.")
    parser.add_argument("--output-annotated", help="Optional output JPEG path for Set-of-Mark image.")
    parser.add_argument("--max-captions", type=int, default=14)
    args = parser.parse_args()

    if args.serve:
        import uvicorn

        uvicorn.run(build_fastapi_app(idle_unload_sec=args.idle_unload), host=args.host, port=args.port, log_level="warning")
        return

    if args.image:
        res = engine.parse_image(
            args.image,
            max_captions=args.max_captions,
            output_annotated=args.output_annotated,
        )
        print(json.dumps(res))
        return

    parser.print_help(sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
