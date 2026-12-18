"""Download and verify Microsoft OmniParser v2 weights into ~/.yoo/models/omniparser-v2."""

from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

WEIGHTS_ROOT = Path.home() / ".yoo" / "models" / "omniparser-v2"

OMNIPARSER_FILES = [
    "icon_detect_v3/model.pt",
    "icon_detect_v3/LICENSE",
    "icon_detect/model.pt",
    "icon_detect/model.yaml",
    "icon_detect/train_args.yaml",
    "icon_caption/config.json",
    "icon_caption/generation_config.json",
    "icon_caption/model.safetensors",
]

FLORENCE_PROCESSOR_FILES = [
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "configuration_florence2.py",
    "modeling_florence2.py",
    "processing_florence2.py",
]


def ensure_weights(target_dir: Path = WEIGHTS_ROOT) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel in OMNIPARSER_FILES:
        dest = target_dir / rel
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"[ok] {rel} ({dest.stat().st_size / 1e6:.2f} MB)")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[dl] microsoft/OmniParser-v2.0 :: {rel}")
        cached = hf_hub_download(
            repo_id="microsoft/OmniParser-v2.0",
            filename=rel,
            local_dir=str(target_dir),
        )
        print(f"     -> {cached}")

    caption_dir = target_dir / "icon_caption"
    for fname in FLORENCE_PROCESSOR_FILES:
        dest = caption_dir / fname
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        print(f"[dl] microsoft/Florence-2-base :: {fname}")
        try:
            cached = hf_hub_download(repo_id="microsoft/Florence-2-base", filename=fname)
            shutil.copy2(cached, dest)
        except EntryNotFoundError:
            print(f"[skip] {fname} not present in microsoft/Florence-2-base")

    # Ensure config.json points to local modeling files if needed
    print(f"OmniParser v2 weights ready at: {target_dir}")
    return target_dir


if __name__ == "__main__":
    ensure_weights()
