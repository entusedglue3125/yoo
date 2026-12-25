"""Unit tests for MiniSkydive runtime reliability, verification, and shell-safety ports."""

from __future__ import annotations

import io
import time

from PIL import Image, ImageDraw

from yoo_brain.engine import check_bash_safety, detect_action_cycle
from yoo_brain.screen import MonitorInfo, ScreenFrame
from yoo_brain.verifier import annotate_pointer_marker, compute_inference_diff


def _make_frame(img: Image.Image, *, fmt: str = "PNG") -> ScreenFrame:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    data = buf.getvalue()
    return ScreenFrame(
        jpeg_bytes=data,
        width=img.width,
        height=img.height,
        scaled_width=img.width,
        scaled_height=img.height,
        monitor=MonitorInfo(0, 0, img.width, img.height, 1.0),
        timestamp_ms=int(time.time() * 1000),
        changed=False,
        mad_score=0.0,
        active_window="Test Window",
    )


def test_masked_diff_ignores_top_bar_notch_and_bottom_hud():
    w, h = 640, 360
    before = Image.new("RGB", (w, h), (40, 40, 40))
    after_hud_only = before.copy()
    draw = ImageDraw.Draw(after_hud_only)
    # Row 0 (top clock/panel strip)
    draw.rectangle((0, 0, w - 1, 8), fill=(255, 255, 255))
    # Top-center notch region: x in [28%, 72%], y in [0, 29]
    draw.rectangle((int(w * 0.30), 0, int(w * 0.70), 25), fill=(255, 200, 50))
    # Bottom floating-bar region: x in [22%, 78%], y in [76%, 100%]
    draw.rectangle((int(w * 0.25), int(h * 0.78), int(w * 0.75), h - 1), fill=(200, 220, 255))

    diff_hud = compute_inference_diff(
        _make_frame(before),
        {"active_window": "Test Window", "elements": []},
        _make_frame(after_hud_only),
        {"active_window": "Test Window", "elements": []},
    )
    assert diff_hud["mad_score"] == 0.0
    assert diff_hud["pixel_changed"] is False

    # Real change in center of screen must produce mad_score > 0
    after_center = before.copy()
    ImageDraw.Draw(after_center).rectangle((220, 120, 420, 240), fill=(240, 240, 240))
    diff_real = compute_inference_diff(
        _make_frame(before),
        {"active_window": "Test Window", "elements": []},
        _make_frame(after_center),
        {"active_window": "Test Window", "elements": []},
    )
    assert diff_real["mad_score"] > 0.0
    assert diff_real["pixel_changed"] is True


def test_annotate_pointer_marker_draws_red_crosshair_on_copy():
    for fmt in ("JPEG", "PNG"):
        src_img = Image.new("RGB", (320, 200), (30, 30, 30))
        buf = io.BytesIO()
        src_img.save(buf, format=fmt)
        original_bytes = buf.getvalue()

        annotated_bytes = annotate_pointer_marker(original_bytes, 0.5, 0.5)
        assert isinstance(annotated_bytes, bytes)
        assert len(annotated_bytes) > 0
        assert annotated_bytes != original_bytes

        with Image.open(io.BytesIO(annotated_bytes)) as out_im:
            assert out_im.format == fmt
            r, g, b = out_im.convert("RGB").getpixel((160, 100))
            assert r > 180 and g < 80 and b < 80

        # Original bytes remain untouched
        with Image.open(io.BytesIO(original_bytes)) as orig_im:
            r0, g0, b0 = orig_im.convert("RGB").getpixel((160, 100))
            assert max(r0, g0, b0) < 60


def test_detect_action_cycle():
    # 1-step cycle
    assert detect_action_cycle(["click:save", "click:save"]) == 1
    assert detect_action_cycle(["open:a", "click:x", "click:x"]) == 1
    # 2-step cycle
    assert detect_action_cycle(["click:a", "click:b", "click:a", "click:b"]) == 2
    assert detect_action_cycle(["open:init", "click:a", "click:b", "click:a", "click:b"]) == 2
    # 3-step cycle
    assert detect_action_cycle(["a", "b", "c", "a", "b", "c"]) == 3
    # Non-repeating sequences
    assert detect_action_cycle([]) is None
    assert detect_action_cycle(["click:a"]) is None
    assert detect_action_cycle(["click:a", "click:b", "click:c", "click:d"]) is None
    # Normalized whitespace/case matching
    assert detect_action_cycle(["Click:  A", "click: a"]) == 1


def test_check_bash_safety():
    dangerous = [
        "rm -rf /",
        "rm -rf /*",
        "rm -rf ~",
        "rm -rf $HOME",
        "mkfs.ext4 /dev/sda1",
        "dd if=/dev/zero of=/dev/sda bs=4M",
        "shutdown -h now",
        "reboot",
        "poweroff",
        "halt",
        ":(){ :|:& };:",
        "chmod -R 777 /",
    ]
    for cmd in dangerous:
        safe, reason = check_bash_safety(cmd)
        assert safe is False, f"Expected blocked for: {cmd}"
        assert reason

    safe_cmds = [
        "ls -la",
        "echo hello world",
        "python3 --version",
        "rm -rf ./tmp_build",
        "chmod 644 README.md",
        "cat /etc/hostname",
    ]
    for cmd in safe_cmds:
        safe, reason = check_bash_safety(cmd)
        assert safe is True, f"Expected allowed for: {cmd} (reason={reason})"
        assert reason == ""
