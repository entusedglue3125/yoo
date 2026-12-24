#!/usr/bin/env python3
"""Minimal X11 ShapeInput & top-bezel overlay helper for Yoo's Electron notch.

Mirrors Verse's (aurastage.py) X11 setup:
- Uses XFixesSetWindowShapeRegion(..., ShapeInput=2, ...) so clicks outside the
  active notch rectangle(s) pass straight through to underlying apps WITHOUT
  clipping drop shadows or concave shoulders.
- Uses override_redirect=1 + XMoveWindow(x, 0) + XRaiseWindow so the notch sits
  flush at y=0 above GNOME's top panel instead of being pushed down to y=32.
- Supports explicit XSetInputFocus so typing in inputs works cleanly.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import sys
import time

ShapeInput = 2
CWOverrideRedirect = 1 << 9
RevertToPointerRoot = 1
CurrentTime = 0
IsViewable = 2


class XRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_short),
        ("y", ctypes.c_short),
        ("width", ctypes.c_ushort),
        ("height", ctypes.c_ushort),
    ]


class XSetWindowAttributes(ctypes.Structure):
    _fields_ = [
        ("background_pixmap", ctypes.c_ulong),
        ("background_pixel", ctypes.c_ulong),
        ("border_pixmap", ctypes.c_ulong),
        ("border_pixel", ctypes.c_ulong),
        ("bit_gravity", ctypes.c_int),
        ("win_gravity", ctypes.c_int),
        ("backing_store", ctypes.c_int),
        ("backing_planes", ctypes.c_ulong),
        ("backing_pixel", ctypes.c_ulong),
        ("save_under", ctypes.c_int),
        ("event_mask", ctypes.c_long),
        ("do_not_propagate_mask", ctypes.c_long),
        ("override_redirect", ctypes.c_int),
        ("colormap", ctypes.c_ulong),
        ("cursor", ctypes.c_ulong),
    ]


class XWindowAttributes(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("border_width", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("visual", ctypes.c_void_p),
        ("root", ctypes.c_ulong),
        ("c_class", ctypes.c_int),
        ("bit_gravity", ctypes.c_int),
        ("win_gravity", ctypes.c_int),
        ("backing_store", ctypes.c_int),
        ("backing_planes", ctypes.c_ulong),
        ("backing_pixel", ctypes.c_ulong),
        ("save_under", ctypes.c_int),
        ("colormap", ctypes.c_ulong),
        ("map_installed", ctypes.c_int),
        ("map_state", ctypes.c_int),
        ("all_event_masks", ctypes.c_long),
        ("your_event_mask", ctypes.c_long),
        ("do_not_propagate_mask", ctypes.c_long),
        ("override_redirect", ctypes.c_int),
        ("screen", ctypes.c_void_p),
    ]


def load_libs():
    x11_name = ctypes.util.find_library("X11") or "libX11.so.6"
    xfixes_name = ctypes.util.find_library("Xfixes") or "libXfixes.so.3"
    x11 = ctypes.CDLL(x11_name)
    xfixes = ctypes.CDLL(xfixes_name)

    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XFlush.argtypes = [ctypes.c_void_p]
    x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XUnmapWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XMapRaised.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XMoveResizeWindow.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    x11.XChangeWindowAttributes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.POINTER(XSetWindowAttributes),
    ]
    x11.XGetWindowAttributes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(XWindowAttributes),
    ]
    x11.XSetInputFocus.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    x11.XSetErrorHandler.restype = ctypes.c_void_p

    xfixes.XFixesCreateRegion.restype = ctypes.c_ulong
    xfixes.XFixesCreateRegion.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(XRectangle),
        ctypes.c_int,
    ]
    xfixes.XFixesSetWindowShapeRegion.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_ulong,
    ]
    xfixes.XFixesDestroyRegion.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    return x11, xfixes


ERROR_HANDLER_FUNC = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)


def _ignore_x_error(_dpy, _err) -> int:
    return 0


def set_shape_rects(x11, xfixes, disp, xid: int, rects: list[dict]) -> None:
    if not rects:
        region = xfixes.XFixesCreateRegion(disp, None, 0)
    else:
        arr = (XRectangle * len(rects))()
        for i, r in enumerate(rects):
            arr[i].x = int(r["x"])
            arr[i].y = int(r["y"])
            arr[i].width = max(1, int(r["w"]))
            arr[i].height = max(1, int(r["h"]))
        region = xfixes.XFixesCreateRegion(disp, arr, len(rects))
    xfixes.XFixesSetWindowShapeRegion(disp, xid, ShapeInput, 0, 0, region)
    xfixes.XFixesDestroyRegion(disp, region)
    x11.XFlush(disp)


def place_top(x11, disp, xid: int, x: int, y: int, w: int, h: int, override: bool) -> None:
    attrs = XWindowAttributes()
    ok = x11.XGetWindowAttributes(disp, xid, ctypes.byref(attrs))
    was_mapped = bool(ok and attrs.map_state == IsViewable)
    cur_override = bool(ok and attrs.override_redirect)

    if override != cur_override:
        if was_mapped:
            x11.XUnmapWindow(disp, xid)
            x11.XSync(disp, False)
            deadline = time.monotonic() + 0.12
            while time.monotonic() < deadline:
                x11.XGetWindowAttributes(disp, xid, ctypes.byref(attrs))
                if attrs.map_state != IsViewable:
                    break
                time.sleep(0.01)

        sattrs = XSetWindowAttributes()
        sattrs.override_redirect = 1 if override else 0
        x11.XChangeWindowAttributes(disp, xid, CWOverrideRedirect, ctypes.byref(sattrs))
        x11.XSync(disp, False)

    x11.XMoveResizeWindow(disp, xid, int(x), int(y), max(1, int(w)), max(1, int(h)))
    if was_mapped or override != cur_override:
        x11.XMapRaised(disp, xid)
    else:
        x11.XRaiseWindow(disp, xid)
    x11.XFlush(disp)


def main() -> int:
    if len(sys.argv) < 2:
        return 1
    xid = int(sys.argv[1], 0)
    x11, xfixes = load_libs()
    handler = ERROR_HANDLER_FUNC(_ignore_x_error)
    x11.XSetErrorHandler(handler)

    disp = x11.XOpenDisplay(None)
    if not disp:
        return 2

    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            cmd = msg.get("cmd")
            if cmd == "shape":
                set_shape_rects(x11, xfixes, disp, xid, msg.get("rects") or [])
            elif cmd == "place_top":
                place_top(
                    x11,
                    disp,
                    xid,
                    int(msg.get("x", 0)),
                    int(msg.get("y", 0)),
                    int(msg.get("w", 640)),
                    int(msg.get("h", 520)),
                    bool(msg.get("override", True)),
                )
            elif cmd == "raise":
                x11.XRaiseWindow(disp, xid)
                x11.XFlush(disp)
            elif cmd == "focus":
                x11.XSetInputFocus(disp, xid, RevertToPointerRoot, CurrentTime)
                x11.XFlush(disp)
            elif cmd == "quit":
                break
    finally:
        x11.XCloseDisplay(disp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
