const { app, BrowserWindow, globalShortcut, ipcMain, screen, shell } = require("electron");
const { spawn } = require("child_process");
const path = require("path");

const BRAIN_URL = process.env.YOO_AGENT_URL || "http://127.0.0.1:8765";
const DEV_URL = process.env.VITE_DEV_SERVER_URL || "http://localhost:5173";
const IS_LINUX_X11 = process.platform === "linux" && !process.env.WAYLAND_DISPLAY && Boolean(process.env.DISPLAY);

/**
 * Fixed transparent overlay canvas size — matches Verse's zero-resize-jitter pattern.
 * Big enough for the expanded notch (544x472) + concave shoulders (16px each side) + soft shadow.
 * On Linux X11, x11_shape_helper.py applies kernel-level ShapeInput rects (never clips shadows!)
 * and sets override_redirect=1 so the notch sits flush at y=0 above GNOME's top bar.
 */
const CANVAS_WIDTH = 640;
const CANVAS_HEIGHT = 520;
const DEFAULT_HIT_RECT = {
  x: Math.round((CANVAS_WIDTH - 276) / 2),
  y: 0,
  w: 276,
  h: 44,
};

let notchWindow = null;
let reticleWindows = [];
let hitRects = [DEFAULT_HIT_RECT];
let hoverPollTimer = null;
let lastPointerInside = false;
let x11Helper = null;
let notchOrigin = { x: 0, y: 0 };
let notchScale = 1;
const shortcutStatus = {};

function isNotchSender(event) {
  return Boolean(
    notchWindow &&
      !notchWindow.isDestroyed() &&
      event &&
      event.sender === notchWindow.webContents,
  );
}

function isAllowedAppUrl(targetUrl) {
  if (typeof targetUrl !== "string" || !targetUrl) return false;
  if (targetUrl.startsWith("file://")) {
    const distDir = path.join(__dirname, "../dist");
    try {
      const parsed = new URL(targetUrl);
      return decodeURIComponent(parsed.pathname).startsWith(distDir);
    } catch {
      return false;
    }
  }
  if (process.env.YOO_PRODUCTION !== "1" && !app.isPackaged) {
    try {
      return new URL(targetUrl).origin === new URL(DEV_URL).origin;
    } catch {
      return false;
    }
  }
  return false;
}

function openExternalIfHttp(url) {
  if (typeof url === "string" && (url.startsWith("https://") || url.startsWith("http://"))) {
    void shell.openExternal(url);
    return true;
  }
  return false;
}

function hardenWindowNavigation(win) {
  if (!win || win.isDestroyed()) return;
  win.webContents.on("will-navigate", (event, url) => {
    if (isAllowedAppUrl(url)) return;
    event.preventDefault();
    openExternalIfHttp(url);
  });
  win.webContents.setWindowOpenHandler(({ url }) => {
    openExternalIfHttp(url);
    return { action: "deny" };
  });
}

app.setName("Yoo");
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (notchWindow && !notchWindow.isDestroyed()) {
      notchWindow.show();
      sendX11({ cmd: "raise" });
      sendX11({ cmd: "focus" });
      notchWindow.focus();
      notchWindow.webContents.send("yoo:toggle-drawer");
    }
  });
}

function sendX11(msg) {
  if (!x11Helper || x11Helper.killed || !x11Helper.stdin.writable) return;
  try {
    x11Helper.stdin.write(`${JSON.stringify(msg)}\n`);
  } catch {
    // Ignore closed pipe
  }
}

function stopX11Helper() {
  if (!x11Helper) return;
  try {
    sendX11({ cmd: "quit" });
    x11Helper.kill();
  } catch {
    // Ignore
  }
  x11Helper = null;
}

function applyX11ShapeRects() {
  if (!IS_LINUX_X11 || !x11Helper) return;
  const s = notchScale || 1;
  const scaled = hitRects.map((r) => ({
    x: Math.max(0, Math.round(r.x * s)),
    y: Math.max(0, Math.round(r.y * s)),
    w: Math.max(1, Math.round(r.w * s)),
    h: Math.max(1, Math.round(r.h * s)),
  }));
  sendX11({ cmd: "shape", rects: scaled });
}

function placeNotchX11() {
  if (!IS_LINUX_X11 || !x11Helper) return;
  const s = notchScale || 1;
  // Convert DIP origin and canvas dimensions to physical X11 pixels consistently.
  sendX11({
    cmd: "place_top",
    x: Math.round(notchOrigin.x * s),
    y: Math.round(notchOrigin.y * s),
    w: Math.round(CANVAS_WIDTH * s),
    h: Math.round(CANVAS_HEIGHT * s),
    override: true,
  });
}

function initX11Helper(win) {
  stopX11Helper();
  if (!IS_LINUX_X11 || !win || win.isDestroyed()) return;
  const handle = win.getNativeWindowHandle();
  if (!handle || handle.length < 4) return;
  const xid = handle.readUInt32LE(0);
  if (!xid) return;

  const helperPath = path.join(__dirname, "x11_shape_helper.py");
  x11Helper = spawn("python3", [helperPath, String(xid)], {
    stdio: ["pipe", "ignore", "ignore"],
  });
  x11Helper.on("exit", () => {
    x11Helper = null;
  });

  // Immediately pin flush at top-bezel y=0 above GNOME panel + apply tight ShapeInput mask
  placeNotchX11();
  applyX11ShapeRects();
}

function loadAppUrl(win, query = "") {
  const suffix = query ? `?${query}` : "";
  if (process.env.YOO_PRODUCTION === "1" || app.isPackaged) {
    win.loadFile(path.join(__dirname, "../dist/index.html"), query ? { search: query } : undefined);
    return;
  }
  win.loadURL(`${DEV_URL}${suffix}`).catch(() => {
    win.loadFile(path.join(__dirname, "../dist/index.html"), query ? { search: query } : undefined);
  });
}

function positionNotchWindowTopCenter() {
  if (!notchWindow || notchWindow.isDestroyed()) return;
  const primary = screen.getPrimaryDisplay();
  const bounds = primary.bounds;
  notchScale = Number(primary.scaleFactor || 1);
  notchOrigin = {
    x: Math.round(bounds.x + (bounds.width - CANVAS_WIDTH) / 2),
    y: bounds.y,
  };
  if (IS_LINUX_X11 && x11Helper) {
    placeNotchX11();
    applyX11ShapeRects();
  } else {
    notchWindow.setBounds({
      x: notchOrigin.x,
      y: notchOrigin.y,
      width: CANVAS_WIDTH,
      height: CANVAS_HEIGHT,
    });
  }
}

function stopHoverPolling() {
  if (hoverPollTimer) {
    clearInterval(hoverPollTimer);
    hoverPollTimer = null;
  }
}

function startHoverPolling() {
  stopHoverPolling();
  hoverPollTimer = setInterval(() => {
    if (!notchWindow || notchWindow.isDestroyed() || !notchWindow.isVisible()) return;
    let cursor;
    try {
      cursor = screen.getCursorScreenPoint();
    } catch {
      return;
    }
    // Electron screen.getCursorScreenPoint(), notchOrigin, and getBounds() are DIP;
    // hitRects reported by the renderer are CSS/DIP pixels relative to the notch window.
    const origin = IS_LINUX_X11 ? notchOrigin : notchWindow.getBounds();
    const relX = cursor.x - origin.x;
    const relY = cursor.y - origin.y;

    const inside = hitRects.some((r) => {
      const topY = r.y <= 4 ? -4 : r.y; // Fitts's law: top bezel edge always hits
      return relX >= r.x && relX <= r.x + r.w && relY >= topY && relY <= r.y + r.h;
    });

    if (inside !== lastPointerInside) {
      lastPointerInside = inside;
      if (!IS_LINUX_X11) {
        try {
          notchWindow.setIgnoreMouseEvents(!inside);
        } catch {
          // Ignore platform edge errors
        }
      }
      notchWindow.webContents.send("yoo:native-hover", inside);
    }
  }, 24);
}

function syncReticleWindows() {
  for (const win of reticleWindows) {
    if (win && !win.isDestroyed()) {
      win.close();
    }
  }
  reticleWindows = [];

  const displays = screen.getAllDisplays();
  for (const d of displays) {
    const b = d.bounds;
    const scale = Number(d.scaleFactor || 1);
    const rw = new BrowserWindow({
      x: b.x,
      y: b.y,
      width: b.width,
      height: b.height,
      frame: false,
      transparent: true,
      alwaysOnTop: true,
      skipTaskbar: true,
      focusable: false,
      resizable: false,
      hasShadow: false,
      backgroundColor: "#00000000",
      webPreferences: {
        preload: path.join(__dirname, "preload.cjs"),
        contextIsolation: true,
        nodeIntegration: false,
      },
    });
    rw.setAlwaysOnTop(true, "screen-saver");
    rw.setIgnoreMouseEvents(true);
    hardenWindowNavigation(rw);
    const query = `view=reticle&originX=${encodeURIComponent(b.x)}&originY=${encodeURIComponent(b.y)}&scale=${encodeURIComponent(scale)}`;
    loadAppUrl(rw, query);
    rw.on("closed", () => {
      reticleWindows = reticleWindows.filter((w) => w !== rw);
    });
    reticleWindows.push(rw);
  }
}

function createWindows() {
  const primary = screen.getPrimaryDisplay();
  const bounds = primary.bounds;
  notchScale = Number(primary.scaleFactor || 1);
  notchOrigin = {
    x: Math.round(bounds.x + (bounds.width - CANVAS_WIDTH) / 2),
    y: bounds.y,
  };

  // 1. Per-display click-through targeting reticle overlays
  syncReticleWindows();

  // 2. Fixed-canvas top-center Dynamic Notch window (zero resize flicker on X11)
  notchWindow = new BrowserWindow({
    x: notchOrigin.x,
    y: notchOrigin.y,
    width: CANVAS_WIDTH,
    height: CANVAS_HEIGHT,
    minWidth: CANVAS_WIDTH,
    minHeight: CANVAS_HEIGHT,
    maxWidth: CANVAS_WIDTH,
    maxHeight: CANVAS_HEIGHT,
    icon: path.join(__dirname, "../assets/yoo-icon.png"),
    frame: false,
    transparent: true,
    alwaysOnTop: true,
    skipTaskbar: true,
    focusable: true,
    resizable: false,
    hasShadow: false,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  notchWindow.setAlwaysOnTop(true, "screen-saver");
  hardenWindowNavigation(notchWindow);
  if (!IS_LINUX_X11) {
    notchWindow.setIgnoreMouseEvents(true);
  }
  lastPointerInside = false;

  notchWindow.once("ready-to-show", () => {
    if (!x11Helper) {
      initX11Helper(notchWindow);
    } else {
      placeNotchX11();
      applyX11ShapeRects();
    }
  });
  notchWindow.webContents.once("did-finish-load", () => {
    if (!x11Helper) initX11Helper(notchWindow);
    else {
      sendX11({ cmd: "raise" });
      applyX11ShapeRects();
    }
    if (notchWindow && !notchWindow.isDestroyed()) {
      notchWindow.webContents.send("yoo:shortcut-status", { ...shortcutStatus });
    }
  });

  loadAppUrl(notchWindow);
  initX11Helper(notchWindow);
  startHoverPolling();

  notchWindow.on("closed", () => {
    stopHoverPolling();
    stopX11Helper();
    notchWindow = null;
    for (const rw of [...reticleWindows]) {
      if (rw && !rw.isDestroyed()) {
        rw.close();
      }
    }
    reticleWindows = [];
  });
}

async function triggerKillSwitch() {
  try {
    await fetch(`${BRAIN_URL}/api/kill-switch`, { method: "POST" });
  } catch {
    // Ignore if brain offline
  }
  if (notchWindow && !notchWindow.isDestroyed()) {
    notchWindow.webContents.send("yoo:kill-switch");
  }
}

app.whenReady().then(() => {
  createWindows();
  const handleDisplaysChanged = () => {
    syncReticleWindows();
    positionNotchWindowTopCenter();
  };
  screen.on("display-added", handleDisplaysChanged);
  screen.on("display-removed", handleDisplaysChanged);
  screen.on("display-metrics-changed", handleDisplaysChanged);

  for (const accel of ["Alt+Space", "CommandOrControl+Shift+Space"]) {
    const ok = globalShortcut.register(accel, () => {
      if (notchWindow && !notchWindow.isDestroyed()) {
        notchWindow.show();
        sendX11({ cmd: "raise" });
        sendX11({ cmd: "focus" });
        notchWindow.focus();
        notchWindow.webContents.send("yoo:toggle-drawer");
      }
    });
    shortcutStatus[accel] = ok;
    if (!ok) {
      console.warn(`[yoo] Failed to register global shortcut: ${accel}`);
    }
  }

  const killAccel = "CommandOrControl+Shift+Escape";
  const killOk = globalShortcut.register(killAccel, () => {
    void triggerKillSwitch();
  });
  shortcutStatus[killAccel] = killOk;
  if (!killOk) {
    console.warn(`[yoo] Failed to register global shortcut: ${killAccel}`);
  }

  ipcMain.handle("yoo:get-shortcut-status", (event) => {
    if (!isNotchSender(event)) return {};
    return { ...shortcutStatus };
  });

  ipcMain.on("yoo:set-hit-rects", (event, rects) => {
    if (!isNotchSender(event)) return;
    if (!Array.isArray(rects) || rects.length === 0) {
      hitRects = [DEFAULT_HIT_RECT];
    } else {
      hitRects = rects
        .filter(
          (r) =>
            r &&
            Number.isFinite(Number(r.x)) &&
            Number.isFinite(Number(r.y)) &&
            Number.isFinite(Number(r.w)) &&
            Number.isFinite(Number(r.h)) &&
            Number(r.w) > 0 &&
            Number(r.h) > 0,
        )
        .map((r) => ({
          x: Number(r.x),
          y: Number(r.y),
          w: Number(r.w),
          h: Number(r.h),
        }));
      if (hitRects.length === 0) {
        hitRects = [DEFAULT_HIT_RECT];
      }
    }
    applyX11ShapeRects();
  });

  ipcMain.on("yoo:focus-window", (event) => {
    if (!isNotchSender(event)) return;
    if (!notchWindow || notchWindow.isDestroyed()) return;
    notchWindow.show();
    if (IS_LINUX_X11) {
      sendX11({ cmd: "raise" });
      sendX11({ cmd: "focus" });
    } else if (lastPointerInside) {
      try {
        notchWindow.setIgnoreMouseEvents(false);
      } catch {
        // Ignore platform edge errors
      }
    }
    notchWindow.focus();
  });

  ipcMain.on("yoo:set-ignore-mouse", (event, ignore) => {
    if (!isNotchSender(event)) return;
    if (!IS_LINUX_X11 && notchWindow && !notchWindow.isDestroyed()) {
      try {
        notchWindow.setIgnoreMouseEvents(Boolean(ignore));
      } catch {
        // Ignore
      }
    }
  });

  // Kept for backward compatibility; fixed canvas avoids X11 resize stutter.
  ipcMain.on("yoo:set-bounds", () => {});

  ipcMain.handle("yoo:open-external", (event, url) => {
    if (!isNotchSender(event)) return false;
    if (typeof url === "string" && (url.startsWith("https://") || url.startsWith("http://"))) {
      return shell.openExternal(url);
    }
    return false;
  });

  ipcMain.on("yoo:quit", (event) => {
    if (!isNotchSender(event)) return;
    stopX11Helper();
    app.quit();
  });
});

for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => {
    stopHoverPolling();
    stopX11Helper();
    app.quit();
  });
}

app.on("will-quit", () => {
  stopHoverPolling();
  stopX11Helper();
  globalShortcut.unregisterAll();
});

app.on("window-all-closed", () => {
  app.quit();
});
