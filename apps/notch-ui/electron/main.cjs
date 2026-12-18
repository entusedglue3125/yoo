const { app, BrowserWindow, globalShortcut, ipcMain, screen, shell } = require("electron");
const path = require("path");

const BRAIN_URL = process.env.YOO_AGENT_URL || "http://127.0.0.1:8765";
const DEV_URL = process.env.VITE_DEV_SERVER_URL || "http://localhost:5173";

const IDLE_WIDTH = 196;
const IDLE_HEIGHT = 42;

let notchWindow = null;
let reticleWindows = [];

app.setName("Yoo");
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (notchWindow && !notchWindow.isDestroyed()) {
      notchWindow.show();
      notchWindow.focus();
      notchWindow.webContents.send("yoo:toggle-drawer");
    }
  });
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

function setTopCenterBounds(width, height) {
  if (!notchWindow || notchWindow.isDestroyed()) return;
  const w = Math.max(180, Math.round(Number(width) || IDLE_WIDTH));
  const h = Math.max(32, Math.round(Number(height) || IDLE_HEIGHT));
  const primary = screen.getPrimaryDisplay();
  const bounds = primary.bounds;
  const x = Math.round(bounds.x + (bounds.width - w) / 2);
  const y = bounds.y;
  notchWindow.setMinimumSize(w, h);
  notchWindow.setMaximumSize(w, h);
  notchWindow.setBounds({ x, y, width: w, height: h });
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
  const notchX = Math.round(bounds.x + (bounds.width - IDLE_WIDTH) / 2);
  const notchY = bounds.y;

  // 1. Per-display click-through targeting reticle overlays (supports negative offsets & multi-DPI)
  syncReticleWindows();

  // 2. Top-center boring.notch-style Dynamic Island window (sized dynamically, never setIgnoreMouseEvents)
  notchWindow = new BrowserWindow({
    x: notchX,
    y: notchY,
    width: IDLE_WIDTH,
    height: IDLE_HEIGHT,
    minWidth: IDLE_WIDTH,
    minHeight: IDLE_HEIGHT,
    maxWidth: IDLE_WIDTH,
    maxHeight: IDLE_HEIGHT,
    icon: path.join(__dirname, "../assets/yoo-icon.png"),
    frame: false,
    transparent: true,
    alwaysOnTop: true,
    skipTaskbar: true,
    focusable: true,
    resizable: true,
    hasShadow: false,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  notchWindow.setAlwaysOnTop(true, "screen-saver");
  loadAppUrl(notchWindow);

  notchWindow.on("closed", () => {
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
  screen.on("display-added", syncReticleWindows);
  screen.on("display-removed", syncReticleWindows);
  screen.on("display-metrics-changed", syncReticleWindows);

  for (const accel of ["Alt+Space", "CommandOrControl+Shift+Space"]) {
    globalShortcut.register(accel, () => {
      if (notchWindow && !notchWindow.isDestroyed()) {
        notchWindow.show();
        notchWindow.focus();
        notchWindow.webContents.send("yoo:toggle-drawer");
      }
    });
  }

  globalShortcut.register("CommandOrControl+Shift+Escape", () => {
    void triggerKillSwitch();
  });

  ipcMain.on("yoo:set-bounds", (_event, { width, height }) => {
    setTopCenterBounds(width, height);
  });

  ipcMain.handle("yoo:open-external", (_event, url) => {
    if (typeof url === "string" && (url.startsWith("https://") || url.startsWith("http://"))) {
      return shell.openExternal(url);
    }
    return false;
  });

  ipcMain.on("yoo:quit", () => {
    app.quit();
  });
});

app.on("will-quit", () => {
  globalShortcut.unregisterAll();
});

app.on("window-all-closed", () => {
  app.quit();
});
