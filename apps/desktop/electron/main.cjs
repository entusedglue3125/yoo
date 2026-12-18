const { app, BrowserWindow, globalShortcut, ipcMain, shell } = require("electron");
const path = require("path");

const AGENT_URL = process.env.YOO_AGENT_URL || "http://127.0.0.1:8765";
const DEV_URL = process.env.VITE_DEV_SERVER_URL || "http://localhost:5173";

let mainWindow = null;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 440,
    height: 680,
    minWidth: 360,
    minHeight: 160,
    frame: false,
    transparent: true,
    alwaysOnTop: true,
    resizable: true,
    hasShadow: true,
    backgroundColor: "#00000000",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  if (process.env.NODE_ENV === "development" || !app.isPackaged) {
    mainWindow.loadURL(DEV_URL).catch(() => {
      mainWindow.loadFile(path.join(__dirname, "../dist/index.html"));
    });
  } else {
    mainWindow.loadFile(path.join(__dirname, "../dist/index.html"));
  }

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

async function triggerGlobalKillSwitch() {
  try {
    await fetch(`${AGENT_URL}/api/kill-switch`, { method: "POST" });
  } catch {
    // Backend may be offline
  }
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("yoo:kill-switch");
  }
}

app.whenReady().then(() => {
  createWindow();

  // Hardcoded global kill switch: Ctrl+Shift+Esc (Cmd+Shift+Esc on macOS)
  globalShortcut.register("CommandOrControl+Shift+Escape", () => {
    void triggerGlobalKillSwitch();
  });

  ipcMain.handle("yoo:open-external", (_event, url) => {
    if (typeof url === "string" && (url.startsWith("https://") || url.startsWith("http://"))) {
      return shell.openExternal(url);
    }
    return false;
  });

  ipcMain.on("yoo:resize", (_event, { width, height }) => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.setSize(Math.max(360, width), Math.max(160, height), true);
    }
  });

  ipcMain.on("yoo:move-by", (_event, { dx, dy }) => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      const [x, y] = mainWindow.getPosition();
      mainWindow.setPosition(Math.round(x + dx), Math.round(y + dy), false);
    }
  });

  ipcMain.on("yoo:minimize", () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.minimize();
    }
  });

  ipcMain.on("yoo:close", () => {
    app.quit();
  });

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("will-quit", () => {
  globalShortcut.unregisterAll();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
