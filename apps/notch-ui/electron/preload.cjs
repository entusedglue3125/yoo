const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("yooNotch", {
  brainUrl: process.env.YOO_AGENT_URL || "http://127.0.0.1:8765",
  clientToken: process.env.YOO_CLIENT_TOKEN || "",
  setBounds: (width, height) => ipcRenderer.send("yoo:set-bounds", { width, height }),
  setHitRects: (rects) => ipcRenderer.send("yoo:set-hit-rects", rects),
  focusWindow: () => ipcRenderer.send("yoo:focus-window"),
  setIgnoreMouse: (ignore) => ipcRenderer.send("yoo:set-ignore-mouse", ignore),
  openExternal: (url) => ipcRenderer.invoke("yoo:open-external", url),
  getShortcutStatus: () => ipcRenderer.invoke("yoo:get-shortcut-status"),
  quit: () => ipcRenderer.send("yoo:quit"),
  onToggleDrawer: (callback) => {
    const handler = () => callback();
    ipcRenderer.on("yoo:toggle-drawer", handler);
    return () => ipcRenderer.removeListener("yoo:toggle-drawer", handler);
  },
  onKillSwitch: (callback) => {
    const handler = () => callback();
    ipcRenderer.on("yoo:kill-switch", handler);
    return () => ipcRenderer.removeListener("yoo:kill-switch", handler);
  },
  onNativeHover: (callback) => {
    const handler = (_event, inside) => callback(Boolean(inside));
    ipcRenderer.on("yoo:native-hover", handler);
    return () => ipcRenderer.removeListener("yoo:native-hover", handler);
  },
  onShortcutStatus: (callback) => {
    const handler = (_event, status) => callback(status || {});
    ipcRenderer.on("yoo:shortcut-status", handler);
    return () => ipcRenderer.removeListener("yoo:shortcut-status", handler);
  },
});
