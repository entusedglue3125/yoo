const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("yooNotch", {
  brainUrl: process.env.YOO_AGENT_URL || "http://127.0.0.1:8765",
  setBounds: (width, height) => ipcRenderer.send("yoo:set-bounds", { width, height }),
  setIgnoreMouse: () => {},
  openExternal: (url) => ipcRenderer.invoke("yoo:open-external", url),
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
});
