const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("yooDesktop", {
  onKillSwitch: (callback) => {
    const handler = () => callback();
    ipcRenderer.on("yoo:kill-switch", handler);
    return () => ipcRenderer.removeListener("yoo:kill-switch", handler);
  },
  openExternal: (url) => ipcRenderer.invoke("yoo:open-external", url),
  resize: (width, height) => ipcRenderer.send("yoo:resize", { width, height }),
  moveBy: (dx, dy) => ipcRenderer.send("yoo:move-by", { dx, dy }),
  minimize: () => ipcRenderer.send("yoo:minimize"),
  close: () => ipcRenderer.send("yoo:close"),
});
