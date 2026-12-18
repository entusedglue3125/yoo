import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence } from "framer-motion";
import {
  ChevronDown,
  ChevronUp,
  Mic,
  MicOff,
  Monitor,
  MonitorOff,
  OctagonAlert,
  Send,
  Settings,
  Terminal,
  X,
} from "lucide-react";
import { ConfirmationDialog } from "./components/ConfirmationDialog";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { SetupWizardModal } from "./components/SetupWizardModal";
import { YooOrb } from "./components/YooOrb";
import { AudioEngine } from "./lib/audio";
import type {
  OrbState,
  PendingConfirmation,
  PublicConfig,
  ToolLogEntry,
  TranscriptEntry,
} from "./types";

const AGENT_HTTP = import.meta.env.VITE_AGENT_URL || "http://127.0.0.1:8765";
const AGENT_WS = AGENT_HTTP.replace(/^http/, "ws") + "/ws/live";

export function App() {
  const [config, setConfig] = useState<PublicConfig | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [orbState, setOrbState] = useState<OrbState>("idle");
  const [audioLevel, setAudioLevel] = useState(0);
  const [sessionActive, setSessionActive] = useState(false);
  const [micEnabled, setMicEnabled] = useState(true);
  const [screenShare, setScreenShare] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [transcripts, setTranscripts] = useState<TranscriptEntry[]>([]);
  const [toolLogs, setToolLogs] = useState<ToolLogEntry[]>([]);
  const [screenPreview, setScreenPreview] = useState<string | null>(null);
  const [confirmation, setConfirmation] = useState<PendingConfirmation | null>(null);
  const [textInput, setTextInput] = useState("");

  const wsRef = useRef<WebSocket | null>(null);
  const audioRef = useRef<AudioEngine | null>(null);
  const transcriptEndRef = useRef<HTMLDivElement | null>(null);
  const pendingTextRef = useRef<string | null>(null);
  const dragOriginRef = useRef<{ x: number; y: number } | null>(null);

  const loadConfig = useCallback(async () => {
    try {
      const resp = await fetch(`${AGENT_HTTP}/api/config`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data: PublicConfig = await resp.json();
      setConfig(data);
      setBackendError(null);
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : "Backend offline");
    }
  }, []);

  useEffect(() => {
    void loadConfig();
  }, [loadConfig]);

  useEffect(() => {
    if (config) return;
    const timer = setInterval(() => {
      void loadConfig();
    }, 2500);
    return () => clearInterval(timer);
  }, [config, loadConfig]);

  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcripts, toolLogs]);

  const stopSession = useCallback((nextState: OrbState = "idle") => {
    audioRef.current?.dispose();
    audioRef.current = null;
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setSessionActive(false);
    setScreenShare(false);
    setAudioLevel(0);
    setOrbState(nextState);
  }, []);

  const handleKillSwitch = useCallback(async () => {
    stopSession("killed");
    setConfirmation(null);
    try {
      await fetch(`${AGENT_HTTP}/api/kill-switch`, { method: "POST" });
    } catch {
      // Ignore if backend unreachable
    }
    setTranscripts((prev) => [
      ...prev,
      {
        id: crypto.randomUUID(),
        role: "system",
        text: "Global kill switch activated (Ctrl+Shift+Esc). All automation halted.",
        timestamp: new Date().toLocaleTimeString(),
      },
    ]);
  }, [stopSession]);

  useEffect(() => {
    if (!window.yooDesktop?.onKillSwitch) return;
    return window.yooDesktop.onKillSwitch(() => {
      void handleKillSwitch();
    });
  }, [handleKillSwitch]);

  const startSession = useCallback(async () => {
    if (sessionActive || !config?.has_api_key) return;

    const engine = new AudioEngine();
    audioRef.current = engine;

    const ws = new WebSocket(AGENT_WS);
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onopen = async () => {
      setSessionActive(true);
      setOrbState("listening");
      if (pendingTextRef.current) {
        const queued = pendingTextRef.current;
        pendingTextRef.current = null;
        ws.send(JSON.stringify({ type: "text", text: queued }));
      }
      if (micEnabled) {
        try {
          await engine.startCapture(
            (pcm) => {
              if (ws.readyState === WebSocket.OPEN) {
                ws.send(pcm);
              }
            },
            (rms) => setAudioLevel(rms),
          );
        } catch (err) {
          setTranscripts((prev) => [
            ...prev,
            {
              id: crypto.randomUUID(),
              role: "system",
              text: `Microphone unavailable (${err instanceof Error ? err.message : "permission denied"}). Text input remains active.`,
              timestamp: new Date().toLocaleTimeString(),
            },
          ]);
        }
      }
    };

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        engine.enqueuePcm24k(event.data);
        return;
      }

      const msg = JSON.parse(event.data as string);
      switch (msg.type) {
        case "orb_state":
          setOrbState(msg.state as OrbState);
          break;
        case "interrupted":
          engine.flushPlayback();
          break;
        case "transcript":
          setTranscripts((prev) => {
            const last = prev[prev.length - 1];
            if (last && last.role === msg.role && msg.role !== "system") {
              const updated = { ...last, text: last.text + msg.text };
              return [...prev.slice(0, -1), updated];
            }
            return [
              ...prev.slice(-40),
              {
                id: crypto.randomUUID(),
                role: msg.role,
                text: msg.text,
                timestamp: new Date().toLocaleTimeString(),
              },
            ];
          });
          break;
        case "tool_call":
          setToolLogs((prev) => [
            ...prev.slice(-20),
            {
              id: msg.id || crypto.randomUUID(),
              name: msg.name,
              args: msg.args || {},
              status: "running",
              timestamp: new Date().toLocaleTimeString(),
            },
          ]);
          break;
        case "tool_result":
          setToolLogs((prev) =>
            prev.map((item) =>
              item.id === msg.id
                ? {
                    ...item,
                    status: msg.result?.ok === false ? "error" : "done",
                    result: msg.result,
                  }
                : item,
            ),
          );
          break;
        case "screen_preview":
          if (msg.image_base64) {
            setScreenPreview(`data:image/jpeg;base64,${msg.image_base64}`);
          }
          break;
        case "confirmation_required":
          setConfirmation({
            action_id: msg.action_id,
            tool_name: msg.tool_name,
            summary: msg.summary,
            details: msg.details || {},
          });
          break;
        case "killed":
          stopSession("killed");
          break;
        case "error":
          setTranscripts((prev) => [
            ...prev,
            {
              id: crypto.randomUUID(),
              role: "system",
              text: msg.message || "Live session error.",
              timestamp: new Date().toLocaleTimeString(),
            },
          ]);
          break;
      }
    };

    ws.onclose = () => {
      stopSession("idle");
    };
  }, [config?.has_api_key, micEnabled, sessionActive, stopSession]);

  const toggleVoiceSession = () => {
    if (sessionActive) {
      stopSession("idle");
    } else {
      void startSession();
    }
  };

  const toggleMic = async () => {
    const next = !micEnabled;
    setMicEnabled(next);
    if (!sessionActive || !audioRef.current) return;
    if (next) {
      await audioRef.current.startCapture(
        (pcm) => {
          if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(pcm);
          }
        },
        (rms) => setAudioLevel(rms),
      );
    } else {
      audioRef.current.stopCapture();
      setAudioLevel(0);
    }
  };

  const toggleScreenShare = () => {
    const next = !screenShare;
    setScreenShare(next);
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "screen_share", enabled: next }));
    }
  };

  const handleSendText = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = textInput.trim();
    if (!trimmed) return;
    setTextInput("");
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "text", text: trimmed }));
    } else {
      pendingTextRef.current = trimmed;
      void startSession();
    }
  };

  const handleHeaderPointerDown = (e: React.PointerEvent<HTMLElement>) => {
    if ((e.target as HTMLElement).closest(".no-drag")) return;
    dragOriginRef.current = { x: e.screenX, y: e.screenY };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handleHeaderPointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (!dragOriginRef.current || !window.yooDesktop?.moveBy) return;
    const dx = e.screenX - dragOriginRef.current.x;
    const dy = e.screenY - dragOriginRef.current.y;
    if (dx !== 0 || dy !== 0) {
      window.yooDesktop.moveBy(dx, dy);
      dragOriginRef.current = { x: e.screenX, y: e.screenY };
    }
  };

  const handleHeaderPointerUp = (e: React.PointerEvent<HTMLElement>) => {
    dragOriginRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleConfirmationDecision = async (actionId: string, approved: boolean) => {
    setConfirmation(null);
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "confirm", action_id: actionId, approved }));
    } else {
      await fetch(`${AGENT_HTTP}/api/confirm/${actionId}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved }),
      });
    }
  };

  return (
    <div className="flex h-full w-full flex-col overflow-hidden rounded-2xl bg-obsidian-950/92 shadow-glass backdrop-blur-2xl">
      {/* Top Floating Orb Bar (Draggable) */}
      <header
        onPointerDown={handleHeaderPointerDown}
        onPointerMove={handleHeaderPointerMove}
        onPointerUp={handleHeaderPointerUp}
        onPointerCancel={handleHeaderPointerUp}
        className="drag-region flex cursor-grab items-center justify-between px-4 py-3 active:cursor-grabbing"
      >
        <div className="flex items-center gap-3">
          <YooOrb state={orbState} audioLevel={audioLevel} onClick={toggleVoiceSession} />
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold tracking-tight text-zinc-100">Yoo</span>
              <span className="rounded-full bg-white/8 px-2 py-0.5 text-[10px] font-medium uppercase tracking-wider text-zinc-300">
                {orbState}
              </span>
            </div>
            <p className="text-[11px] text-zinc-500">
              {backendError
                ? "Connecting to agent..."
                : config?.has_api_key
                  ? `${config.live_model} · ${config.voice_name}`
                  : "API key required"}
            </p>
          </div>
        </div>

        <div className="no-drag flex items-center gap-1">
          <button
            type="button"
            onClick={() => void toggleMic()}
            title={micEnabled ? "Mute microphone" : "Unmute microphone"}
            className={`rounded-lg p-1.5 transition-colors ${
              micEnabled ? "text-zinc-300 hover:bg-white/8" : "bg-red-500/15 text-red-400"
            }`}
          >
            {micEnabled ? <Mic className="h-4 w-4" /> : <MicOff className="h-4 w-4" />}
          </button>

          <button
            type="button"
            onClick={toggleScreenShare}
            title={screenShare ? "Stop screen stream" : "Stream screen to Gemini"}
            className={`rounded-lg p-1.5 transition-colors ${
              screenShare ? "bg-teal-500/15 text-teal-400" : "text-zinc-400 hover:bg-white/8 hover:text-zinc-200"
            }`}
          >
            {screenShare ? <Monitor className="h-4 w-4" /> : <MonitorOff className="h-4 w-4" />}
          </button>

          <button
            type="button"
            onClick={() => void handleKillSwitch()}
            title="Emergency Kill Switch (Ctrl+Shift+Esc)"
            className="rounded-lg p-1.5 text-red-400 transition-colors hover:bg-red-500/15"
          >
            <OctagonAlert className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={() => setSettingsOpen((v) => !v)}
            title="Settings & API Key"
            className={`rounded-lg p-1.5 transition-colors ${
              settingsOpen ? "bg-white/10 text-teal-400" : "text-zinc-400 hover:bg-white/8 hover:text-zinc-200"
            }`}
          >
            <Settings className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={() => setDrawerOpen((v) => !v)}
            title={drawerOpen ? "Collapse drawer" : "Expand drawer"}
            className="rounded-lg p-1.5 text-zinc-400 transition-colors hover:bg-white/8 hover:text-zinc-200"
          >
            {drawerOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          </button>

          {window.yooDesktop && (
            <button
              type="button"
              onClick={() => window.yooDesktop?.close()}
              title="Quit Yoo"
              className="rounded-lg p-1.5 text-zinc-500 transition-colors hover:bg-white/8 hover:text-zinc-200"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>
      </header>

      {/* First-Run Onboarding Wizard */}
      <AnimatePresence>
        {config && !config.has_api_key && (
          <SetupWizardModal
            agentUrl={AGENT_HTTP}
            onComplete={(updated) => {
              setConfig(updated);
              setSettingsOpen(false);
            }}
          />
        )}
      </AnimatePresence>

      {/* Settings Drawer */}
      <AnimatePresence>
        {settingsOpen && config && (
          <SettingsDrawer
            agentUrl={AGENT_HTTP}
            config={config}
            onClose={() => setSettingsOpen(false)}
            onSaved={(updated) => setConfig(updated)}
          />
        )}
      </AnimatePresence>

      {/* Destructive Action Confirmation */}
      <AnimatePresence>
        {confirmation && (
          <ConfirmationDialog
            confirmation={confirmation}
            onDecision={(id, approved) => void handleConfirmationDecision(id, approved)}
          />
        )}
      </AnimatePresence>

      {/* Main Expandable Drawer */}
      {drawerOpen && !settingsOpen && config?.has_api_key && (
        <div className="no-drag flex min-h-0 flex-1 flex-col">
          {/* Screen Preview Thumbnail */}
          {screenPreview && (
            <div className="mx-4 mb-2 overflow-hidden rounded-xl bg-obsidian-900 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.06)]">
              <img src={screenPreview} alt="Active desktop preview" className="h-28 w-full object-cover opacity-90" />
            </div>
          )}

          {/* Transcript & Tool Log */}
          <div className="flex-1 space-y-2.5 overflow-y-auto px-4 py-2 yoo-scroll">
            {transcripts.length === 0 && toolLogs.length === 0 && (
              <div className="rounded-xl bg-obsidian-900/60 p-4 text-center text-xs text-zinc-400">
                Click the <span className="font-medium text-teal-400">Yoo Orb</span> to start real-time voice, or type
                a command below.
              </div>
            )}

            {transcripts.map((entry) => (
              <div
                key={entry.id}
                className={`rounded-xl px-3 py-2 text-xs leading-relaxed ${
                  entry.role === "user"
                    ? "ml-8 bg-teal-500/12 text-teal-100"
                    : entry.role === "system"
                      ? "bg-amber-500/10 text-amber-200"
                      : "mr-6 bg-obsidian-900/90 text-zinc-200"
                }`}
              >
                <div className="mb-0.5 text-[10px] font-medium uppercase tracking-wider text-zinc-500">
                  {entry.role === "assistant" ? "Yoo" : entry.role} · {entry.timestamp}
                </div>
                {entry.text}
              </div>
            ))}

            {toolLogs.map((log) => (
              <div
                key={log.id}
                className="flex items-start gap-2 rounded-lg bg-obsidian-900/75 px-2.5 py-2 font-mono text-[11px] text-zinc-300 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.05)]"
              >
                <Terminal
                  className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                    log.status === "running"
                      ? "animate-pulse text-amber-400"
                      : log.status === "error"
                        ? "text-red-400"
                        : "text-emerald-400"
                  }`}
                />
                <div className="min-w-0 flex-1 break-all">
                  <span className="font-semibold text-zinc-100">{log.name}</span>{" "}
                  <span className="text-zinc-500">{JSON.stringify(log.args)}</span>
                </div>
              </div>
            ))}
            <div ref={transcriptEndRef} />
          </div>

          {/* Text Fallback Input */}
          <form onSubmit={handleSendText} className="flex items-center gap-2 px-4 pb-4 pt-2">
            <input
              type="text"
              value={textInput}
              onChange={(e) => setTextInput(e.target.value)}
              placeholder="Ask Yoo to do something..."
              className="flex-1 rounded-xl bg-obsidian-900 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-500 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] focus:outline-none focus:shadow-[inset_0_0_0_1px_rgba(45,212,191,0.45)]"
            />
            <button
              type="submit"
              className="rounded-xl bg-teal-500 p-2 text-obsidian-950 transition-transform hover:bg-teal-400 active:scale-95"
              title="Send command"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </div>
      )}
    </div>
  );
}

export default App;
