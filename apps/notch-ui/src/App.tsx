import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AudioLines,
  Check,
  Crosshair,
  Eye,
  EyeOff,
  Loader2,
  Mic,
  MicOff,
  Monitor,
  MonitorOff,
  OctagonAlert,
  Pin,
  PinOff,
  Power,
  RefreshCw,
  ScanEye,
  Send,
  ShieldAlert,
  Square,
  X,
} from "lucide-react";
import { CustomSelect } from "./components/CustomSelect";
import { DropShelf } from "./components/DropShelf";
import { NotchWaveform } from "./components/NotchWaveform";
import { OnboardingPanel } from "./components/OnboardingPanel";
import { ReticleOverlay } from "./components/ReticleOverlay";
import { SettingsPanel } from "./components/SettingsPanel";
import { AudioEngine, playWakeChime } from "./lib/audio";
import type {
  ActionStepEntry,
  DroppedFileItem,
  ExecutionMode,
  NotchActivityState,
  NotchTab,
  PendingConfirmation,
  PublicConfig,
  TargetsResponse,
  TranscriptEntry,
} from "./types";

const BRAIN_HTTP =
  (typeof window !== "undefined" ? window.yooNotch?.brainUrl : undefined) ||
  import.meta.env.VITE_AGENT_URL ||
  "http://127.0.0.1:8765";
const WS_LIVE = BRAIN_HTTP.replace(/^http/, "ws") + "/ws/live";
const WS_EVENTS = BRAIN_HTTP.replace(/^http/, "ws") + "/ws/events";

const MODE_LABELS: { id: ExecutionMode; label: string; dot: string }[] = [
  { id: "dry_run", label: "Dry-run", dot: "bg-amber-400" },
  { id: "background", label: "Background", dot: "bg-zinc-200" },
  { id: "drive", label: "Drive", dot: "bg-emerald-400" },
  { id: "guide", label: "Guide", dot: "bg-sky-400" },
];

const TABS: { id: NotchTab; label: string }[] = [
  { id: "live", label: "Live" },
  { id: "shelf", label: "Shelf" },
  { id: "logs", label: "Logs" },
  { id: "settings", label: "Settings" },
];

export function App() {
  if (typeof window !== "undefined" && window.location.search.includes("view=reticle")) {
    return <ReticleOverlay wsEventsUrl={WS_EVENTS} />;
  }

  return <NotchShell />;
}

function NotchShell() {
  const [config, setConfig] = useState<PublicConfig | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [focusWithin, setFocusWithin] = useState(false);
  const [openMenuCount, setOpenMenuCount] = useState(0);
  const [activeTab, setActiveTab] = useState<NotchTab>("live");

  const [activity, setActivity] = useState<NotchActivityState>("idle");
  const [audioLevel, setAudioLevel] = useState(0);
  const [commandBadge, setCommandBadge] = useState<string | null>(null);
  const [liveConnected, setLiveConnected] = useState(false);
  const [micAvailable, setMicAvailable] = useState(true);
  const [screenWatch, setScreenWatch] = useState(false);

  const [steps, setSteps] = useState<ActionStepEntry[]>([]);
  const [transcripts, setTranscripts] = useState<TranscriptEntry[]>([]);
  const [screenPreview, setScreenPreview] = useState<string | null>(null);
  const [activeWindow, setActiveWindow] = useState<string>("Desktop");
  const [previewMeta, setPreviewMeta] = useState<{ width?: number; height?: number; redacted?: number; elements?: number }>({});
  const [targets, setTargets] = useState<TargetsResponse | null>(null);
  const [loadingTargets, setLoadingTargets] = useState(false);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [previewZoomed, setPreviewZoomed] = useState(false);
  const [droppedFiles, setDroppedFiles] = useState<DroppedFileItem[]>([]);
  const [confirmation, setConfirmation] = useState<PendingConfirmation | null>(null);
  const [inputText, setInputText] = useState("");
  const [runningCommand, setRunningCommand] = useState(false);

  const liveWsRef = useRef<WebSocket | null>(null);
  const audioRef = useRef<AudioEngine | null>(null);
  const feedEndRef = useRef<HTMLDivElement | null>(null);
  const transcriptEndRef = useRef<HTMLDivElement | null>(null);
  const hoverTimerRef = useRef<number | null>(null);
  const collapseTimerRef = useRef<number | null>(null);
  const hoveredRef = useRef(false);
  const pendingLiveTextRef = useRef<string | null>(null);
  const startLiveRef = useRef<() => Promise<void>>(async () => {});

  const loadConfig = useCallback(async () => {
    try {
      const resp = await fetch(`${BRAIN_HTTP}/api/config`);
      if (!resp.ok) return;
      const data: PublicConfig = await resp.json();
      setConfig(data);
      if (!data.has_api_key && data.provider_mode === "gemini") {
        setExpanded(true);
      }
    } catch {
      // Brain may still be starting
    }
  }, []);

  const loadTargets = useCallback(async () => {
    setLoadingTargets(true);
    try {
      const resp = await fetch(`${BRAIN_HTTP}/api/targets`);
      if (!resp.ok) return;
      const data: TargetsResponse = await resp.json();
      setTargets(data);
    } catch {
      // Ignore if Brain offline
    } finally {
      setLoadingTargets(false);
    }
  }, []);

  const refreshPreview = useCallback(
    async (boxesOverride?: boolean) => {
      if (config?.private_mode) return;
      const useBoxes = boxesOverride ?? Boolean(config?.show_omniparser_boxes);
      setLoadingPreview(true);
      try {
        const resp = await fetch(`${BRAIN_HTTP}/api/screen/preview?boxes=${useBoxes}`);
        if (!resp.ok) return;
        const d = await resp.json();
        if (d.active_window) setActiveWindow(d.active_window);
        if (d.image_base64) {
          setScreenPreview(`data:image/jpeg;base64,${d.image_base64}`);
          setPreviewMeta({
            width: d.width,
            height: d.height,
            redacted: d.redacted_count || 0,
            elements: typeof d.element_count === "number" ? d.element_count : undefined,
          });
        }
      } catch {
        // Ignore preview error
      } finally {
        setLoadingPreview(false);
      }
    },
    [config?.private_mode, config?.show_omniparser_boxes],
  );

  useEffect(() => {
    void loadConfig();
    void loadTargets();
  }, [loadConfig, loadTargets]);

  useEffect(() => {
    if (expanded) {
      void loadTargets();
    }
  }, [expanded, loadTargets]);

  useEffect(() => {
    if (config) return;
    const timer = window.setInterval(() => {
      void loadConfig();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [config, loadConfig]);

  const stopLiveVoice = useCallback((nextActivity: NotchActivityState = "idle") => {
    audioRef.current?.dispose();
    audioRef.current = null;
    if (liveWsRef.current) {
      liveWsRef.current.close();
      liveWsRef.current = null;
    }
    setLiveConnected(false);
    setScreenWatch(false);
    setAudioLevel(0);
    setCommandBadge(null);
    setActivity(nextActivity);
  }, []);

  const triggerKillSwitch = useCallback(async () => {
    stopLiveVoice("killed");
    setConfirmation(null);
    try {
      await fetch(`${BRAIN_HTTP}/api/kill-switch`, { method: "POST" });
    } catch {
      // Ignore
    }
  }, [stopLiveVoice]);

  const scheduleCollapse = useCallback(() => {
    if (collapseTimerRef.current) window.clearTimeout(collapseTimerRef.current);
    const delay = config?.collapse_delay_ms ?? 300;
    collapseTimerRef.current = window.setTimeout(() => {
      setExpanded(false);
    }, delay);
  }, [config?.collapse_delay_ms]);

  const cancelCollapse = useCallback(() => {
    if (collapseTimerRef.current) {
      window.clearTimeout(collapseTimerRef.current);
      collapseTimerRef.current = null;
    }
  }, []);

  // Subscribe to Brain event stream (/ws/events)
  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: number | null = null;
    let closed = false;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(WS_EVENTS);
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data as string);
          if (msg.type === "action_step") {
            setSteps((prev) => [
              ...prev.slice(-24),
              {
                id: msg.id || `${Date.now()}-${Math.random()}`,
                stage: msg.stage || "act",
                message: msg.message || "",
                timestamp_ms: msg.timestamp_ms || Date.now(),
              },
            ]);
          } else if (msg.type === "command_badge") {
            setCommandBadge(msg.badge ?? null);
          } else if (msg.type === "notch_state") {
            setActivity((msg.state as NotchActivityState) || "idle");
          } else if (msg.type === "screen_preview" && msg.image_base64) {
            setScreenPreview(`data:image/jpeg;base64,${msg.image_base64}`);
            if (msg.active_window) setActiveWindow(msg.active_window);
            setPreviewMeta({
              width: msg.width,
              height: msg.height,
              redacted: msg.redacted_count || 0,
              elements: typeof msg.element_count === "number" ? msg.element_count : undefined,
            });
          } else if (msg.type === "target_changed") {
            setTargets((prev) =>
              prev && msg.active_rect
                ? {
                    ...prev,
                    selected_target_id: msg.target_id || prev.selected_target_id,
                    active_rect: msg.active_rect,
                  }
                : prev,
            );
            setConfig((prev) => (prev && msg.target_id ? { ...prev, vision_target: msg.target_id } : prev));
          } else if (msg.type === "confirmation_required") {
            setExpanded(true);
            setActiveTab("live");
            setConfirmation({
              action_id: msg.action_id,
              category: msg.category,
              summary: msg.summary,
              details: msg.details || {},
            });
          } else if (msg.type === "mode_changed") {
            setConfig((prev) =>
              prev
                ? {
                    ...prev,
                    execution_mode: msg.execution_mode ?? prev.execution_mode,
                    private_mode: msg.private_mode ?? prev.private_mode,
                    provider_mode: msg.provider_mode ?? prev.provider_mode,
                    wake_word_enabled: msg.wake_word_enabled ?? prev.wake_word_enabled,
                  }
                : prev,
            );
          } else if (msg.type === "wake_word_detected") {
            playWakeChime();
            setActivity("listening");
            setActiveTab("live");
            setExpanded(true);
            if (msg.trailing_text) {
              pendingLiveTextRef.current = String(msg.trailing_text);
            }
            setTranscripts((prev) => [
              ...prev.slice(-16),
              {
                id: crypto.randomUUID(),
                role: "system",
                text: `Wake word "Yoo" detected (${msg.backend || "local"})`,
              },
            ]);
            void startLiveRef.current();
          } else if (msg.type === "takeover" || msg.type === "killed") {
            setCommandBadge(null);
            setActivity(msg.type === "killed" ? "killed" : "idle");
            setConfirmation(null);
            setTranscripts((prev) => [
              ...prev.slice(-16),
              { id: crypto.randomUUID(), role: "system", text: msg.message || "Halted." },
            ]);
          } else if (msg.type === "transcript") {
            setTranscripts((prev) => [
              ...prev.slice(-16),
              { id: crypto.randomUUID(), role: msg.role || "assistant", text: msg.text || "" },
            ]);
          }
        } catch {
          // Ignore malformed event
        }
      };
      ws.onclose = () => {
        if (!closed) timer = window.setTimeout(connect, 1800);
      };
    };

    connect();
    return () => {
      closed = true;
      if (timer) window.clearTimeout(timer);
      ws?.close();
    };
  }, []);

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [steps]);

  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcripts]);

  useEffect(() => {
    const offToggle = window.yooNotch?.onToggleDrawer?.(() => {
      setExpanded((v) => !v);
    });
    const offKill = window.yooNotch?.onKillSwitch?.(() => {
      void triggerKillSwitch();
    });
    return () => {
      offToggle?.();
      offKill?.();
    };
  }, [triggerKillSwitch]);

  const startLiveVoice = useCallback(async () => {
    if (liveWsRef.current) return;
    if (!config?.has_api_key) {
      setExpanded(true);
      return;
    }

    const engine = new AudioEngine();
    audioRef.current = engine;
    const ws = new WebSocket(WS_LIVE);
    ws.binaryType = "arraybuffer";
    liveWsRef.current = ws;

    ws.onopen = async () => {
      setLiveConnected(true);
      setActivity("listening");
      if (pendingLiveTextRef.current) {
        const trailing = pendingLiveTextRef.current;
        pendingLiveTextRef.current = null;
        ws.send(JSON.stringify({ type: "text", text: trailing }));
      }
      try {
        await engine.startCapture(
          (pcm) => {
            if (ws.readyState === WebSocket.OPEN) ws.send(pcm);
          },
          (rms) => setAudioLevel(rms),
        );
        setMicAvailable(true);
      } catch {
        setMicAvailable(false);
        setTranscripts((prev) => [
          ...prev.slice(-16),
          { id: crypto.randomUUID(), role: "system", text: "Microphone unavailable; text commands remain active." },
        ]);
      }
    };

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        engine.enqueuePcm24k(event.data);
        return;
      }
      const msg = JSON.parse(event.data as string);
      if (msg.type === "interrupted") {
        engine.flushPlayback();
      } else if (msg.type === "auto_sleep") {
        setTranscripts((prev) => [
          ...prev.slice(-16),
          {
            id: crypto.randomUUID(),
            role: "system",
            text: `Auto-slept after ${msg.idle_seconds ?? 15}s silence; listening locally for "Yoo".`,
          },
        ]);
        stopLiveVoice("idle");
        if (!pinned && !hoveredRef.current) {
          scheduleCollapse();
        }
      } else if (msg.type === "notch_state") {
        setActivity(msg.state as NotchActivityState);
      } else if (msg.type === "transcript") {
        setTranscripts((prev) => {
          const last = prev[prev.length - 1];
          if (last && last.role === msg.role && msg.role !== "system") {
            return [...prev.slice(0, -1), { ...last, text: last.text + msg.text }];
          }
          return [...prev.slice(-16), { id: crypto.randomUUID(), role: msg.role, text: msg.text }];
        });
      } else if (msg.type === "screen_preview" && msg.image_base64) {
        setScreenPreview(`data:image/jpeg;base64,${msg.image_base64}`);
        if (msg.active_window) setActiveWindow(msg.active_window);
        setPreviewMeta({
          width: msg.width,
          height: msg.height,
          redacted: msg.redacted_count || 0,
        });
      } else if (msg.type === "error") {
        setTranscripts((prev) => [
          ...prev.slice(-16),
          { id: crypto.randomUUID(), role: "system", text: msg.message || "Live error" },
        ]);
      }
    };

    ws.onclose = () => {
      stopLiveVoice("idle");
    };
  }, [config?.has_api_key, pinned, scheduleCollapse, stopLiveVoice]);

  useEffect(() => {
    startLiveRef.current = startLiveVoice;
  }, [startLiveVoice]);

  const toggleLiveVoice = () => {
    if (liveConnected) {
      stopLiveVoice("idle");
    } else {
      void startLiveVoice();
    }
  };

  const switchMode = async (mode: ExecutionMode) => {
    const resp = await fetch(`${BRAIN_HTTP}/api/mode`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ execution_mode: mode }),
    });
    if (resp.ok) {
      setConfig(await resp.json());
    }
  };

  const togglePrivateMode = async () => {
    if (!config) return;
    const nextPrivate = !config.private_mode;
    const resp = await fetch(`${BRAIN_HTTP}/api/mode`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ private_mode: nextPrivate }),
    });
    if (resp.ok) {
      setConfig(await resp.json());
      if (nextPrivate) {
        setScreenPreview(null);
        setScreenWatch(false);
      }
    }
  };

  const toggleWakeWord = async () => {
    if (!config) return;
    const resp = await fetch(`${BRAIN_HTTP}/api/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ wake_word_enabled: !config.wake_word_enabled }),
    });
    if (resp.ok) {
      setConfig(await resp.json());
    }
  };

  const selectVisionTarget = async (targetId: string) => {
    const resp = await fetch(`${BRAIN_HTTP}/api/targets/select`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_id: targetId }),
    });
    if (resp.ok) {
      const data = await resp.json();
      setConfig((prev) => (prev ? { ...prev, vision_target: data.selected_target_id } : prev));
      setTargets((prev) =>
        prev
          ? {
              ...prev,
              selected_target_id: data.selected_target_id,
              active_rect: data.active_rect,
            }
          : prev,
      );
      void refreshPreview();
    }
  };

  const toggleOmniParserBoxes = async () => {
    if (!config) return;
    const nextBoxes = !config.show_omniparser_boxes;
    const resp = await fetch(`${BRAIN_HTTP}/api/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ show_omniparser_boxes: nextBoxes }),
    });
    if (resp.ok) {
      const updated: PublicConfig = await resp.json();
      setConfig(updated);
      void refreshPreview(nextBoxes);
    }
  };

  const toggleScreenWatch = () => {
    if (config?.private_mode) return;
    const next = !screenWatch;
    setScreenWatch(next);
    if (liveWsRef.current?.readyState === WebSocket.OPEN) {
      liveWsRef.current.send(JSON.stringify({ type: "screen_share", enabled: next }));
    } else if (next) {
      void refreshPreview();
    } else {
      setScreenPreview(null);
      setPreviewZoomed(false);
    }
  };

  const handleRunCommand = async (e: React.FormEvent) => {
    e.preventDefault();
    const instruction = inputText.trim();
    if (!instruction || runningCommand) return;
    setInputText("");

    if (liveWsRef.current?.readyState === WebSocket.OPEN) {
      liveWsRef.current.send(JSON.stringify({ type: "text", text: instruction }));
      return;
    }

    setRunningCommand(true);
    setTranscripts((prev) => [
      ...prev.slice(-16),
      { id: crypto.randomUUID(), role: "user", text: instruction },
    ]);
    try {
      const resp = await fetch(`${BRAIN_HTTP}/api/command`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          instruction,
          dropped_file_ids: droppedFiles.map((f) => f.id),
        }),
      });
      if (!resp.ok) {
        const errText = await resp.text();
        setTranscripts((prev) => [
          ...prev.slice(-16),
          { id: crypto.randomUUID(), role: "system", text: `Command failed (${resp.status}): ${errText}` },
        ]);
      } else {
        const data = await resp.json();
        if (data.error) {
          setTranscripts((prev) => [
            ...prev.slice(-16),
            { id: crypto.randomUUID(), role: "system", text: String(data.error) },
          ]);
        }
      }
    } catch (err) {
      setTranscripts((prev) => [
        ...prev.slice(-16),
        {
          id: crypto.randomUUID(),
          role: "system",
          text: err instanceof Error ? err.message : "Could not reach Yoo Brain server.",
        },
      ]);
    } finally {
      setRunningCommand(false);
    }
  };

  const handleConfirmDecision = async (actionId: string, approved: boolean) => {
    setConfirmation(null);
    await fetch(`${BRAIN_HTTP}/api/confirm/${actionId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approved }),
    });
  };

  const needsOnboarding = Boolean(config && !config.has_api_key && config.provider_mode === "gemini");

  const handleSurfaceMouseEnter = () => {
    hoveredRef.current = true;
    cancelCollapse();
    if (!expanded) {
      const delay = config?.hover_delay_ms ?? 200;
      hoverTimerRef.current = window.setTimeout(() => {
        setExpanded(true);
      }, delay);
    }
  };

  const handleMenuOpenChange = useCallback((open: boolean) => {
    setOpenMenuCount((count) => Math.max(0, count + (open ? 1 : -1)));
  }, []);

  const handleSurfaceMouseLeave = () => {
    hoveredRef.current = false;
    if (hoverTimerRef.current) {
      window.clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
    if (openMenuCount > 0) return;
    if (expanded && !pinned && !focusWithin && !confirmation && !needsOnboarding) {
      scheduleCollapse();
    }
  };

  const handleFocusCapture = () => {
    setFocusWithin(true);
    cancelCollapse();
  };

  const handleBlurCapture = (e: React.FocusEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      setFocusWithin(false);
      if (expanded && !pinned && !hoveredRef.current && openMenuCount === 0 && !confirmation && !needsOnboarding) {
        scheduleCollapse();
      }
    }
  };

  const isCompactLive = !expanded && (liveConnected || activity !== "idle" || Boolean(commandBadge));
  const targetWidth = expanded ? 560 : isCompactLive ? 320 : 180;

  const prevBoundsRef = useRef<{ w: number; h: number }>({ w: 196, h: 42 });
  useEffect(() => {
    if (!window.yooNotch?.setBounds) return;
    const winW = expanded ? 580 : isCompactLive ? 336 : 196;
    const winH = !expanded
      ? isCompactLive
        ? 52
        : 42
      : needsOnboarding
        ? 270
        : activeTab === "settings" || openMenuCount > 0 || (activeTab === "live" && previewZoomed)
          ? 460
          : 396;

    const growing = winW > prevBoundsRef.current.w || winH > prevBoundsRef.current.h;
    prevBoundsRef.current = { w: winW, h: winH };

    if (growing) {
      window.yooNotch.setBounds(winW, winH);
      return;
    }
    const timer = window.setTimeout(() => {
      window.yooNotch?.setBounds?.(winW, winH);
    }, 180);
    return () => window.clearTimeout(timer);
  }, [expanded, isCompactLive, needsOnboarding, activeTab, openMenuCount]);

  const statusDotColor =
    activity === "killed"
      ? "bg-red-500 shadow-[0_0_8px_#ef4444]"
      : liveConnected || config?.execution_mode === "drive"
        ? "bg-emerald-400 shadow-[0_0_8px_#34d399]"
        : screenWatch || config?.execution_mode === "guide" || config?.execution_mode === "background"
          ? "bg-sky-400 shadow-[0_0_8px_#38bdf8]"
          : "bg-amber-400 shadow-[0_0_8px_#fbbf24]";

  return (
    <div className="flex h-full w-full items-start justify-center bg-transparent">
      <motion.div
        id="notch-surface"
        onMouseEnter={handleSurfaceMouseEnter}
        onMouseLeave={handleSurfaceMouseLeave}
        onFocusCapture={handleFocusCapture}
        onBlurCapture={handleBlurCapture}
        animate={{ width: targetWidth }}
        transition={{ type: "spring", stiffness: 420, damping: 32 }}
        className="overflow-hidden rounded-b-3xl border border-t-0 border-white/[0.12] bg-black shadow-notch"
      >
        {/* Top Hardware Pill / Navigation Bar */}
        <div
          onClick={() => {
            if (!expanded) setExpanded(true);
          }}
          className={`flex items-center justify-between px-3 ${
            expanded
              ? "h-10 border-b border-white/[0.08]"
              : isCompactLive
                ? "h-[42px] cursor-pointer"
                : "h-8 cursor-pointer"
          }`}
        >
          {/* Left: Status Dot + Tabs (when expanded) or Pill Label */}
          <div className="flex min-w-0 items-center gap-2">
            <span className={`h-2 w-2 shrink-0 rounded-full ${statusDotColor}`} />

            {!expanded ? (
              <>
                {isCompactLive && (
                  <NotchWaveform
                    active={liveConnected || activity === "acting" || activity === "speaking"}
                    level={audioLevel}
                    state={activity}
                    bars={6}
                  />
                )}
                <span className="truncate text-[11px] font-medium text-zinc-200">
                  {commandBadge ? commandBadge : isCompactLive ? activity : "Yoo"}
                </span>
              </>
            ) : (
              <nav className="flex items-center gap-0.5" aria-label="Notch sections">
                {TABS.map((t) => {
                  const active = activeTab === t.id;
                  const count =
                    t.id === "shelf" ? droppedFiles.length : t.id === "logs" ? steps.length : 0;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setActiveTab(t.id)}
                      className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition-colors ${
                        active ? "bg-white/12 text-white" : "text-zinc-400 hover:bg-white/[0.06] hover:text-zinc-200"
                      }`}
                    >
                      {t.label}
                      {count > 0 && (
                        <span className="rounded-full bg-white/12 px-1.5 font-mono text-[9px] text-zinc-300">
                          {count}
                        </span>
                      )}
                    </button>
                  );
                })}
              </nav>
            )}
          </div>

          {/* Right: Collapsed mini waveform OR Expanded Mode Dropdown + Quick Icons */}
          {!expanded ? (
            <div className="flex items-center gap-1.5">
              {!isCompactLive && (
                <NotchWaveform
                  active={Boolean(config?.wake_word_enabled)}
                  level={audioLevel}
                  state={config?.wake_word_enabled ? "listening" : "idle"}
                  bars={4}
                />
              )}
              {isCompactLive && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    void triggerKillSwitch();
                  }}
                  title="Stop (Double-Esc)"
                  className="rounded-full bg-red-500/20 p-1 text-red-400 hover:bg-red-500/30"
                >
                  <Square className="h-2.5 w-2.5 fill-current" />
                </button>
              )}
            </div>
          ) : (
            <div className="flex items-center gap-1">
              {/* Inline Mode Selector Dropdown */}
              {config && !needsOnboarding && (
                <div className="mr-1 w-28">
                  <CustomSelect
                    compact
                    ariaLabel="Execution mode"
                    value={config.execution_mode}
                    options={MODE_LABELS.map((m) => ({ value: m.id, label: m.label, dot: m.dot }))}
                    onChange={(val) => void switchMode(val as ExecutionMode)}
                    onOpenChange={handleMenuOpenChange}
                  />
                </div>
              )}

              {/* Wake Word ("Yoo") Quick Toggle */}
              <button
                type="button"
                onClick={() => void toggleWakeWord()}
                title={
                  config?.wake_word_enabled
                    ? 'Wake word "Yoo" ON (listening locally)'
                    : 'Wake word "Yoo" OFF'
                }
                className={`rounded-lg p-1 transition-colors ${
                  config?.wake_word_enabled
                    ? "bg-emerald-500/15 text-emerald-400"
                    : "text-zinc-400 hover:bg-white/10 hover:text-zinc-200"
                }`}
              >
                <AudioLines className="h-3.5 w-3.5" />
              </button>

              {/* Private Mode (pauses screen capture) */}
              <button
                type="button"
                onClick={() => void togglePrivateMode()}
                title={config?.private_mode ? "Private Mode ON (capture paused)" : "Enable Private Mode"}
                className={`rounded-lg p-1 transition-colors ${
                  config?.private_mode ? "bg-sky-500/20 text-sky-400" : "text-zinc-400 hover:bg-white/10"
                }`}
              >
                {config?.private_mode ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              </button>

              {/* Pin Open */}
              <button
                type="button"
                onClick={() => setPinned((v) => !v)}
                title={pinned ? "Unpin dropdown" : "Pin dropdown open"}
                className={`rounded-lg p-1 transition-colors ${
                  pinned ? "bg-amber-500/20 text-amber-300" : "text-zinc-400 hover:bg-white/10"
                }`}
              >
                {pinned ? <Pin className="h-3.5 w-3.5" /> : <PinOff className="h-3.5 w-3.5" />}
              </button>

              {/* Kill Switch */}
              <button
                type="button"
                onClick={() => void triggerKillSwitch()}
                title="Kill Switch (Double-Esc)"
                className="rounded-lg p-1 text-red-400 hover:bg-red-500/15"
              >
                <OctagonAlert className="h-3.5 w-3.5" />
              </button>

              {window.yooNotch && (
                <button
                  type="button"
                  onClick={() => window.yooNotch?.quit()}
                  title="Quit Yoo"
                  className="rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-zinc-200"
                >
                  <Power className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          )}
        </div>

        {/* Expanded Dropdown Content */}
        <AnimatePresence initial={false}>
          {expanded && (
            <motion.div
              key="expanded-body"
              initial={{ opacity: 0, y: -6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.16, ease: "easeOut" }}
            >
              {needsOnboarding && config ? (
                <OnboardingPanel
                  brainUrl={BRAIN_HTTP}
                  onComplete={(updated, runDemo) => {
                    setConfig(updated);
                    setActiveTab("live");
                    if (runDemo) {
                      void fetch(`${BRAIN_HTTP}/api/demo-reticle`, { method: "POST" });
                    }
                  }}
                />
              ) : activeTab === "settings" && config ? (
                <SettingsPanel
                  brainUrl={BRAIN_HTTP}
                  config={config}
                  activeRect={targets?.active_rect ?? null}
                  onSaved={(updated) => setConfig(updated)}
                  onDone={() => setActiveTab("live")}
                  onMenuOpenChange={handleMenuOpenChange}
                />
              ) : activeTab === "shelf" ? (
                <div className="h-[300px] p-3">
                  <DropShelf
                    brainUrl={BRAIN_HTTP}
                    files={droppedFiles}
                    fullWidth
                    onAdded={(f) => setDroppedFiles((prev) => [...prev, f])}
                    onRemoved={(id) => setDroppedFiles((prev) => prev.filter((x) => x.id !== id))}
                  />
                </div>
              ) : activeTab === "logs" ? (
                <div className="flex h-[300px] flex-col gap-2 p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                      Execution Trace (Observe → Decide → LineParse → Act → Verify)
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => void fetch(`${BRAIN_HTTP}/api/demo-reticle`, { method: "POST" })}
                        className="inline-flex items-center gap-1 rounded-lg border border-amber-400/25 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-300 hover:bg-amber-500/20"
                      >
                        <Crosshair className="h-3 w-3" />
                        Test Reticle
                      </button>
                      {steps.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setSteps([])}
                          className="text-[10px] text-zinc-400 hover:text-zinc-200"
                        >
                          Clear
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="flex-1 space-y-1.5 overflow-y-auto rounded-xl border border-white/[0.08] bg-white/[0.02] p-2.5 notch-scroll">
                    {steps.length === 0 ? (
                      <p className="text-xs text-zinc-400">
                        No actions executed yet. Switch to Live or run a Dry-Run command to inspect steps here.
                      </p>
                    ) : (
                      steps.map((s) => (
                        <div key={s.id} className="flex items-start gap-2 font-mono text-[11px] text-zinc-200">
                          <span className="shrink-0 rounded bg-white/10 px-1.5 py-0.5 text-[9px] uppercase text-zinc-300">
                            {s.stage}
                          </span>
                          <span className="break-words text-zinc-300">{s.message}</span>
                        </div>
                      ))
                    )}
                    <div ref={feedEndRef} />
                  </div>
                </div>
              ) : (
                /* Live Tab */
                <div className={`flex flex-col justify-between gap-2 p-3 ${previewZoomed ? "h-[410px]" : "h-[330px]"}`}>
                  {/* Vision Target Lock Bar + OmniParser Boxes Debug Toggle */}
                  <div className="flex items-center justify-between gap-1.5">
                    <div className="flex min-w-0 flex-1 items-center gap-1.5">
                      <span className="shrink-0 font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                        Target
                      </span>
                      <div className="min-w-0 flex-1">
                        <CustomSelect
                          compact
                          ariaLabel="Vision Target"
                          value={targets?.selected_target_id || config?.vision_target || "display:1"}
                          options={[
                            ...(targets?.displays.map((d) => ({
                              value: d.id,
                              label: `${d.name} · ${d.width}×${d.height} @ ${d.left},${d.top}`,
                              dot: d.primary ? "bg-emerald-400" : "bg-sky-400",
                            })) || [{ value: "display:1", label: "Display 1 (Primary)", dot: "bg-emerald-400" }]),
                            ...(targets?.windows.map((w) => ({
                              value: w.id,
                              label: `${w.app_name} — ${w.title}`,
                              dot: "bg-amber-400",
                            })) || []),
                          ]}
                          onChange={(val) => void selectVisionTarget(val)}
                          onOpenChange={handleMenuOpenChange}
                        />
                      </div>
                      <button
                        type="button"
                        onClick={() => void loadTargets()}
                        disabled={loadingTargets}
                        title="Refresh displays and open windows"
                        className="rounded-lg border border-white/10 bg-white/[0.04] p-1 text-zinc-400 transition-colors hover:bg-white/10 hover:text-zinc-200 disabled:opacity-50"
                      >
                        <RefreshCw className={`h-3 w-3 ${loadingTargets ? "animate-spin" : ""}`} />
                      </button>
                    </div>

                    <button
                      type="button"
                      disabled={config?.private_mode || loadingPreview}
                      onClick={() => void toggleOmniParserBoxes()}
                      title="Show OmniParser v2 Set-of-Mark numbered boxes [0], [1], [2]"
                      className={`inline-flex shrink-0 items-center gap-1 rounded-lg border px-2 py-0.5 text-[10px] font-medium transition-colors disabled:opacity-40 ${
                        config?.show_omniparser_boxes
                          ? "border-emerald-400/50 bg-emerald-500/15 text-emerald-300"
                          : "border-white/10 bg-white/[0.04] text-zinc-300 hover:bg-white/10"
                      }`}
                    >
                      {loadingPreview ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : (
                        <ScanEye className="h-3 w-3" />
                      )}
                      Show OmniParser Boxes
                    </button>
                  </div>

                  {/* Inline Safety Confirmation */}
                  <AnimatePresence>
                    {confirmation && (
                      <motion.div
                        initial={{ opacity: 0, y: -4 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -4 }}
                        transition={{ duration: 0.14, ease: "easeOut" }}
                        className="flex items-center justify-between gap-2 rounded-xl border border-amber-400/40 bg-amber-500/15 px-2.5 py-1.5 text-[11px]"
                      >
                        <div className="flex min-w-0 items-center gap-1.5 text-amber-200">
                          <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                          <span className="truncate font-mono">{confirmation.summary}</span>
                        </div>
                        <div className="flex shrink-0 items-center gap-1">
                          <button
                            type="button"
                            onClick={() => void handleConfirmDecision(confirmation.action_id, true)}
                            className="inline-flex items-center gap-0.5 rounded-md bg-emerald-400 px-2 py-0.5 text-[10px] font-semibold text-black"
                          >
                            <Check className="h-3 w-3" />
                            Approve
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleConfirmDecision(confirmation.action_id, false)}
                            className="inline-flex items-center gap-0.5 rounded-md bg-white/10 px-2 py-0.5 text-[10px] text-zinc-200"
                          >
                            <X className="h-3 w-3" />
                            Deny
                          </button>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {/* Top Context Strip: 16:9 Screen Thumbnail (clickable to zoom) / Private Pause + Active Window + Voice Controls */}
                  <div className="flex items-center justify-between gap-2.5 rounded-xl border border-white/10 bg-zinc-950/90 p-2">
                    <div className="flex min-w-0 items-center gap-2.5">
                      {config?.private_mode ? (
                        <div className="flex aspect-video w-24 shrink-0 items-center justify-center rounded-lg border border-sky-400/30 bg-sky-500/10 text-sky-300">
                          <EyeOff className="h-4 w-4" />
                        </div>
                      ) : screenPreview ? (
                        <button
                          type="button"
                          onClick={() => setPreviewZoomed((v) => !v)}
                          title={previewZoomed ? "Minimize preview" : "Inspect preview / OmniParser boxes"}
                          className={`shrink-0 overflow-hidden rounded-lg bg-black transition-transform hover:scale-[1.02] ${
                            previewZoomed ? "aspect-video w-52" : "aspect-video w-24"
                          }`}
                        >
                          <img
                            src={screenPreview}
                            alt="Yoo screen context"
                            className="h-full w-full object-contain"
                          />
                        </button>
                      ) : (
                        <div className="flex aspect-video w-24 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-black text-zinc-500">
                          <Monitor className="h-4 w-4" />
                        </div>
                      )}

                      <div className="min-w-0">
                        <div className="truncate text-xs font-medium text-zinc-100">
                          {config?.private_mode
                            ? "Capture paused (Private Mode)"
                            : targets?.active_rect.label || activeWindow}
                        </div>
                        <div className="font-mono text-[10px] text-zinc-400">
                          {config?.private_mode
                            ? "No frames captured or streamed"
                            : screenPreview && previewMeta.width
                              ? `${previewMeta.width}×${previewMeta.height}${
                                  previewMeta.elements !== undefined ? ` · ${previewMeta.elements} boxes` : ""
                                }${previewMeta.redacted ? ` · ${previewMeta.redacted} redacted` : ""}`
                              : targets?.active_rect
                                ? `${targets.active_rect.width}×${targets.active_rect.height} @ (${targets.active_rect.left},${targets.active_rect.top}) · ${targets.active_rect.dpi_scale}x`
                                : config?.wake_word_enabled
                                  ? 'Listening locally for "Yoo"'
                                  : "Wake word paused · Alt+Space"}
                        </div>
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-1.5">
                      <button
                        type="button"
                        disabled={config?.private_mode}
                        onClick={toggleScreenWatch}
                        title={
                          config?.private_mode
                            ? "Disabled in Private Mode"
                            : screenWatch
                              ? "Stop screen watch"
                              : "Capture / watch screen"
                        }
                        className={`rounded-lg border px-2 py-1 text-[11px] transition-colors disabled:opacity-40 ${
                          screenWatch
                            ? "border-sky-400/40 bg-sky-500/15 text-sky-300"
                            : "border-white/10 bg-white/[0.04] text-zinc-300 hover:bg-white/10"
                        }`}
                      >
                        {screenWatch ? <Monitor className="h-3.5 w-3.5" /> : <MonitorOff className="h-3.5 w-3.5" />}
                      </button>

                      <button
                        type="button"
                        onClick={toggleLiveVoice}
                        className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                          liveConnected
                            ? "bg-emerald-400 text-black hover:bg-emerald-300"
                            : "border border-white/10 bg-white/[0.06] text-zinc-100 hover:bg-white/12"
                        }`}
                      >
                        {micAvailable ? <Mic className="h-3.5 w-3.5" /> : <MicOff className="h-3.5 w-3.5" />}
                        {liveConnected ? "Live On" : "Talk"}
                      </button>
                    </div>
                  </div>

                  {/* Live Transcript + Voice Waveform */}
                  <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-white/[0.08] bg-white/[0.02] p-2.5">
                    <div className="mb-1.5 flex items-center justify-between border-b border-white/[0.06] pb-1">
                      <div className="flex items-center gap-2">
                        <NotchWaveform
                          active={liveConnected || activity === "acting" || activity === "speaking"}
                          level={audioLevel}
                          state={activity}
                          bars={8}
                        />
                        <span className="truncate font-mono text-[10px] text-zinc-400">
                          {runningCommand || activity === "acting"
                            ? steps[steps.length - 1]?.message || "Planning & executing..."
                            : liveConnected
                              ? `Gemini Live (${config?.live_model})`
                              : config?.wake_word_enabled
                                ? 'Say "Yoo" or type a command'
                                : "Ready"}
                        </span>
                      </div>
                      {transcripts.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setTranscripts([])}
                          className="text-[10px] text-zinc-400 hover:text-zinc-200"
                        >
                          Clear
                        </button>
                      )}
                    </div>

                    <div className="flex-1 space-y-1.5 overflow-y-auto notch-scroll">
                      {transcripts.length === 0 ? (
                        <div className="flex h-full items-center justify-between gap-3">
                          <p className="text-[11px] leading-relaxed text-zinc-400">
                            Say <span className="font-medium text-emerald-300">&ldquo;Yoo...&rdquo;</span> hands-free,
                            click <span className="font-medium text-zinc-200">Talk</span>, or type below.
                          </p>
                          <button
                            type="button"
                            onClick={() => void fetch(`${BRAIN_HTTP}/api/demo-reticle`, { method: "POST" })}
                            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-amber-400/25 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-300 hover:bg-amber-500/20"
                          >
                            <Crosshair className="h-3 w-3" />
                            Dry-Run Demo
                          </button>
                        </div>
                      ) : (
                        transcripts.map((t) => (
                          <div
                            key={t.id}
                            className={`rounded-lg px-2 py-1 text-[11px] ${
                              t.role === "user"
                                ? "bg-emerald-500/12 text-emerald-200"
                                : t.role === "system"
                                  ? "bg-amber-500/12 text-amber-200"
                                  : "bg-white/[0.05] text-zinc-200"
                            }`}
                          >
                            <span className="mr-1 font-mono text-[9px] uppercase text-zinc-400">{t.role}:</span>
                            {t.text}
                          </div>
                        ))
                      )}
                      <div ref={transcriptEndRef} />
                    </div>
                  </div>

                  {/* Command Input */}
                  <form onSubmit={handleRunCommand} className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={inputText}
                      onChange={(e) => setInputText(e.target.value)}
                      placeholder={
                        liveConnected
                          ? "Speak or type to Gemini Live..."
                          : `Command Yoo (${config?.execution_mode.replace("_", "-") ?? "dry-run"})...`
                      }
                      className="flex-1 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs text-zinc-100 placeholder-zinc-400 focus:border-emerald-400/50 focus:outline-none"
                    />
                    <button
                      type="submit"
                      disabled={runningCommand}
                      className="rounded-xl bg-emerald-400 p-1.5 text-black transition-transform hover:bg-emerald-300 active:scale-95 disabled:opacity-60"
                      title="Run command"
                    >
                      {runningCommand ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Send className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </form>
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>
    </div>
  );
}

export default App;
