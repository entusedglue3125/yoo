import { authFetch, authWsUrl } from "./lib/brainAuth";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Activity,
  AudioLines,
  Check,
  Crosshair,
  Eye,
  EyeOff,
  FolderOpen,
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
  ScrollText,
  Send,
  Settings,
  ShieldAlert,
  Square,
  X,
} from "lucide-react";
import { CustomSelect } from "./components/CustomSelect";
import { DropShelf } from "./components/DropShelf";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { LatencyHud } from "./components/LatencyHud";
import { NotchWaveform } from "./components/NotchWaveform";
import { OnboardingPanel } from "./components/OnboardingPanel";
import { ReticleOverlay } from "./components/ReticleOverlay";
import { SettingsPanel } from "./components/SettingsPanel";
import { Tier2SafetyCard } from "./components/Tier2SafetyCard";
import { AudioEngine, playWakeChime } from "./lib/audio";
import {
  NOTCH_HOVER_OPEN_DELAY_MS,
  NOTCH_LEAVE_CLOSE_DELAY_MS,
  NOTCH_PEEK_DURATION_MS,
  NOTCH_SPRING_DURATION_MS,
  NOTCH_SPRING_EASING,
  formatNotchClock,
  getNotchDimensions,
  resolveNotchAccent,
  stepNotchTab,
  type NotchPresentation,
} from "./lib/notchModel";
import type {
  ActionStepEntry,
  DroppedFileItem,
  ExecutionMode,
  HitRect,
  NotchActivityState,
  NotchTab,
  PendingConfirmation,
  PublicConfig,
  TargetsResponse,
  Tier2SafetyConfirm,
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

const NOTCH_FILL = "#050507";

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
  const [peekVisible, setPeekVisible] = useState(false);
  const [peekTitle, setPeekTitle] = useState<string>("");
  const [peekSubtitle, setPeekSubtitle] = useState<string>("");
  const [focusWithin, setFocusWithin] = useState(false);
  const [openMenuCount, setOpenMenuCount] = useState(0);
  const [activeTab, setActiveTab] = useState<NotchTab>("live");
  const [clock, setClock] = useState(() => formatNotchClock());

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
  const [previewMeta, setPreviewMeta] = useState<{
    width?: number;
    height?: number;
    redacted?: number;
    elements?: number;
  }>({});
  const [targets, setTargets] = useState<TargetsResponse | null>(null);
  const [loadingTargets, setLoadingTargets] = useState(false);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [previewZoomed, setPreviewZoomed] = useState(false);
  const [droppedFiles, setDroppedFiles] = useState<DroppedFileItem[]>([]);
  const [confirmation, setConfirmation] = useState<PendingConfirmation | null>(null);
  const [tier2Confirm, setTier2Confirm] = useState<Tier2SafetyConfirm | null>(null);
  const [tier2Resolving, setTier2Resolving] = useState(false);
  const [latencyHudOpen, setLatencyHudOpen] = useState(false);
  const [skillsRefreshToken, setSkillsRefreshToken] = useState(0);
  const [inputText, setInputText] = useState("");
  const [runningCommand, setRunningCommand] = useState(false);

  const notchBoxRef = useRef<HTMLDivElement | null>(null);
  const shellSurfaceRef = useRef<HTMLDivElement | null>(null);
  const liveWsRef = useRef<WebSocket | null>(null);
  const audioRef = useRef<AudioEngine | null>(null);
  const feedScrollRef = useRef<HTMLDivElement | null>(null);
  const transcriptScrollRef = useRef<HTMLDivElement | null>(null);
  const hoverOpenTimerRef = useRef<number | null>(null);
  const leaveCloseTimerRef = useRef<number | null>(null);
  const peekTimerRef = useRef<number | null>(null);
  const tier2TimeoutRef = useRef<number | null>(null);
  const tier2ResolvingRef = useRef(false);
  const tier2ConfirmRef = useRef<Tier2SafetyConfirm | null>(null);
  const pinnedRef = useRef(false);
  const focusWithinRef = useRef(false);
  const openMenuCountRef = useRef(0);
  const hasApiKeyRef = useRef(false);
  const liveConnectedRef = useRef(false);
  const confirmationRef = useRef<PendingConfirmation | null>(null);
  const needsOnboardingRef = useRef(false);
  const pointerInsideRef = useRef(false);
  const nativeHoverRef = useRef(false);
  const lastWheelStepRef = useRef(0);
  const pendingLiveTextRef = useRef<string | null>(null);
  const startLiveRef = useRef<() => Promise<void>>(async () => {});

  const enterHoverRef = useRef<() => void>(() => {});
  const leaveHoverRef = useRef<(fromNative?: boolean) => void>(() => {});

  const needsOnboarding = Boolean(config && !config.has_api_key && config.provider_mode === "gemini");
  const isCompactLive = !expanded && (liveConnected || activity !== "idle" || Boolean(commandBadge));
  const presentation: NotchPresentation = expanded ? "expanded" : peekVisible ? "peek" : "compact";

  const { widthPx, heightPx, cornerRadiusPx, shoulderPx } = useMemo(
    () =>
      getNotchDimensions(presentation, {
        isCompactLive,
        needsOnboarding,
        activeTab,
        previewZoomed: previewZoomed && !tier2Confirm && !confirmation,
        latencyHudOpen,
        hasTier2Confirm: Boolean(tier2Confirm),
        hasConfirmation: Boolean(confirmation),
      }),
    [presentation, isCompactLive, needsOnboarding, activeTab, previewZoomed, latencyHudOpen, tier2Confirm, confirmation],
  );

  const accent = useMemo(
    () =>
      resolveNotchAccent(
        activity,
        config?.execution_mode,
        liveConnected,
        screenWatch,
        Boolean(config?.wake_word_enabled),
      ),
    [activity, config?.execution_mode, liveConnected, screenWatch, config?.wake_word_enabled],
  );

  // Sync Verse-style live clock on minute boundaries
  useEffect(() => {
    let timeoutId: number | null = null;
    const syncClock = () => {
      const now = new Date();
      setClock(formatNotchClock(now));
      const msUntilNextMin = (60 - now.getSeconds()) * 1000 - now.getMilliseconds() + 25;
      timeoutId = window.setTimeout(syncClock, Math.max(500, msUntilNextMin));
    };
    syncClock();
    return () => {
      if (timeoutId !== null) window.clearTimeout(timeoutId);
    };
  }, []);

  // Show Verse-style intermediate Peek alert banner
  const triggerPeek = useCallback(
    (title: string, subtitle: string) => {
      if (expanded) return;
      setPeekTitle(title);
      setPeekSubtitle(subtitle);
      setPeekVisible(true);
      if (peekTimerRef.current !== null) window.clearTimeout(peekTimerRef.current);
      if (!pointerInsideRef.current) {
        peekTimerRef.current = window.setTimeout(() => {
          peekTimerRef.current = null;
          setPeekVisible(false);
        }, NOTCH_PEEK_DURATION_MS);
      }
    },
    [expanded],
  );

  // Report exact clickable hit rects to Electron X11 hover/click-through bridge
  const syncHitRects = useCallback(() => {
    if (!window.yooNotch?.setHitRects) return;
    const vw = window.innerWidth || 640;
    const padX = shoulderPx + 6;
    const padBottom = 8;

    const targetW = widthPx + padX * 2;
    const targetH = heightPx + padBottom;
    const targetRect: HitRect = {
      x: Math.round((vw - targetW) / 2),
      y: 0,
      w: Math.round(targetW),
      h: Math.round(targetH),
    };

    const rects: HitRect[] = [targetRect];

    const el = notchBoxRef.current;
    if (el) {
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        rects.push({
          x: Math.round(r.left - padX),
          y: 0,
          w: Math.round(r.width + padX * 2),
          h: Math.round(r.height + padBottom),
        });
      }
    }

    // Keep open CustomSelect popovers fully interactive even if extending past notch shell
    if (openMenuCount > 0) {
      const menus = document.querySelectorAll<HTMLElement>('[role="listbox"]');
      menus.forEach((menu) => {
        const mr = menu.getBoundingClientRect();
        if (mr.width > 0 && mr.height > 0) {
          rects.push({
            x: Math.round(mr.left - 4),
            y: Math.round(mr.top - 4),
            w: Math.round(mr.width + 8),
            h: Math.round(mr.height + 8),
          });
        }
      });
    }

    window.yooNotch.setHitRects(rects);
  }, [widthPx, heightPx, shoulderPx, openMenuCount]);

  useEffect(() => {
    syncHitRects();
    const rafId = window.requestAnimationFrame(syncHitRects);
    const settleTimer = window.setTimeout(syncHitRects, NOTCH_SPRING_DURATION_MS + 40);
    return () => {
      window.cancelAnimationFrame(rafId);
      window.clearTimeout(settleTimer);
    };
  }, [syncHitRects]);

  useEffect(() => {
    const el = notchBoxRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => syncHitRects());
    ro.observe(el);
    window.addEventListener("resize", syncHitRects);
    return () => {
      ro.disconnect();
      window.removeEventListener("resize", syncHitRects);
    };
  }, [syncHitRects]);

  // Cursor-tracked subtle inner radial sheen (zero React re-renders, Verse pattern)
  useEffect(() => {
    const el = shellSurfaceRef.current;
    if (!el) return;
    let rafId: number | null = null;
    let pendingEvent: MouseEvent | null = null;

    const apply = () => {
      rafId = null;
      const ev = pendingEvent;
      if (!ev || !shellSurfaceRef.current) return;
      const r = shellSurfaceRef.current.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      const relX = Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width));
      const relY = Math.max(0, Math.min(1, (ev.clientY - r.top) / r.height));
      shellSurfaceRef.current.style.setProperty("--lg-x", `${(relX * 100).toFixed(1)}%`);
      shellSurfaceRef.current.style.setProperty("--lg-y", `${(relY * 100).toFixed(1)}%`);
    };

    const onMove = (e: MouseEvent) => {
      pendingEvent = e;
      if (rafId === null) rafId = window.requestAnimationFrame(apply);
    };

    const onLeave = () => {
      pendingEvent = null;
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      shellSurfaceRef.current?.style.setProperty("--lg-x", "50%");
      shellSurfaceRef.current?.style.setProperty("--lg-y", "12%");
    };

    el.addEventListener("mousemove", onMove, { passive: true });
    el.addEventListener("mouseleave", onLeave, { passive: true });
    return () => {
      el.removeEventListener("mousemove", onMove);
      el.removeEventListener("mouseleave", onLeave);
      if (rafId !== null) window.cancelAnimationFrame(rafId);
    };
  }, []);

  const loadConfig = useCallback(async () => {
    try {
      const resp = await authFetch(`${BRAIN_HTTP}/api/config`);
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
      const resp = await authFetch(`${BRAIN_HTTP}/api/targets`);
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
        const resp = await authFetch(`${BRAIN_HTTP}/api/screen/preview?boxes=${useBoxes}`);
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
      setPeekVisible(false);
      void loadTargets();
    } else if (pinned) {
      setPinned(false);
    }
  }, [expanded, pinned, loadTargets]);

  useEffect(() => {
    if (config) return;
    const timer = window.setInterval(() => {
      void loadConfig();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [config, loadConfig]);

  // Cleanup all timers on unmount
  useEffect(() => {
    return () => {
      if (hoverOpenTimerRef.current !== null) window.clearTimeout(hoverOpenTimerRef.current);
      if (leaveCloseTimerRef.current !== null) window.clearTimeout(leaveCloseTimerRef.current);
      if (peekTimerRef.current !== null) window.clearTimeout(peekTimerRef.current);
      if (tier2TimeoutRef.current !== null) window.clearTimeout(tier2TimeoutRef.current);
    };
  }, []);

  const clearTier2Confirm = useCallback(() => {
    if (tier2TimeoutRef.current !== null) {
      window.clearTimeout(tier2TimeoutRef.current);
      tier2TimeoutRef.current = null;
    }
    tier2ResolvingRef.current = false;
    setTier2Resolving(false);
    setTier2Confirm(null);
  }, []);

  const canAutoCollapse = useCallback(() => {
    return (
      !pointerInsideRef.current &&
      !pinnedRef.current &&
      !focusWithinRef.current &&
      openMenuCountRef.current === 0 &&
      !confirmationRef.current &&
      !needsOnboardingRef.current
    );
  }, []);

  const stopLiveVoice = useCallback((nextActivity: NotchActivityState = "idle") => {
    const ws = liveWsRef.current;
    liveWsRef.current = null;
    if (ws) {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onclose = null;
      ws.onerror = null;
      try {
        ws.close();
      } catch {
        // Ignore already closed socket
      }
    }
    audioRef.current?.dispose();
    audioRef.current = null;
    setLiveConnected(false);
    setScreenWatch(false);
    setAudioLevel(0);
    setCommandBadge(null);
    setActivity(nextActivity);
  }, []);

  // Ensure live voice stream and mic are torn down on unmount.
  useEffect(() => {
    return () => {
      stopLiveVoice("idle");
    };
  }, [stopLiveVoice]);

  const triggerKillSwitch = useCallback(async () => {
    stopLiveVoice("killed");
    setConfirmation(null);
    clearTier2Confirm();
    try {
      await authFetch(`${BRAIN_HTTP}/api/kill-switch`, { method: "POST" });
    } catch {
      // Ignore
    }
  }, [stopLiveVoice, clearTier2Confirm]);

  const cancelLeaveClose = useCallback(() => {
    if (leaveCloseTimerRef.current !== null) {
      window.clearTimeout(leaveCloseTimerRef.current);
      leaveCloseTimerRef.current = null;
    }
  }, []);

  const scheduleLeaveClose = useCallback(() => {
    cancelLeaveClose();
    const delay = config?.collapse_delay_ms ?? NOTCH_LEAVE_CLOSE_DELAY_MS;
    leaveCloseTimerRef.current = window.setTimeout(() => {
      leaveCloseTimerRef.current = null;
      if (
        !pointerInsideRef.current &&
        !pinned &&
        !focusWithin &&
        openMenuCount === 0 &&
        !confirmation &&
        !tier2Confirm &&
        !needsOnboarding
      ) {
        setExpanded(false);
      }
    }, delay);
  }, [
    cancelLeaveClose,
    config?.collapse_delay_ms,
    pinned,
    focusWithin,
    openMenuCount,
    confirmation,
    tier2Confirm,
    needsOnboarding,
  ]);

  // Verse-style hover-to-open & leave-to-close (supports X11 native pointer bridge)
  const enterHover = useCallback(() => {
    pointerInsideRef.current = true;
    cancelLeaveClose();
    if (peekVisible && peekTimerRef.current !== null) {
      window.clearTimeout(peekTimerRef.current);
      peekTimerRef.current = null;
    }
    if (!expanded && hoverOpenTimerRef.current === null) {
      const delay = config?.hover_delay_ms ?? NOTCH_HOVER_OPEN_DELAY_MS;
      // Keep hover feeling snappy like Verse (cap default sluggishness only when unset)
      const effectiveDelay = config ? Math.min(delay, 220) : NOTCH_HOVER_OPEN_DELAY_MS;
      hoverOpenTimerRef.current = window.setTimeout(() => {
        hoverOpenTimerRef.current = null;
        if (pointerInsideRef.current) {
          setPeekVisible(false);
          setExpanded(true);
        }
      }, effectiveDelay);
    }
  }, [cancelLeaveClose, config, expanded, peekVisible]);

  const leaveHover = useCallback(
    (fromNative = false) => {
      if (!fromNative && nativeHoverRef.current) return;
      pointerInsideRef.current = false;
      if (hoverOpenTimerRef.current !== null) {
        window.clearTimeout(hoverOpenTimerRef.current);
        hoverOpenTimerRef.current = null;
      }
      if (peekVisible) {
        if (peekTimerRef.current !== null) window.clearTimeout(peekTimerRef.current);
        peekTimerRef.current = window.setTimeout(() => {
          peekTimerRef.current = null;
          if (!pointerInsideRef.current) setPeekVisible(false);
        }, 1200);
      }
      if (expanded && !pinned && !focusWithin && !openMenuCount && !confirmation && !tier2Confirm && !needsOnboarding) {
        scheduleLeaveClose();
      }
    },
    [
      expanded,
      pinned,
      focusWithin,
      openMenuCount,
      confirmation,
      tier2Confirm,
      needsOnboarding,
      peekVisible,
      scheduleLeaveClose,
    ],
  );

  enterHoverRef.current = enterHover;
  leaveHoverRef.current = leaveHover;
  tier2ConfirmRef.current = tier2Confirm;
  pinnedRef.current = pinned;
  focusWithinRef.current = focusWithin;
  openMenuCountRef.current = openMenuCount;
  hasApiKeyRef.current = Boolean(config?.has_api_key);
  liveConnectedRef.current = liveConnected;
  confirmationRef.current = confirmation;
  needsOnboardingRef.current = needsOnboarding;

  useEffect(() => {
    const offNative = window.yooNotch?.onNativeHover?.((inside) => {
      nativeHoverRef.current = inside;
      if (inside) {
        enterHoverRef.current();
      } else {
        leaveHoverRef.current(true);
      }
    });
    return () => {
      offNative?.();
    };
  }, []);

  // Mouse-wheel scroll on expanded header cycles tabs (Verse FloatingIsland pattern)
  const handleHeaderWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (needsOnboarding) return;
    const now = performance.now();
    if (now - lastWheelStepRef.current < 180) return;
    const delta = Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
    if (Math.abs(delta) < 4) return;
    lastWheelStepRef.current = now;
    setActiveTab((prev) => stepNotchTab(prev, delta > 0 ? 1 : -1));
  };

  // Subscribe to Brain event stream (/ws/events)
  useEffect(() => {
    let ws: WebSocket | null = null;
    let timer: number | null = null;
    let closed = false;

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(authWsUrl(WS_EVENTS));
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data as string);
          const eventKind = msg.type ?? msg.event;
          if (eventKind === "tier2_safety_confirm" && msg.id) {
            if (tier2TimeoutRef.current !== null) {
              window.clearTimeout(tier2TimeoutRef.current);
              tier2TimeoutRef.current = null;
            }
            if (hoverOpenTimerRef.current !== null) {
              window.clearTimeout(hoverOpenTimerRef.current);
              hoverOpenTimerRef.current = null;
            }
            if (leaveCloseTimerRef.current !== null) {
              window.clearTimeout(leaveCloseTimerRef.current);
              leaveCloseTimerRef.current = null;
            }
            const activeEl = document.activeElement as HTMLElement | null;
            if (activeEl && activeEl.matches("input, textarea, select")) {
              activeEl.blur();
            }
            const timeoutSec =
              typeof msg.timeout_seconds === "number" && msg.timeout_seconds > 0
                ? msg.timeout_seconds
                : 60;
            const nextTier2: Tier2SafetyConfirm = {
              id: String(msg.id),
              op: String(msg.op || "action"),
              target: String(msg.target || ""),
              reason: String(msg.reason || ""),
              risk_level: typeof msg.risk_level === "string" ? msg.risk_level : "high",
              window_title: typeof msg.window_title === "string" ? msg.window_title : undefined,
              timestamp_ms: typeof msg.timestamp_ms === "number" ? msg.timestamp_ms : Date.now(),
              timeout_seconds: timeoutSec,
            };
            tier2ResolvingRef.current = false;
            setTier2Resolving(false);
            setPeekVisible(false);
            setExpanded(true);
            setActiveTab("live");
            setTier2Confirm(nextTier2);
            // Rely on native hover polling for mouse-events on non-X11; only focus window.
            window.yooNotch?.focusWindow?.();
            tier2TimeoutRef.current = window.setTimeout(() => {
              tier2TimeoutRef.current = null;
              if (tier2ConfirmRef.current?.id === nextTier2.id) {
                setTier2Confirm((curr) => (curr && curr.id === nextTier2.id ? null : curr));
                if (canAutoCollapse()) {
                  setExpanded(false);
                }
              }
            }, timeoutSec * 1000);
          } else if (eventKind === "tier2_safety_resolved" && msg.id) {
            const resolvedId = String(msg.id);
            if (tier2ConfirmRef.current?.id === resolvedId) {
              clearTier2Confirm();
              if (canAutoCollapse()) {
                setExpanded(false);
              }
            }
          } else if (eventKind === "skills_changed" || eventKind === "lesson_updated") {
            setSkillsRefreshToken((n) => n + 1);
          } else if (eventKind === "action_step") {
            setSteps((prev) => [
              ...prev.slice(-24),
              {
                id: msg.id || `${Date.now()}-${Math.random()}`,
                stage: msg.stage || "act",
                message: msg.message || "",
                detail: msg.detail,
                timestamp_ms: msg.timestamp_ms || Date.now(),
              },
            ]);
          } else if (msg.type === "command_badge") {
            const nextBadge = msg.badge ?? null;
            setCommandBadge(nextBadge);
            if (nextBadge) {
              triggerPeek("Yoo Acting", String(nextBadge));
            }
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
            setPeekVisible(false);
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
            setActiveTab("live");
            setPeekVisible(false);
            setExpanded(true);
            if (msg.trailing_text) {
              pendingLiveTextRef.current = String(msg.trailing_text);
            }
            if (hasApiKeyRef.current) {
              setActivity("listening");
              setTranscripts((prev) => [
                ...prev.slice(-16),
                {
                  id: crypto.randomUUID(),
                  role: "system",
                  text: `Wake word "Yoo" detected (${msg.backend || "local"})`,
                },
              ]);
              void startLiveRef.current();
            } else {
              setActivity("idle");
              setTranscripts((prev) => [
                ...prev.slice(-16),
                {
                  id: crypto.randomUUID(),
                  role: "system",
                  text: 'Wake word "Yoo" detected — add a Gemini API key in Settings to start live voice.',
                },
              ]);
            }
          } else if (msg.type === "takeover" || msg.type === "killed") {
            setCommandBadge(null);
            setActivity(msg.type === "killed" ? "killed" : "idle");
            setConfirmation(null);
            clearTier2Confirm();
            triggerPeek(msg.type === "killed" ? "Halted" : "Takeover", msg.message || "Paused.");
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
  }, [triggerPeek, clearTier2Confirm, canAutoCollapse]);

  useEffect(() => {
    if (!expanded || activeTab !== "logs" || steps.length === 0) return;
    const el = feedScrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [steps, expanded, activeTab]);

  useEffect(() => {
    if (!expanded || activeTab !== "live" || transcripts.length === 0) return;
    const el = transcriptScrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [transcripts, expanded, activeTab]);

  useEffect(() => {
    const offToggle = window.yooNotch?.onToggleDrawer?.(() => {
      setPeekVisible(false);
      setExpanded((v) => !v);
    });
    const offKill = window.yooNotch?.onKillSwitch?.(() => {
      void triggerKillSwitch();
    });
    const reportShortcutFailures = (status: Record<string, boolean>) => {
      const failed = Object.entries(status)
        .filter(([, ok]) => !ok)
        .map(([accel]) => accel);
      if (failed.length > 0) {
        setTranscripts((prev) => [
          ...prev.slice(-16),
          {
            id: crypto.randomUUID(),
            role: "system",
            text: `Shortcut registration failed: ${failed.join(", ")}`,
          },
        ]);
      }
    };
    const offShortcuts = window.yooNotch?.onShortcutStatus?.(reportShortcutFailures);
    if (window.yooNotch?.getShortcutStatus) {
      void window.yooNotch.getShortcutStatus().then(reportShortcutFailures).catch(() => {});
    }
    return () => {
      offToggle?.();
      offKill?.();
      offShortcuts?.();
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
    const ws = new WebSocket(authWsUrl(WS_LIVE));
    ws.binaryType = "arraybuffer";
    liveWsRef.current = ws;

    ws.onopen = async () => {
      if (liveWsRef.current !== ws || ws.readyState !== WebSocket.OPEN) {
        engine.dispose();
        return;
      }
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
        if (liveWsRef.current !== ws || ws.readyState !== WebSocket.OPEN) {
          engine.dispose();
          return;
        }
        setMicAvailable(true);
      } catch {
        if (liveWsRef.current !== ws || ws.readyState !== WebSocket.OPEN) {
          engine.dispose();
          return;
        }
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
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(event.data as string) as Record<string, unknown>;
      } catch {
        return;
      }
      if (msg.type === "interrupted") {
        engine.flushPlayback();
      } else if (msg.type === "session_ready") {
        setLiveConnected(true);
        setActivity("listening");
      } else if (msg.type === "screen_share_state") {
        setScreenWatch(Boolean(msg.enabled));
      } else if (msg.type === "turn_complete") {
        setActivity(liveConnectedRef.current ? "listening" : "idle");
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
        if (!pinned && !pointerInsideRef.current) {
          scheduleLeaveClose();
        }
      } else if (msg.type === "notch_state") {
        setActivity(msg.state as NotchActivityState);
      } else if (msg.type === "transcript") {
        const role = (msg.role as TranscriptEntry["role"]) || "assistant";
        const text = typeof msg.text === "string" ? msg.text : String(msg.text ?? "");
        setTranscripts((prev) => {
          const last = prev[prev.length - 1];
          if (last && last.role === role && role !== "system") {
            return [...prev.slice(0, -1), { ...last, text: last.text + text }];
          }
          return [...prev.slice(-16), { id: crypto.randomUUID(), role, text }];
        });
      } else if (msg.type === "screen_preview" && msg.image_base64) {
        setScreenPreview(`data:image/jpeg;base64,${String(msg.image_base64)}`);
        if (typeof msg.active_window === "string") setActiveWindow(msg.active_window);
        setPreviewMeta({
          width: typeof msg.width === "number" ? msg.width : undefined,
          height: typeof msg.height === "number" ? msg.height : undefined,
          redacted: typeof msg.redacted_count === "number" ? msg.redacted_count : 0,
        });
      } else if (msg.type === "error") {
        setTranscripts((prev) => [
          ...prev.slice(-16),
          {
            id: crypto.randomUUID(),
            role: "system",
            text: typeof msg.message === "string" ? msg.message : "Live error",
          },
        ]);
      }
    };

    ws.onerror = () => {
      setTranscripts((prev) => [
        ...prev.slice(-16),
        { id: crypto.randomUUID(), role: "system", text: "Live voice connection error." },
      ]);
    };

    ws.onclose = () => {
      if (liveWsRef.current === ws) {
        stopLiveVoice("idle");
      }
    };
  }, [config?.has_api_key, pinned, scheduleLeaveClose, stopLiveVoice]);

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

  const pushSystemMessage = useCallback((text: string) => {
    setTranscripts((prev) => [...prev.slice(-16), { id: crypto.randomUUID(), role: "system", text }]);
  }, []);

  const triggerDemoReticle = async () => {
    try {
      const resp = await authFetch(`${BRAIN_HTTP}/api/demo-reticle`, { method: "POST" });
      if (!resp.ok) {
        pushSystemMessage(`Demo reticle failed (${resp.status}).`);
      }
    } catch {
      pushSystemMessage("Could not reach Brain server for demo reticle.");
    }
  };

  const switchMode = async (mode: ExecutionMode) => {
    try {
      const resp = await authFetch(`${BRAIN_HTTP}/api/mode`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ execution_mode: mode }),
      });
      if (!resp.ok) {
        pushSystemMessage(`Failed to switch mode (${resp.status}).`);
        return;
      }
      setConfig(await resp.json());
    } catch {
      pushSystemMessage("Could not reach Brain server to switch mode.");
    }
  };

  const togglePrivateMode = async () => {
    if (!config) return;
    const nextPrivate = !config.private_mode;
    try {
      const resp = await authFetch(`${BRAIN_HTTP}/api/mode`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ private_mode: nextPrivate }),
      });
      if (!resp.ok) {
        pushSystemMessage(`Failed to toggle private mode (${resp.status}).`);
        return;
      }
      setConfig(await resp.json());
      if (nextPrivate) {
        setScreenPreview(null);
        setScreenWatch(false);
      }
    } catch {
      pushSystemMessage("Could not reach Brain server to toggle private mode.");
    }
  };

  const toggleWakeWord = async () => {
    if (!config) return;
    try {
      const resp = await authFetch(`${BRAIN_HTTP}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ wake_word_enabled: !config.wake_word_enabled }),
      });
      if (!resp.ok) {
        pushSystemMessage(`Failed to toggle wake word (${resp.status}).`);
        return;
      }
      setConfig(await resp.json());
    } catch {
      pushSystemMessage("Could not reach Brain server to toggle wake word.");
    }
  };

  const selectVisionTarget = async (targetId: string) => {
    try {
      const resp = await authFetch(`${BRAIN_HTTP}/api/targets/select`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_id: targetId }),
      });
      if (!resp.ok) {
        pushSystemMessage(`Failed to select vision target (${resp.status}).`);
        return;
      }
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
    } catch {
      pushSystemMessage("Could not reach Brain server to select target.");
    }
  };

  const toggleOmniParserBoxes = async () => {
    if (!config) return;
    const nextBoxes = !config.show_omniparser_boxes;
    try {
      const resp = await authFetch(`${BRAIN_HTTP}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ show_omniparser_boxes: nextBoxes }),
      });
      if (!resp.ok) {
        pushSystemMessage(`Failed to toggle OmniParser boxes (${resp.status}).`);
        return;
      }
      const updated: PublicConfig = await resp.json();
      setConfig(updated);
      void refreshPreview(nextBoxes);
    } catch {
      pushSystemMessage("Could not reach Brain server to toggle OmniParser boxes.");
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
      const resp = await authFetch(`${BRAIN_HTTP}/api/command`, {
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
        if (data.demo) {
          setTranscripts((prev) => [
            ...prev.slice(-16),
            {
              id: crypto.randomUUID(),
              role: "system",
              text: "DEMO mode active — simulated stub only. Switch Provider Mode in Settings for live execution.",
            },
          ]);
        }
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
    try {
      const resp = await authFetch(`${BRAIN_HTTP}/api/confirm/${encodeURIComponent(actionId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved }),
      });
      if (!resp.ok) {
        pushSystemMessage(`Confirmation request failed (${resp.status}).`);
      }
    } catch {
      pushSystemMessage("Could not reach Brain server to send confirmation.");
    }
  };

  const handleTier2Resolve = useCallback(
    async (id: string, approved: boolean, source: "notch_click" | "notch_key") => {
      if (tier2ResolvingRef.current) return;
      tier2ResolvingRef.current = true;
      setTier2Resolving(true);
      try {
        const resp = await authFetch(`${BRAIN_HTTP}/api/safety/tier2/resolve`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id, approved, source }),
        });
        if (!resp.ok) {
          pushSystemMessage(`Tier 2 decision failed (${resp.status}).`);
        }
      } catch {
        pushSystemMessage("Could not reach Brain server for Tier 2 decision.");
      } finally {
        if (tier2ConfirmRef.current?.id === id) {
          clearTier2Confirm();
          if (canAutoCollapse()) {
            setExpanded(false);
          }
        } else {
          tier2ResolvingRef.current = false;
          setTier2Resolving(false);
        }
      }
    },
    [clearTier2Confirm, canAutoCollapse, pushSystemMessage],
  );

  // Keyboard shortcuts while Tier 2 Safety Confirmation Card is active:
  // Enter -> Approve, Escape -> Deny.
  // Do NOT override focused interactive controls or open dropdown menus.
  useEffect(() => {
    if (!tier2Confirm) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
      if (openMenuCountRef.current > 0) return;
      const target = e.target as HTMLElement | null;
      if (target && target.closest("button, input, textarea, select, [role='listbox'], [role='option']")) {
        return;
      }
      if (e.key === "Enter") {
        e.preventDefault();
        e.stopPropagation();
        void handleTier2Resolve(tier2Confirm.id, true, "notch_key");
      } else if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        void handleTier2Resolve(tier2Confirm.id, false, "notch_key");
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [tier2Confirm, handleTier2Resolve]);

  const handleMenuOpenChange = useCallback((open: boolean) => {
    setOpenMenuCount((count) => Math.max(0, count + (open ? 1 : -1)));
  }, []);

  const handleFocusCapture = () => {
    setFocusWithin(true);
    cancelLeaveClose();
  };

  const handleBlurCapture = (e: React.FocusEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      setFocusWithin(false);
      if (
        expanded &&
        !pinned &&
        !pointerInsideRef.current &&
        openMenuCount === 0 &&
        !confirmation &&
        !tier2Confirm &&
        !needsOnboarding
      ) {
        scheduleLeaveClose();
      }
    }
  };

  const springTransition = `width ${NOTCH_SPRING_DURATION_MS}ms ${NOTCH_SPRING_EASING}, height ${NOTCH_SPRING_DURATION_MS}ms ${NOTCH_SPRING_EASING}`;
  const shoulderTransition = `${springTransition}, left ${NOTCH_SPRING_DURATION_MS}ms ${NOTCH_SPRING_EASING}, right ${NOTCH_SPRING_DURATION_MS}ms ${NOTCH_SPRING_EASING}`;

  const shellBoxShadow = expanded
    ? `0 24px 60px -12px rgba(0, 0, 0, 0.86), inset 0 -1px 0 rgba(255, 255, 255, 0.14), 0 0 30px -6px ${accent}26`
    : presentation === "peek"
      ? `0 18px 40px -10px rgba(0, 0, 0, 0.80), inset 0 -1px 0 rgba(255, 255, 255, 0.12), 0 0 22px -6px ${accent}28`
      : `0 12px 30px -8px rgba(0, 0, 0, 0.72), inset 0 -1px 0 rgba(255, 255, 255, 0.11)`;

  const headerTabs: { id: NotchTab; label: string; icon: JSX.Element; count: number }[] = [
    { id: "live", label: "Live", icon: <Activity className="h-3.5 w-3.5" />, count: 0 },
    { id: "shelf", label: "Shelf", icon: <FolderOpen className="h-3.5 w-3.5" />, count: droppedFiles.length },
    { id: "logs", label: "Logs", icon: <ScrollText className="h-3.5 w-3.5" />, count: steps.length },
    { id: "settings", label: "Settings", icon: <Settings className="h-3.5 w-3.5" />, count: 0 },
  ];

  const compactLabel = commandBadge
    ? commandBadge
    : isCompactLive
      ? activity.charAt(0).toUpperCase() + activity.slice(1)
      : "Yoo";

  return (
    <div className="flex h-full w-full items-start justify-center bg-transparent select-none">
      {/* Outer Anchor — handles hover enter/leave cleanly across body & shoulders */}
      <div
        onMouseEnter={enterHover}
        onMouseLeave={() => leaveHover(false)}
        onMouseDownCapture={(e) => {
          const target = e.target as HTMLElement | null;
          if (target?.closest("input, textarea, select")) {
            window.yooNotch?.focusWindow?.();
          }
        }}
        onFocusCapture={handleFocusCapture}
        onBlurCapture={handleBlurCapture}
        className="relative flex items-start justify-center"
      >
        {/* Single Unified Morphing Notch Box (matches Verse FloatingIsland) */}
        <div
          ref={notchBoxRef}
          data-notch-box="true"
          className="relative flex items-start justify-center"
          style={{
            width: `${widthPx}px`,
            height: `${heightPx}px`,
            willChange: "width, height",
            transform: "translateZ(0)",
            transition: springTransition,
          }}
        >
          {/* Verse Concave Notch Shoulders ("ears") — flush against top bezel */}
          <svg
            aria-hidden="true"
            width={shoulderPx}
            height={shoulderPx}
            viewBox="0 0 16 16"
            className="yoo-notch-shoulder pointer-events-none absolute top-0 z-10"
            style={{
              left: `-${shoulderPx - 0.5}px`,
              transition: shoulderTransition,
            }}
          >
            <path d="M0,0 L16,0 L16,16 A16,16 0 0,0 0,0 Z" fill={NOTCH_FILL} />
          </svg>
          <svg
            aria-hidden="true"
            width={shoulderPx}
            height={shoulderPx}
            viewBox="0 0 16 16"
            className="yoo-notch-shoulder pointer-events-none absolute top-0 z-10"
            style={{
              right: `-${shoulderPx - 0.5}px`,
              transition: shoulderTransition,
            }}
          >
            <path d="M16,0 L0,0 L0,16 A16,16 0 0,1 16,0 Z" fill={NOTCH_FILL} />
          </svg>

          {/* Clipped Notch Body Surface */}
          <div
            ref={shellSurfaceRef}
            id="notch-surface"
            onClick={() => {
              if (!expanded) {
                setPeekVisible(false);
                setExpanded(true);
              }
            }}
            className="yoo-notch-shell relative h-full w-full overflow-hidden rounded-t-none"
            style={{
              backgroundColor: NOTCH_FILL,
              borderRadius: `0px 0px ${cornerRadiusPx}px ${cornerRadiusPx}px`,
              boxShadow: shellBoxShadow,
              transition: `border-radius ${NOTCH_SPRING_DURATION_MS}ms ${NOTCH_SPRING_EASING}, box-shadow 260ms ease-out`,
              willChange: "border-radius, box-shadow",
              transform: "translateZ(0)",
              backfaceVisibility: "hidden",
              cursor: expanded ? "default" : "pointer",
            }}
          >
            {/* Subtle Verse cursor-tracked inner specular sheen */}
            <div
              aria-hidden="true"
              className="yoo-notch-sheen pointer-events-none absolute inset-0 z-0"
            />

            {/* ── 1. COMPACT STATE (Hardware Notch Pill) ───────────────────────── */}
            <div
              role="button"
              tabIndex={presentation === "compact" ? 0 : -1}
              aria-label={`Expand Yoo notch (${compactLabel})`}
              onKeyDown={(e) => {
                if (presentation === "compact" && (e.key === "Enter" || e.key === " ")) {
                  e.preventDefault();
                  setPeekVisible(false);
                  setExpanded(true);
                }
              }}
              className={`yoo-notch-layer absolute inset-0 z-10 flex items-center justify-between gap-2.5 px-3 transition-[opacity,transform] ${
                presentation === "compact"
                  ? "pointer-events-auto translate-y-0 opacity-100 delay-[70ms] duration-[220ms] ease-out"
                  : "pointer-events-none -translate-y-1 opacity-0 duration-[120ms] ease-in"
              }`}
            >
              {/* Left: Accent Status Orb + Yoo Label / Date */}
              <div className="flex min-w-0 items-center gap-2">
                <div
                  className="flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-full border border-white/15"
                  style={{ backgroundColor: `${accent}22` }}
                >
                  <span
                    className="h-2 w-2 rounded-full transition-colors duration-200"
                    style={{
                      backgroundColor: accent,
                      boxShadow: `0 0 8px ${accent}`,
                    }}
                  />
                </div>
                <span className="truncate text-[11.5px] font-semibold tracking-tight text-white/90">
                  {compactLabel}
                </span>
                {config?.provider_mode === "demo" && (
                  <span
                    title="Demo provider mode active — commands return simulated stubs"
                    className="shrink-0 rounded border border-white/20 bg-white/[0.08] px-1 py-[1px] font-mono text-[8.5px] font-semibold uppercase tracking-wider text-white/75"
                  >
                    DEMO
                  </span>
                )}
                {!isCompactLive && (
                  <span className="shrink-0 text-[10.5px] font-medium text-white/40">
                    {clock.dateLabel}
                  </span>
                )}
              </div>

              {/* Right: Tabular Clock + Live Eq Bars (+ Kill btn when live) */}
              <div className="flex shrink-0 items-center gap-2.5">
                <span className="text-[11px] font-semibold tabular-nums tracking-tight text-white/70">
                  {clock.time}
                </span>

                <NotchWaveform
                  active={
                    liveConnected ||
                    activity === "acting" ||
                    activity === "speaking" ||
                    Boolean(config?.wake_word_enabled)
                  }
                  level={audioLevel}
                  state={activity !== "idle" ? activity : config?.wake_word_enabled ? "listening" : "idle"}
                  bars={4}
                  accentColor={accent}
                />

                {isCompactLive && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void triggerKillSwitch();
                    }}
                    title="Stop (Ctrl+Shift+Esc)"
                    aria-label="Stop agent (Ctrl+Shift+Esc)"
                    className="rounded-full bg-red-500/20 p-1 text-red-400 transition-colors hover:bg-red-500/30"
                  >
                    <Square className="h-2.5 w-2.5 fill-current" />
                  </button>
                )}
              </div>
            </div>

            {/* ── 2. PEEK ALERT STATE (Verse Intermediate Banner) ─────────────── */}
            <div
              className={`yoo-notch-layer absolute inset-0 z-10 flex flex-col justify-center gap-1.5 px-3.5 py-2 transition-[opacity,transform] ${
                presentation === "peek"
                  ? "pointer-events-auto translate-y-0 opacity-100 delay-[60ms] duration-[220ms] ease-out"
                  : "pointer-events-none -translate-y-1.5 opacity-0 duration-[120ms] ease-in"
              }`}
            >
              <div className="flex items-center justify-between gap-2.5">
                <div className="flex min-w-0 items-center gap-2.5">
                  <div
                    className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-white/15"
                    style={{ backgroundColor: `${accent}24` }}
                  >
                    <NotchWaveform active level={audioLevel} state={activity} bars={3} accentColor={accent} />
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span
                        className="rounded-full px-1.5 py-[1px] text-[9px] font-bold uppercase tracking-wider text-black"
                        style={{ backgroundColor: accent }}
                      >
                        {peekTitle || "Yoo"}
                      </span>
                      <span className="text-[10px] tabular-nums text-white/45">{clock.time}</span>
                    </div>
                    <p className="mt-0.5 truncate text-[11.5px] font-semibold text-white/95">
                      {peekSubtitle || commandBadge || "Active"}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setPeekVisible(false);
                  }}
                  title="Dismiss"
                  className="shrink-0 rounded-full p-1 text-white/40 transition-colors hover:bg-white/10 hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="h-[2px] w-full overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full w-full rounded-full opacity-80"
                  style={{ backgroundColor: accent }}
                />
              </div>
            </div>

            {/* ── 3. EXPANDED STATE (Verse Tabbed Panel) ──────────────────────── */}
            <div
              onClick={(e) => e.stopPropagation()}
              className={`yoo-notch-layer absolute inset-0 z-10 flex flex-col justify-between px-3.5 pb-3 pt-[18px] transition-[opacity,transform] ${
                presentation === "expanded"
                  ? "pointer-events-auto translate-y-0 opacity-100 delay-[70ms] duration-[240ms] ease-out"
                  : "pointer-events-none -translate-y-2 opacity-0 duration-[120ms] ease-in"
              }`}
            >
              {/* Subtle Verse Top Bezel Handle (click to collapse) */}
              <button
                type="button"
                aria-label="Collapse notch"
                onClick={() => {
                  setPinned(false);
                  setExpanded(false);
                }}
                className="absolute left-1/2 top-[7px] h-[3px] w-10 -translate-x-1/2 rounded-full bg-white/15 transition-colors hover:bg-white/30"
              />

              {/* Header Row: Pill Tabs + Quick Actions (mouse wheel cycles tabs) */}
              <div
                onWheel={handleHeaderWheel}
                className="flex h-9 shrink-0 items-center justify-between gap-2 border-b border-white/10 pb-2"
              >
                <nav role="tablist" className="flex min-w-0 items-center gap-1" aria-label="Notch sections">
                  {headerTabs.map((t) => {
                    const isActive = activeTab === t.id;
                    return (
                      <button
                        key={t.id}
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        aria-label={t.label}
                        onClick={() => setActiveTab(t.id)}
                        title={t.label}
                        className={`flex h-7 items-center gap-1.5 rounded-full px-2.5 text-[11px] font-semibold transition-colors ${
                          isActive
                            ? "bg-white/15 text-white shadow-sm"
                            : "text-white/45 hover:bg-white/[0.06] hover:text-white/80"
                        }`}
                      >
                        <span style={isActive ? { color: accent } : undefined}>{t.icon}</span>
                        {isActive && <span>{t.label}</span>}
                        {t.count > 0 && (
                          <span className="rounded-full bg-white/15 px-1.5 font-mono text-[9px] text-white/80">
                            {t.count}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </nav>

                <div className="flex shrink-0 items-center gap-1">
                  {config?.provider_mode === "demo" && (
                    <span
                      title="Demo provider mode active — commands return simulated stubs"
                      className="mr-0.5 shrink-0 rounded border border-white/20 bg-white/[0.08] px-1.5 py-[2px] font-mono text-[9px] font-semibold uppercase tracking-wider text-white/75"
                    >
                      DEMO
                    </span>
                  )}
                  {config && !needsOnboarding && (
                    <div className="mr-0.5 w-[104px]">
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

                  <span className="mr-0.5 hidden text-[10.5px] font-semibold tabular-nums text-white/45 sm:inline">
                    {clock.time}
                  </span>

                  <button
                    type="button"
                    onClick={() => void toggleWakeWord()}
                    title={
                      config?.wake_word_enabled
                        ? 'Wake word "Yoo" ON (listening locally)'
                        : 'Wake word "Yoo" OFF'
                    }
                    className={`rounded-full p-1.5 transition-colors ${
                      config?.wake_word_enabled
                        ? "bg-emerald-500/15 text-emerald-400"
                        : "text-white/45 hover:bg-white/10 hover:text-white"
                    }`}
                  >
                    <AudioLines className="h-3.5 w-3.5" />
                  </button>

                  <button
                    type="button"
                    onClick={() => void togglePrivateMode()}
                    title={config?.private_mode ? "Private Mode ON (capture paused)" : "Enable Private Mode"}
                    className={`rounded-full p-1.5 transition-colors ${
                      config?.private_mode
                        ? "bg-sky-500/20 text-sky-400"
                        : "text-white/45 hover:bg-white/10 hover:text-white"
                    }`}
                  >
                    {config?.private_mode ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                  </button>

                  <button
                    type="button"
                    onClick={() => setPinned((v) => !v)}
                    title={pinned ? "Unpin notch (auto-close on leave)" : "Pin notch open"}
                    className={`rounded-full p-1.5 transition-colors ${
                      pinned ? "bg-white/20 text-white" : "text-white/45 hover:bg-white/10 hover:text-white"
                    }`}
                    style={pinned ? { color: accent } : undefined}
                  >
                    {pinned ? <Pin className="h-3.5 w-3.5" /> : <PinOff className="h-3.5 w-3.5" />}
                  </button>

                  <button
                    type="button"
                    onClick={() => void triggerKillSwitch()}
                    title="Kill Switch (Ctrl+Shift+Esc)"
                    aria-label="Kill switch (Ctrl+Shift+Esc)"
                    className="rounded-full p-1.5 text-red-400 transition-colors hover:bg-red-500/15"
                  >
                    <OctagonAlert className="h-3.5 w-3.5" />
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setPinned(false);
                      setExpanded(false);
                    }}
                    title="Collapse Notch"
                    className="rounded-full p-1.5 text-white/45 transition-colors hover:bg-white/10 hover:text-white"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>

                  {window.yooNotch && (
                    <button
                      type="button"
                      onClick={() => window.yooNotch?.quit()}
                      title="Quit Yoo"
                      className="rounded-full p-1.5 text-white/45 transition-colors hover:bg-red-500/15 hover:text-red-300"
                    >
                      <Power className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>

              {/* Tier 2 Safety Confirmation Card (always visible above tab body when active) */}
              <AnimatePresence>
                {tier2Confirm && (
                  <Tier2SafetyCard
                    pending={tier2Confirm}
                    resolving={tier2Resolving}
                    onResolve={(id, approved, source) => void handleTier2Resolve(id, approved, source)}
                  />
                )}
              </AnimatePresence>

              {/* Tab Body */}
              <div role="tabpanel" className="min-h-0 flex-1 pt-2">
                <ErrorBoundary compact label={needsOnboarding ? "Onboarding" : activeTab}>
                {needsOnboarding && config ? (
                  <OnboardingPanel
                    brainUrl={BRAIN_HTTP}
                    onComplete={(updated, runDemo) => {
                      setConfig(updated);
                      setActiveTab("live");
                      if (runDemo) {
                        void triggerDemoReticle();
                      }
                    }}
                  />
                ) : activeTab === "settings" && config ? (
                  <SettingsPanel
                    brainUrl={BRAIN_HTTP}
                    config={config}
                    activeRect={targets?.active_rect ?? null}
                    skillsRefreshToken={skillsRefreshToken}
                    onSaved={(updated) => setConfig(updated)}
                    onDone={() => setActiveTab("live")}
                    onMenuOpenChange={handleMenuOpenChange}
                  />
                ) : activeTab === "shelf" ? (
                  <div className="h-full">
                    <DropShelf
                      brainUrl={BRAIN_HTTP}
                      files={droppedFiles}
                      fullWidth
                      onAdded={(f) => setDroppedFiles((prev) => [...prev, f])}
                      onRemoved={(id) => setDroppedFiles((prev) => prev.filter((x) => x.id !== id))}
                    />
                  </div>
                ) : activeTab === "logs" ? (
                  <div className="flex h-full flex-col gap-2">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[10px] uppercase tracking-wider text-white/45">
                        Execution Trace (Observe → Decide → Act → Verify)
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => void triggerDemoReticle()}
                          className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-[10px] font-semibold text-amber-300 transition-colors hover:bg-amber-500/25"
                        >
                          <Crosshair className="h-3 w-3" />
                          Test Reticle
                        </button>
                        {steps.length > 0 && (
                          <button
                            type="button"
                            onClick={() => setSteps([])}
                            className="text-[10px] text-white/45 hover:text-white"
                          >
                            Clear
                          </button>
                        )}
                      </div>
                    </div>
                    <div ref={feedScrollRef} className="notch-scroll flex-1 space-y-1.5 overflow-y-auto rounded-2xl bg-white/[0.03] p-2.5 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.07)]">
                      {steps.length === 0 ? (
                        <p className="text-xs text-white/45">
                          No actions executed yet. Switch to Live or run a Dry-Run command to inspect steps here.
                        </p>
                      ) : (
                        steps.map((s) => {
                          const ver = s.detail?.verification;
                          const stageTone =
                            s.stage === "verify" && ver
                              ? ver.method === "simulated"
                                ? "bg-amber-500/20 text-amber-300"
                                : ver.verified
                                  ? "bg-emerald-500/20 text-emerald-300"
                                  : "bg-rose-500/20 text-rose-300"
                              : "bg-white/10 text-zinc-300";
                          return (
                            <div key={s.id} className="space-y-0.5 font-mono text-[11px] text-zinc-200">
                              <div className="flex items-start gap-2">
                                <span className={`shrink-0 rounded-md px-1.5 py-0.5 text-[9px] uppercase ${stageTone}`}>
                                  {s.stage}
                                </span>
                                <span className="break-words text-zinc-300">{s.message}</span>
                              </div>
                              {ver?.before_summary && ver?.after_summary && (
                                <div className="pl-12 text-[10px] text-zinc-500">
                                  {ver.before_summary.active_window || "?"} ({ver.before_summary.element_count ?? 0} els) →{" "}
                                  {ver.after_summary.active_window || "?"} ({ver.after_summary.element_count ?? 0} els)
                                </div>
                              )}
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>
                ) : (
                  /* LIVE TAB */
                  <div className="flex h-full flex-col justify-between gap-2">
                    {/* Vision Target Lock Bar + OmniParser Toggle */}
                    <div className="flex items-center justify-between gap-1.5">
                      <div className="flex min-w-0 flex-1 items-center gap-1.5">
                        <span className="shrink-0 font-mono text-[10px] uppercase tracking-wider text-white/45">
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
                          className="rounded-lg bg-white/[0.06] p-1 text-white/55 transition-colors hover:bg-white/12 hover:text-white disabled:opacity-50"
                        >
                          <RefreshCw className={`h-3 w-3 ${loadingTargets ? "animate-spin" : ""}`} />
                        </button>
                      </div>

                      <button
                        type="button"
                        disabled={config?.private_mode || loadingPreview}
                        onClick={() => void toggleOmniParserBoxes()}
                        title="Show OmniParser v2 Set-of-Mark numbered boxes [0], [1], [2]"
                        className={`inline-flex shrink-0 items-center gap-1 rounded-full px-2.5 py-0.5 text-[10px] font-semibold transition-colors disabled:opacity-40 ${
                          config?.show_omniparser_boxes
                            ? "bg-emerald-500/20 text-emerald-300 shadow-[inset_0_0_0_1px_rgba(52,211,153,0.45)]"
                            : "bg-white/[0.06] text-white/75 hover:bg-white/12"
                        }`}
                      >
                        {loadingPreview ? (
                          <Loader2 className="h-3 w-3 animate-spin" />
                        ) : (
                          <ScanEye className="h-3 w-3" />
                        )}
                        OmniParser Boxes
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
                          className="flex items-center justify-between gap-2 rounded-2xl bg-amber-500/15 px-2.5 py-1.5 text-[11px] shadow-[inset_0_0_0_1px_rgba(251,191,36,0.35)]"
                        >
                          <div className="flex min-w-0 items-center gap-1.5 text-amber-200">
                            <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                            <span className="truncate font-mono">{confirmation.summary}</span>
                          </div>
                          <div className="flex shrink-0 items-center gap-1">
                            <button
                              type="button"
                              onClick={() => void handleConfirmDecision(confirmation.action_id, true)}
                              className="inline-flex items-center gap-0.5 rounded-full bg-emerald-400 px-2.5 py-0.5 text-[10px] font-semibold text-black"
                            >
                              <Check className="h-3 w-3" />
                              Approve
                            </button>
                            <button
                              type="button"
                              onClick={() => void handleConfirmDecision(confirmation.action_id, false)}
                              className="inline-flex items-center gap-0.5 rounded-full bg-white/10 px-2.5 py-0.5 text-[10px] text-white/85"
                            >
                              <X className="h-3 w-3" />
                              Deny
                            </button>
                          </div>
                        </motion.div>
                      )}
                    </AnimatePresence>

                    {/* Context Strip: Preview Thumbnail + Window Meta + Voice Controls */}
                    <div className="flex items-center justify-between gap-2.5 rounded-2xl bg-white/[0.04] p-2 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.07)]">
                      <div className="flex min-w-0 items-center gap-2.5">
                        {config?.private_mode ? (
                          <div className="flex aspect-video w-24 shrink-0 items-center justify-center rounded-xl bg-sky-500/12 text-sky-300">
                            <EyeOff className="h-4 w-4" />
                          </div>
                        ) : screenPreview ? (
                          <button
                            type="button"
                            onClick={() => setPreviewZoomed((v) => !v)}
                            title={previewZoomed ? "Minimize preview" : "Inspect preview / OmniParser boxes"}
                            className={`shrink-0 overflow-hidden rounded-xl bg-black transition-transform hover:scale-[1.02] ${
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
                          <div className="flex aspect-video w-24 shrink-0 items-center justify-center rounded-xl bg-white/[0.05] text-white/40">
                            <Monitor className="h-4 w-4" />
                          </div>
                        )}

                        <div className="min-w-0">
                          <div className="truncate text-xs font-semibold text-white/95">
                            {config?.private_mode
                              ? "Capture paused (Private)"
                              : targets?.active_rect.label || activeWindow}
                          </div>
                          <div className="font-mono text-[10px] text-white/45">
                            {config?.private_mode
                              ? "No frames captured or streamed"
                              : screenPreview && previewMeta.width
                                ? `${previewMeta.width}×${previewMeta.height}${
                                    previewMeta.elements !== undefined ? ` · ${previewMeta.elements} boxes` : ""
                                  }${previewMeta.redacted ? ` · ${previewMeta.redacted} redacted` : ""}`
                                : targets?.active_rect
                                  ? `${targets.active_rect.width}×${targets.active_rect.height} @ (${targets.active_rect.left},${targets.active_rect.top})`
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
                          className={`rounded-full p-2 transition-colors disabled:opacity-40 ${
                            screenWatch
                              ? "bg-sky-500/20 text-sky-300"
                              : "bg-white/[0.06] text-white/70 hover:bg-white/12 hover:text-white"
                          }`}
                        >
                          {screenWatch ? <Monitor className="h-3.5 w-3.5" /> : <MonitorOff className="h-3.5 w-3.5" />}
                        </button>

                        <button
                          type="button"
                          onClick={toggleLiveVoice}
                          className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[11px] font-semibold transition-transform active:scale-95 ${
                            liveConnected
                              ? "bg-emerald-400 text-black hover:bg-emerald-300"
                              : "bg-white/[0.1] text-white hover:bg-white/[0.16]"
                          }`}
                          style={
                            liveConnected ? { boxShadow: `0 0 16px ${accent}55` } : undefined
                          }
                        >
                          {micAvailable ? <Mic className="h-3.5 w-3.5" /> : <MicOff className="h-3.5 w-3.5" />}
                          {liveConnected ? "Live On" : "Talk"}
                        </button>
                      </div>
                    </div>

                    {/* Live Transcript + Voice Waveform */}
                    <div className="flex min-h-0 flex-1 flex-col rounded-2xl bg-white/[0.03] p-2.5 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.06)]">
                      <div className="mb-1.5 flex items-center justify-between border-b border-white/[0.06] pb-1.5">
                        <div className="flex min-w-0 items-center gap-2">
                          <NotchWaveform
                            active={liveConnected || activity === "acting" || activity === "speaking"}
                            level={audioLevel}
                            state={activity}
                            bars={6}
                            accentColor={accent}
                          />
                          <span className="truncate font-mono text-[10px] text-white/50">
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
                            className="shrink-0 text-[10px] text-white/45 hover:text-white"
                          >
                            Clear
                          </button>
                        )}
                      </div>

                      <div ref={transcriptScrollRef} className="notch-scroll flex-1 space-y-1.5 overflow-y-auto">
                        {transcripts.length === 0 ? (
                          <div className="flex h-full items-center justify-between gap-3">
                            <p className="text-[11px] leading-relaxed text-white/55">
                              Say <span className="font-semibold text-emerald-300">&ldquo;Yoo&hellip;&rdquo;</span>{" "}
                              hands-free, click <span className="font-semibold text-white/90">Talk</span>, or type below.
                            </p>
                            <button
                              type="button"
                              onClick={() => void triggerDemoReticle()}
                              className="inline-flex shrink-0 items-center gap-1 rounded-full bg-amber-500/15 px-2.5 py-1 text-[11px] font-semibold text-amber-300 transition-colors hover:bg-amber-500/25"
                            >
                              <Crosshair className="h-3 w-3" />
                              Dry-Run Demo
                            </button>
                          </div>
                        ) : (
                          transcripts.map((t) => (
                            <div
                              key={t.id}
                              className={`rounded-xl px-2.5 py-1.5 text-[11px] ${
                                t.role === "user"
                                  ? "bg-emerald-500/12 text-emerald-200"
                                  : t.role === "system"
                                    ? "bg-amber-500/12 text-amber-200"
                                    : "bg-white/[0.06] text-zinc-100"
                              }`}
                            >
                              <span className="mr-1.5 font-mono text-[9px] uppercase text-white/45">
                                {t.role}:
                              </span>
                              {t.text}
                            </div>
                          ))
                        )}
                      </div>
                    </div>

                    {/* Command Input */}
                    <form onSubmit={handleRunCommand} className="flex items-center gap-1.5">
                      <input
                        type="text"
                        aria-label="Command input"
                        value={inputText}
                        onChange={(e) => setInputText(e.target.value)}
                        placeholder={
                          liveConnected
                            ? "Speak or type to Gemini Live..."
                            : `Command Yoo (${config?.execution_mode.replace("_", "-") ?? "dry-run"})...`
                        }
                        className="flex-1 rounded-full bg-white/[0.06] px-3.5 py-1.5 text-xs text-white placeholder-white/40 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] focus:outline-none focus:shadow-[inset_0_0_0_1px_rgba(52,211,153,0.5)]"
                      />
                      <button
                        type="submit"
                        disabled={runningCommand}
                        aria-label="Run command"
                        className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-400 text-black transition-transform hover:bg-emerald-300 active:scale-95 disabled:opacity-60"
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
                </ErrorBoundary>
              </div>

              {/* Collapsible Latency HUD (polls only while expanded) */}
              {!needsOnboarding && (
                <LatencyHud
                  brainUrl={BRAIN_HTTP}
                  expanded={expanded}
                  open={latencyHudOpen}
                  onToggle={() => setLatencyHudOpen((v) => !v)}
                  transportMode={config?.transport_mode}
                />
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
