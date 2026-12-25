import { authWsUrl } from "../lib/brainAuth";
import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import type { ReticleEvent } from "../types";

interface ReticleOverlayProps {
  wsEventsUrl: string;
}

const MODE_COLORS: Record<string, { border: string; bg: string; dot: string; tag: string }> = {
  dry_run: {
    border: "rgba(245, 158, 11, 0.92)",
    bg: "rgba(245, 158, 11, 0.14)",
    dot: "#f59e0b",
    tag: "DRY-RUN",
  },
  background: {
    border: "rgba(56, 189, 248, 0.92)",
    bg: "rgba(56, 189, 248, 0.14)",
    dot: "#38bdf8",
    tag: "BG",
  },
  drive: {
    border: "rgba(16, 185, 129, 0.95)",
    bg: "rgba(16, 185, 129, 0.14)",
    dot: "#10b981",
    tag: "DRIVE",
  },
  guide: {
    border: "rgba(59, 130, 246, 0.95)",
    bg: "rgba(59, 130, 246, 0.16)",
    dot: "#3b82f6",
    tag: "GUIDE",
  },
};

function cleanLabel(rawLabel: string, tag: string): string {
  const cleaned = rawLabel
    .replace(/^(DRY-RUN(?:\s+DEMO)?|BACKGROUND|BG|DRIVE|GUIDE)\s*[:·-]\s*/i, "")
    .trim();
  if (!cleaned || cleaned.toUpperCase() === tag) {
    return "";
  }
  return cleaned;
}

export function ReticleOverlay({ wsEventsUrl }: ReticleOverlayProps) {
  const [reticles, setReticles] = useState<ReticleEvent[]>([]);
  const timersRef = useRef<Set<number>>(new Set());

  useEffect(() => {
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    let closed = false;

    const clearAllReticleTimers = () => {
      for (const tid of timersRef.current) {
        window.clearTimeout(tid);
      }
      timersRef.current.clear();
    };

    const connect = () => {
      if (closed) return;
      ws = new WebSocket(authWsUrl(wsEventsUrl));
      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data as string);
          if (msg.type === "reticle") {
            const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
            const item: ReticleEvent = {
              id,
              mode: msg.mode || "dry_run",
              x: Number(msg.x || 0),
              y: Number(msg.y || 0),
              bbox: msg.bbox || { left: 0, top: 0, width: 64, height: 32 },
              label: String(msg.label || "Target"),
              duration_ms: Number(msg.duration_ms || 900),
            };
            setReticles((prev) => [...prev.slice(-4), item]);
            const tid = window.setTimeout(() => {
              timersRef.current.delete(tid);
              setReticles((prev) => prev.filter((r) => r.id !== id));
            }, item.duration_ms);
            timersRef.current.add(tid);
          } else if (msg.type === "killed" || msg.type === "takeover") {
            clearAllReticleTimers();
            setReticles([]);
          }
        } catch {
          // Ignore malformed event
        }
      };
      ws.onclose = () => {
        if (!closed) {
          reconnectTimer = window.setTimeout(connect, 1500);
        }
      };
    };

    connect();
    return () => {
      closed = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      clearAllReticleTimers();
      ws?.close();
    };
  }, [wsEventsUrl]);

  const params = typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
  const originX = Number(params?.get("originX") || 0);
  const originY = Number(params?.get("originY") || 0);
  const dpr = Number(params?.get("scale") || 0) || (typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1);
  const winW = typeof window !== "undefined" ? window.innerWidth : 1920;
  const winH = typeof window !== "undefined" ? window.innerHeight : 1080;
  const maxPillLeft = Math.max(12, winW - 320);

  return (
    <div className="pointer-events-none fixed inset-0 overflow-hidden bg-transparent">
      <AnimatePresence>
        {reticles.map((r) => {
          const globalPointX = r.x / dpr;
          const globalPointY = r.y / dpr;
          const onThisDisplay =
            globalPointX >= originX &&
            globalPointX < originX + winW &&
            globalPointY >= originY &&
            globalPointY < originY + winH;
          if (!onThisDisplay) {
            return null;
          }

          const style = MODE_COLORS[r.mode] || MODE_COLORS.dry_run;
          const left = (r.bbox.left ?? r.x - 32) / dpr - originX;
          const top = (r.bbox.top ?? r.y - 16) / dpr - originY;
          const width = Math.max(24, (r.bbox.width || 64) / dpr);
          const height = Math.max(20, (r.bbox.height || 32) / dpr);
          const labelText = cleanLabel(r.label, style.tag);

          return (
            <motion.div
              key={r.id}
              initial={{ opacity: 0, scale: 0.92 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.96 }}
              transition={{ duration: 0.16, ease: "easeOut" }}
              style={{
                position: "fixed",
                left,
                top,
                width,
                height,
              }}
            >
              {/* Bounding Box + Centered Crosshair */}
              <div
                style={{
                  border: `1.5px solid ${style.border}`,
                  backgroundColor: style.bg,
                  borderRadius: 10,
                  boxShadow: `0 0 24px ${style.bg}`,
                }}
                className="relative flex h-full w-full items-center justify-center"
              >
                <motion.span
                  animate={{ scale: [1, 1.35, 1] }}
                  transition={{ duration: 0.6, repeat: Infinity, ease: "easeInOut" }}
                  style={{
                    width: 10,
                    height: 10,
                    borderRadius: 9999,
                    backgroundColor: style.dot,
                    boxShadow: `0 0 14px ${style.dot}`,
                  }}
                />
              </div>

              {/* Clamped Label Pill */}
              <div
                style={{
                  position: "fixed",
                  left: Math.min(maxPillLeft, Math.max(12, left)),
                  top: Math.max(48, Math.min(winH - 36, top - 30)),
                }}
                className="flex items-center gap-1.5 rounded-full border border-white/15 bg-black/95 px-2.5 py-0.5 font-mono text-[11px] text-zinc-100 shadow-lg"
              >
                <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ backgroundColor: style.dot }} />
                <span className="font-semibold text-zinc-200">{style.tag}</span>
                {labelText && <span className="max-w-[300px] truncate text-zinc-300">{labelText}</span>}
              </div>
            </motion.div>
          );
        })}
      </AnimatePresence>
    </div>
  );
}
