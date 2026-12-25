import { authFetch } from "../lib/brainAuth";
import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ChevronDown, ChevronUp } from "lucide-react";
import type { LatencyStageStats, TelemetryLatencyResponse } from "../types";

interface LatencyHudProps {
  brainUrl: string;
  expanded: boolean;
  open: boolean;
  onToggle: () => void;
  transportMode?: string;
  pollIntervalMs?: number;
}

const DASH = "\u2014";

const STAGES: { label: string; key: string }[] = [
  { label: "diff", key: "capture_diff_ms" },
  { label: "som", key: "ground_lookup_ms" },
  { label: "guard", key: "tier1_guard_ms" },
  { label: "act", key: "actuate_ms" },
  { label: "e2e", key: "e2e_turn_ms" },
];

function formatMs(value: number | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return DASH;
  if (value >= 100) return `${Math.round(value)}ms`;
  if (value >= 10) return `${value.toFixed(0)}ms`;
  return `${value.toFixed(1)}ms`;
}

export function LatencyHud({
  brainUrl,
  expanded,
  open,
  onToggle,
  transportMode,
  pollIntervalMs = 2000,
}: LatencyHudProps) {
  const [stages, setStages] = useState<Record<string, LatencyStageStats> | null>(null);
  const [serverTransportMode, setServerTransportMode] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);

  // Zero idle polling: only poll GET /api/telemetry/latency while the notch is expanded.
  useEffect(() => {
    if (!expanded) return;

    let cancelled = false;
    let activeController: AbortController | null = null;

    const fetchLatency = async () => {
      activeController?.abort();
      const controller = new AbortController();
      activeController = controller;
      try {
        const resp = await authFetch(`${brainUrl}/api/telemetry/latency`, {
          signal: controller.signal,
        });
        if (!resp.ok) {
          if (!cancelled) {
            setOffline(true);
            setStages(null);
          }
          return;
        }
        const data: TelemetryLatencyResponse = await resp.json();
        if (cancelled) return;
        if (data && data.available !== false && data.stages && typeof data.stages === "object") {
          setStages(data.stages);
          setOffline(false);
        } else {
          setStages(null);
          setOffline(true);
        }
        if (typeof data?.transport_mode === "string" && data.transport_mode.trim()) {
          setServerTransportMode(data.transport_mode.trim());
        } else {
          setServerTransportMode(null);
        }
      } catch (err) {
        if ((err as { name?: string })?.name === "AbortError") return;
        if (!cancelled) {
          setOffline(true);
          setStages(null);
        }
      }
    };

    void fetchLatency();
    const timer = window.setInterval(() => {
      void fetchLatency();
    }, pollIntervalMs);

    return () => {
      cancelled = true;
      activeController?.abort();
      window.clearInterval(timer);
    };
  }, [brainUrl, expanded, pollIntervalMs]);

  const activeTransport = serverTransportMode || transportMode || DASH;
  const e2eP50 = !offline ? formatMs(stages?.e2e_turn_ms?.p50_ms) : DASH;

  return (
    <div className="mt-1.5 shrink-0 border-t border-white/[0.08] pt-1.5">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 rounded-lg px-1.5 py-0.5 font-mono text-[9.5px] text-white/45 transition-colors hover:bg-white/[0.04] hover:text-white/75"
      >
        <div className="flex min-w-0 items-center gap-2">
          <span className="uppercase tracking-wider">Latency</span>
          <span className="rounded border border-white/[0.12] bg-white/[0.04] px-1.5 py-[0.5px] text-[8.5px] uppercase tracking-wider text-white/60">
            {activeTransport}
          </span>
        </div>
        <div className="flex shrink-0 items-center gap-2 tabular-nums">
          <span className="text-white/50">e2e {e2eP50}</span>
          {open ? <ChevronUp className="h-3 w-3 text-white/45" /> : <ChevronDown className="h-3 w-3 text-white/45" />}
        </div>
      </button>

      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: -2 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -2 }}
            transition={{ duration: 0.14, ease: "easeOut" }}
            className="mt-1 grid grid-cols-5 gap-1 rounded-xl bg-white/[0.03] px-2 py-1.5 font-mono tabular-nums shadow-[inset_0_0_0_1px_rgba(255,255,255,0.06)]"
          >
            {STAGES.map(({ label, key }) => {
              const stat = !offline ? stages?.[key] : undefined;
              return (
                <div key={key} className="flex min-w-0 flex-col items-start">
                  <span className="text-[8.5px] uppercase tracking-wider text-white/35">{label}</span>
                  <div className="flex w-full items-baseline justify-between gap-1 text-[9.5px]">
                    <span className="text-white/80">{formatMs(stat?.p50_ms)}</span>
                    <span className="text-[8.5px] text-white/40">{formatMs(stat?.p95_ms)}</span>
                  </div>
                </div>
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
