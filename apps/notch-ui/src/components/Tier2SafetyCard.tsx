import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Check, ShieldAlert, X } from "lucide-react";
import type { Tier2SafetyConfirm } from "../types";

interface Tier2SafetyCardProps {
  pending: Tier2SafetyConfirm;
  resolving: boolean;
  onResolve: (id: string, approved: boolean, source: "notch_click" | "notch_key") => void;
}

const DEFAULT_TIMEOUT_SECONDS = 60;

export function Tier2SafetyCard({ pending, resolving, onResolve }: Tier2SafetyCardProps) {
  const timeoutSec = Math.max(1, Math.round(pending.timeout_seconds ?? DEFAULT_TIMEOUT_SECONDS));
  const [remainingSec, setRemainingSec] = useState<number>(timeoutSec);

  useEffect(() => {
    const startMs = pending.timestamp_ms ?? Date.now();
    const deadlineMs = startMs + timeoutSec * 1000;

    const update = () => {
      const left = Math.max(0, Math.ceil((deadlineMs - Date.now()) / 1000));
      setRemainingSec(left);
    };

    update();
    const timer = window.setInterval(update, 1000);
    return () => window.clearInterval(timer);
  }, [pending.id, pending.timestamp_ms, timeoutSec]);

  const riskLabel = (pending.risk_level || "high").toUpperCase();

  return (
    <motion.div
      role="alertdialog"
      aria-label="Tier 2 safety confirmation"
      aria-live="assertive"
      initial={{ opacity: 0, y: -4 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -4 }}
      transition={{ duration: 0.16, ease: "easeOut" }}
      className="mt-2 shrink-0 rounded-2xl bg-white/[0.06] px-3 py-2 text-[11px] shadow-[inset_0_0_0_1px_rgba(255,255,255,0.22)]"
    >
      <div className="flex items-start justify-between gap-2.5">
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-white/90" />
            <span className="font-mono text-[9.5px] font-semibold uppercase tracking-wider text-white/85">
              Tier 2
            </span>
            <span className="rounded border border-white/25 bg-white/[0.08] px-1.5 py-[1px] font-mono text-[9px] font-semibold uppercase tracking-wider text-white/80">
              {riskLabel}
            </span>
            <span className="rounded bg-white/[0.12] px-1.5 py-[1px] font-mono text-[10px] font-semibold text-white">
              {pending.op || "action"}
            </span>
            {pending.target && (
              <span className="min-w-0 truncate font-mono text-[10px] text-white/70" title={pending.target}>
                {pending.target}
              </span>
            )}
          </div>
          <p className="truncate text-[10.5px] text-white/60" title={pending.reason}>
            {pending.reason || "Safety review required before executing this action."}
          </p>
        </div>

        <div className="flex shrink-0 flex-col items-end gap-1">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={resolving}
              onClick={() => onResolve(pending.id, true, "notch_click")}
              className="inline-flex items-center gap-1 rounded-full bg-white px-2.5 py-1 text-[10px] font-semibold text-black transition-transform hover:bg-zinc-200 active:scale-95 disabled:opacity-50"
            >
              <Check className="h-3 w-3" />
              Approve
            </button>
            <button
              type="button"
              disabled={resolving}
              onClick={() => onResolve(pending.id, false, "notch_click")}
              className="inline-flex items-center gap-1 rounded-full bg-white/[0.08] px-2.5 py-1 text-[10px] font-semibold text-white/85 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.14)] transition-colors hover:bg-white/[0.14] active:scale-95 disabled:opacity-50"
            >
              <X className="h-3 w-3" />
              Deny
            </button>
          </div>
          <div className="flex items-center gap-2 font-mono text-[9px] tabular-nums text-white/40">
            <span>Enter / Esc</span>
            <span>{remainingSec}s</span>
          </div>
        </div>
      </div>
    </motion.div>
  );
}
