import { motion } from "framer-motion";
import { ShieldAlert, Check, X } from "lucide-react";
import type { PendingConfirmation } from "../types";

interface ConfirmationDialogProps {
  confirmation: PendingConfirmation;
  onDecision: (actionId: string, approved: boolean) => void;
}

export function ConfirmationDialog({ confirmation, onDecision }: ConfirmationDialogProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 8 }}
      transition={{ duration: 0.16, ease: "easeOut" }}
      className="no-drag mx-4 mb-3 rounded-xl bg-amber-500/12 p-3.5 shadow-[inset_0_0_0_1px_rgba(245,158,11,0.3)]"
    >
      <div className="flex items-start gap-2.5">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
        <div className="min-w-0 flex-1">
          <div className="text-xs font-semibold text-amber-200">Confirmation Required</div>
          <p className="mt-1 break-words font-mono text-[11px] text-zinc-200">{confirmation.summary}</p>
          <div className="mt-2.5 flex items-center gap-2">
            <button
              type="button"
              onClick={() => onDecision(confirmation.action_id, true)}
              className="inline-flex items-center gap-1 rounded-lg bg-emerald-500 px-3 py-1.5 text-[11px] font-semibold text-obsidian-950 transition-transform hover:bg-emerald-400 active:scale-95"
            >
              <Check className="h-3 w-3" />
              Approve
            </button>
            <button
              type="button"
              onClick={() => onDecision(confirmation.action_id, false)}
              className="inline-flex items-center gap-1 rounded-lg bg-white/10 px-3 py-1.5 text-[11px] font-medium text-zinc-200 transition-colors hover:bg-white/15"
            >
              <X className="h-3 w-3" />
              Deny
            </button>
          </div>
        </div>
      </div>
    </motion.div>
  );
}
