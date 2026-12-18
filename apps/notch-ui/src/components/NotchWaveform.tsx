import { motion } from "framer-motion";
import type { NotchActivityState } from "../types";

interface NotchWaveformProps {
  active: boolean;
  level: number;
  state: NotchActivityState;
  bars?: number;
}

export function NotchWaveform({ active, level, state, bars = 5 }: NotchWaveformProps) {
  const colorClass =
    state === "speaking"
      ? "bg-sky-400"
      : state === "listening"
        ? "bg-emerald-400"
        : state === "acting"
          ? "bg-amber-400"
          : state === "killed"
            ? "bg-red-400"
            : "bg-zinc-500";

  return (
    <div className="flex h-4 items-center gap-[2.5px]" aria-hidden="true">
      {Array.from({ length: bars }).map((_, idx) => {
        const phase = (idx % 3) * 0.14;
        const targetScale = active
          ? Math.max(0.28, Math.min(1, 0.32 + level * 0.85 + (idx % 2 === 0 ? 0.18 : 0.04)))
          : 0.25;

        return (
          <motion.span
            key={idx}
            className={`h-3.5 w-[2.5px] rounded-full ${colorClass}`}
            animate={{
              scaleY: active ? [0.28, targetScale, 0.35] : 0.28,
            }}
            transition={{
              duration: active ? 0.45 + phase : 0.25,
              repeat: active ? Infinity : 0,
              ease: "easeOut",
            }}
          />
        );
      })}
    </div>
  );
}
