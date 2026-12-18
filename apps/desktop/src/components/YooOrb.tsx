import { motion } from "framer-motion";
import type { OrbState } from "../types";

interface YooOrbProps {
  state: OrbState;
  audioLevel: number;
  onClick: () => void;
}

const STATE_PALETTE: Record<OrbState, { core: string; ring: string; label: string }> = {
  idle: {
    core: "radial-gradient(circle at 35% 30%, rgba(148, 163, 184, 0.42), rgba(15, 23, 42, 0.95))",
    ring: "rgba(148, 163, 184, 0.22)",
    label: "Idle",
  },
  listening: {
    core: "radial-gradient(circle at 35% 30%, rgba(45, 212, 191, 0.9), rgba(13, 148, 136, 0.38) 55%, rgba(7, 8, 12, 0.96))",
    ring: "rgba(45, 212, 191, 0.42)",
    label: "Listening",
  },
  thinking: {
    core: "radial-gradient(circle at 35% 30%, rgba(245, 158, 11, 0.9), rgba(180, 83, 9, 0.4) 55%, rgba(7, 8, 12, 0.96))",
    ring: "rgba(245, 158, 11, 0.38)",
    label: "Thinking",
  },
  speaking: {
    core: "radial-gradient(circle at 35% 30%, rgba(56, 189, 248, 0.94), rgba(2, 132, 199, 0.45) 55%, rgba(7, 8, 12, 0.96))",
    ring: "rgba(56, 189, 248, 0.46)",
    label: "Speaking",
  },
  killed: {
    core: "radial-gradient(circle at 35% 30%, rgba(239, 68, 68, 0.85), rgba(127, 29, 29, 0.45) 55%, rgba(7, 8, 12, 0.96))",
    ring: "rgba(239, 68, 68, 0.35)",
    label: "Halted",
  },
};

export function YooOrb({ state, audioLevel, onClick }: YooOrbProps) {
  const palette = STATE_PALETTE[state];
  const dynamicScale =
    state === "listening" || state === "speaking"
      ? 1 + Math.min(0.28, audioLevel * 0.32)
      : state === "thinking"
        ? 1.07
        : 1;

  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={`Yoo Orb — ${palette.label}. Click to toggle voice session.`}
      className="no-drag group relative flex h-16 w-16 items-center justify-center rounded-full focus:outline-none"
    >
      {/* Outer reactive aura */}
      <motion.span
        className="absolute inset-0 rounded-full"
        animate={{
          scale: state === "idle" ? [0.96, 1.14, 0.96] : [1, dynamicScale * 1.24, 1],
          opacity: state === "idle" ? [0.22, 0.45, 0.22] : [0.45, 0.9, 0.45],
        }}
        transition={{
          duration: state === "thinking" ? 1.0 : state === "idle" ? 3.2 : 1.8,
          repeat: Infinity,
          ease: "easeInOut",
        }}
        style={{
          background: palette.ring,
          filter: "blur(9px)",
        }}
      />

      {/* Secondary rotating energy ring */}
      <motion.span
        className="absolute inset-1 rounded-full border border-white/15 border-t-transparent"
        animate={{ rotate: 360 }}
        transition={{
          duration: state === "thinking" ? 1.0 : state === "speaking" ? 2.2 : 6.5,
          repeat: Infinity,
          ease: "linear",
        }}
      />

      {/* Organic morphing core sphere with gentle levitation */}
      <motion.span
        className="relative flex h-12 w-12 items-center justify-center shadow-orb transition-transform duration-150 group-hover:scale-105 group-active:scale-95"
        animate={{
          scale: dynamicScale,
          y: state === "idle" ? [-1.5, 1.5, -1.5] : [0, -2, 0],
          borderRadius:
            state === "speaking" || state === "listening"
              ? [
                  "48% 52% 54% 46% / 50% 46% 54% 50%",
                  "54% 46% 48% 52% / 46% 54% 50% 50%",
                  "48% 52% 54% 46% / 50% 46% 54% 50%",
                ]
              : "50%",
        }}
        transition={{
          scale: { type: "spring", stiffness: 260, damping: 18 },
          y: { duration: 2.8, repeat: Infinity, ease: "easeInOut" },
          borderRadius: { duration: 2.4, repeat: Infinity, ease: "easeInOut" },
        }}
        style={{
          background: palette.core,
          boxShadow: `0 0 30px ${palette.ring}, inset 0 1px 1px rgba(255,255,255,0.24)`,
        }}
      >
        <motion.span
          className="h-2.5 w-2.5 rounded-full bg-white/85 shadow-[0_0_12px_rgba(255,255,255,0.85)]"
          animate={{ scale: state === "speaking" ? [1, 1.35, 1] : [1, 1.12, 1] }}
          transition={{ duration: state === "speaking" ? 0.55 : 2.2, repeat: Infinity, ease: "easeInOut" }}
        />
      </motion.span>
    </button>
  );
}
