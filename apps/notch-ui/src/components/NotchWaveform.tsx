import type { NotchActivityState } from "../types";

interface NotchWaveformProps {
  active: boolean;
  level: number;
  state: NotchActivityState;
  bars?: number;
  accentColor?: string;
}

/**
 * Verse-style crisp equalizer bars (transform scaleY only, 60/120fps GPU-composited).
 */
export function NotchWaveform({
  active,
  level,
  state,
  bars = 4,
  accentColor,
}: NotchWaveformProps) {
  const barColor =
    accentColor ||
    (state === "speaking" || state === "watching"
      ? "#38bdf8"
      : state === "listening"
        ? "#34d399"
        : state === "acting"
          ? "#fbbf24"
          : state === "killed"
            ? "#ef4444"
            : "rgba(255, 255, 255, 0.35)");

  const hasAudioLevel = level > 0.02;

  return (
    <div
      className="flex h-3.5 shrink-0 items-center space-x-[3px]"
      aria-hidden="true"
    >
      {Array.from({ length: bars }).map((_, idx) => {
        const waveBias = [0.62, 0.96, 0.78, 1.0, 0.68, 0.9, 0.72, 0.84][idx % 8];
        const scaleY = active
          ? hasAudioLevel
            ? Math.max(0.24, Math.min(1, 0.24 + level * 1.45 * waveBias))
            : undefined
          : 0.22;

        return (
          <span
            key={idx}
            className={`yoo-eq-bar block h-3.5 w-[2.5px] rounded-full ${
              active && !hasAudioLevel ? "yoo-eq-bar-live" : ""
            }`}
            style={{
              backgroundColor: active ? barColor : "rgba(255, 255, 255, 0.32)",
              transform: scaleY !== undefined ? `scaleY(${scaleY.toFixed(3)}) translateZ(0)` : undefined,
              animationDelay: active && !hasAudioLevel ? `${idx * 130}ms` : undefined,
              animationDuration: active && !hasAudioLevel ? `${0.72 + (idx % 3) * 0.14}s` : undefined,
            }}
          />
        );
      })}
    </div>
  );
}
