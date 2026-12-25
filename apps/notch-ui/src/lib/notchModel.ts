import type { ExecutionMode, NotchActivityState, NotchTab } from "../types";

export type NotchPresentation = "compact" | "peek" | "expanded";

/**
 * Verse (FloatingIsland / Isle) spring physics constants.
 * Mirrors /home/chakradhar/Downloads/lyrics/web/src/services/islandModel.ts
 * (stiffness 155, damping 18 -> ~3.5% overshoot, silky settle ~0.38s CSS curve).
 */
export const NOTCH_SPRING_EASING = "cubic-bezier(0.22, 1.12, 0.36, 1)";
export const NOTCH_SPRING_DURATION_MS = 380;
export const NOTCH_HOVER_OPEN_DELAY_MS = 95;
export const NOTCH_LEAVE_CLOSE_DELAY_MS = 280;
export const NOTCH_PEEK_DURATION_MS = 3200;

/**
 * Fixed transparent Electron overlay window canvas (prevents X11 resize jitter,
 * clipped concave shoulders, and cut-off drop shadows during spring animations).
 */
export const NOTCH_WINDOW_WIDTH = 640;
export const NOTCH_WINDOW_HEIGHT = 520;

export const NOTCH_TABS: NotchTab[] = ["live", "shelf", "logs", "settings"];

export interface NotchClockDisplay {
  time: string;
  dateLabel: string;
}

export function formatNotchClock(date: Date = new Date()): NotchClockDisplay {
  const hours = String(date.getHours()).padStart(2, "0");
  const mins = String(date.getMinutes()).padStart(2, "0");
  const weekday = date.toLocaleDateString(undefined, { weekday: "short" });
  const day = date.getDate();
  return {
    time: `${hours}:${mins}`,
    dateLabel: `${weekday} ${day}`,
  };
}

export function stepNotchTab(current: NotchTab, direction: -1 | 1): NotchTab {
  const idx = NOTCH_TABS.indexOf(current);
  const start = idx >= 0 ? idx : 0;
  const nextIdx = (start + direction + NOTCH_TABS.length) % NOTCH_TABS.length;
  return NOTCH_TABS[nextIdx];
}

export function resolveNotchAccent(
  activity: NotchActivityState,
  executionMode: ExecutionMode | undefined,
  liveConnected: boolean,
  screenWatch: boolean,
  wakeWordEnabled: boolean,
): string {
  if (activity === "killed") return "#ef4444";
  if (activity === "speaking" || activity === "watching") return "#38bdf8";
  if (activity === "acting") return "#fbbf24";
  if (activity === "listening" || liveConnected || executionMode === "drive") return "#34d399";
  if (screenWatch || executionMode === "guide" || executionMode === "background") return "#38bdf8";
  if (wakeWordEnabled) return "#34d399";
  return "#fbbf24";
}

export function getNotchDimensions(
  presentation: NotchPresentation,
  opts: {
    isCompactLive: boolean;
    needsOnboarding: boolean;
    activeTab: NotchTab;
    previewZoomed: boolean;
    latencyHudOpen?: boolean;
    hasTier2Confirm?: boolean;
    hasConfirmation?: boolean;
  },
): { widthPx: number; heightPx: number; cornerRadiusPx: number; shoulderPx: number } {
  if (presentation === "expanded") {
    const effectiveZoomed =
      opts.activeTab === "live" &&
      opts.previewZoomed &&
      !opts.hasTier2Confirm &&
      !opts.hasConfirmation;
    const baseHeight = opts.needsOnboarding
      ? 282
      : effectiveZoomed
        ? 472
        : opts.activeTab === "settings"
          ? 432
          : 396;
    const extraHeight = opts.needsOnboarding
      ? 0
      : (opts.latencyHudOpen ? 46 : 22) +
        (opts.hasTier2Confirm ? 64 : 0) +
        (opts.hasConfirmation ? 44 : 0);
    const heightPx = Math.min(NOTCH_WINDOW_HEIGHT - 12, baseHeight + extraHeight);
    return {
      widthPx: 544,
      heightPx,
      cornerRadiusPx: 28,
      shoulderPx: 16,
    };
  }

  if (presentation === "peek") {
    return {
      widthPx: 356,
      heightPx: 64,
      cornerRadiusPx: 20,
      shoulderPx: 12,
    };
  }

  return {
    widthPx: opts.isCompactLive ? 320 : 248,
    heightPx: 38,
    cornerRadiusPx: 16,
    shoulderPx: 10,
  };
}
