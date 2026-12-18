export type OrbState = "idle" | "listening" | "thinking" | "speaking" | "killed";

export interface PublicConfig {
  has_api_key: boolean;
  masked_api_key: string;
  live_model: string;
  planner_model: string;
  ollama_base_url: string;
  ollama_model: string;
  voice_name: string;
  allow_shell: boolean;
  require_confirmation: boolean;
  screen_stream_fps: number;
  env_path: string;
  available_voices: string[];
  available_live_models: string[];
  available_planner_models: string[];
}

export interface KeyTestResult {
  valid: boolean;
  latency_ms: number | null;
  models_count: number;
  error: string | null;
}

export interface TranscriptEntry {
  id: string;
  role: "user" | "assistant" | "system";
  text: string;
  timestamp: string;
}

export interface ToolLogEntry {
  id: string;
  name: string;
  args: Record<string, unknown>;
  status: "running" | "done" | "error";
  result?: Record<string, unknown>;
  timestamp: string;
}

export interface PendingConfirmation {
  action_id: string;
  tool_name: string;
  summary: string;
  details: Record<string, unknown>;
}

declare global {
  interface Window {
    yooDesktop?: {
      onKillSwitch: (cb: () => void) => () => void;
      openExternal: (url: string) => Promise<boolean>;
      resize: (width: number, height: number) => void;
      moveBy: (dx: number, dy: number) => void;
      minimize: () => void;
      close: () => void;
    };
  }
}
