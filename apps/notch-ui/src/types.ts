export type ExecutionMode = "dry_run" | "background" | "drive" | "guide";
export type ProviderMode = "gemini" | "ollama" | "demo";
export type NotchActivityState = "idle" | "listening" | "acting" | "speaking" | "watching" | "killed";
export type NotchTab = "live" | "shelf" | "logs" | "settings";

export interface PublicConfig {
  has_api_key: boolean;
  masked_api_key: string;
  provider_mode: ProviderMode;
  execution_mode: ExecutionMode;
  decider_model: string;
  planner_model: string;
  live_model: string;
  ollama_base_url: string;
  ollama_model: string;
  voice_name: string;
  private_mode: boolean;
  excluded_apps: string[];
  allow_shell: boolean;
  require_confirmation: boolean;
  screen_stream_fps: number;
  wake_word_enabled: boolean;
  wake_word_sensitivity: number;
  wake_word_onnx_path: string;
  wake_word_whisper_model: string;
  auto_sleep_seconds: number;
  hover_delay_ms: number;
  collapse_delay_ms: number;
  vision_target: string;
  show_omniparser_boxes: boolean;
  env_path: string;
  available_execution_modes: ExecutionMode[];
  available_provider_modes: ProviderMode[];
  available_voices: string[];
  available_live_models: string[];
  available_decider_models: string[];
  available_planner_models: string[];
}

export interface CaptureRectInfo {
  target_id: string;
  kind: "display" | "window";
  label: string;
  left: number;
  top: number;
  width: number;
  height: number;
  scale_x: number;
  scale_y: number;
  dpi_scale: number;
}

export interface DisplayTarget {
  id: string;
  kind: "display";
  index: number;
  name: string;
  output: string;
  primary: boolean;
  left: number;
  top: number;
  width: number;
  height: number;
  scale: number;
}

export interface WindowTarget {
  id: string;
  kind: "window";
  title: string;
  app_name: string;
  left: number;
  top: number;
  width: number;
  height: number;
  scale: number;
}

export interface TargetsResponse {
  ok: boolean;
  selected_target_id: string;
  active_rect: CaptureRectInfo;
  displays: DisplayTarget[];
  windows: WindowTarget[];
}

export interface CalibrationPointResult {
  point: string;
  requested: { x: number; y: number };
  actual: { x: number; y: number };
  drift_x: number;
  drift_y: number;
  drift_px: number;
}

export interface CalibrationResult {
  ok: boolean;
  zero_drift: boolean;
  max_drift_px: number;
  capture_rect: CaptureRectInfo;
  points: CalibrationPointResult[];
}

export interface KeyTestResult {
  valid: boolean;
  latency_ms: number | null;
  models_count: number;
  error: string | null;
}

export interface ActionStepEntry {
  id: string;
  stage: "observe" | "decide" | "line_parse" | "act" | "verify" | "safety" | string;
  message: string;
  timestamp_ms: number;
}

export interface TranscriptEntry {
  id: string;
  role: "user" | "assistant" | "system";
  text: string;
}

export interface ReticleEvent {
  id: string;
  mode: ExecutionMode;
  x: number;
  y: number;
  bbox: { left: number; top: number; width: number; height: number };
  label: string;
  duration_ms: number;
}

export interface DroppedFileItem {
  id: string;
  filename: string;
  mime_type: string;
  size: number;
}

export interface PendingConfirmation {
  action_id: string;
  category: string;
  summary: string;
  details: Record<string, unknown>;
}

declare global {
  interface Window {
    yooNotch?: {
      brainUrl?: string;
      setBounds?: (width: number, height: number) => void;
      setIgnoreMouse?: (ignore: boolean) => void;
      openExternal: (url: string) => Promise<boolean>;
      quit: () => void;
      onToggleDrawer: (cb: () => void) => () => void;
      onKillSwitch: (cb: () => void) => () => void;
    };
  }
}
