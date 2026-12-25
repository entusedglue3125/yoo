export type ExecutionMode = "dry_run" | "background" | "drive" | "guide";
export type ProviderMode = "gemini" | "ollama" | "demo";
export type NotchActivityState = "idle" | "listening" | "acting" | "speaking" | "watching" | "killed";
export type NotchTab = "live" | "shelf" | "logs" | "settings";

export interface HitRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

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
  transport_mode?: string;
  available_transport_modes?: string[];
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

export interface StepVerificationSummary {
  verified: boolean;
  confidence?: number;
  method?: string;
  evidence?: string;
  page_changed?: boolean;
  correction_hint?: string;
  before_summary?: {
    active_window?: string;
    element_count?: number;
    target_considered?: { element_id?: number | null; label?: string };
  };
  after_summary?: {
    active_window?: string;
    element_count?: number;
  };
}

export interface ActionStepEntry {
  id: string;
  stage: "observe" | "decide" | "line_parse" | "act" | "verify" | "safety" | string;
  message: string;
  detail?: {
    verification?: StepVerificationSummary;
    [key: string]: unknown;
  };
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

export interface Tier2SafetyConfirm {
  id: string;
  op: string;
  target: string;
  reason: string;
  risk_level?: string;
  window_title?: string;
  timestamp_ms?: number;
  timeout_seconds?: number;
}

export interface LatencyStageStats {
  p50_ms: number;
  p95_ms: number;
  count?: number;
  last_ms?: number;
  max_ms?: number;
}

export interface TelemetryLatencyResponse {
  ok: boolean;
  available: boolean;
  transport_mode?: string;
  stages: Record<string, LatencyStageStats>;
}

export interface SkillSummary {
  id: string;
  name: string;
  version: string;
  category: "os" | "app" | "site" | "workflow" | string;
  source: "bundled" | "installed" | "learned" | string;
  priority: number;
  enabled: boolean;
  pinned: boolean;
  source_url?: string;
  preview?: string;
  match_score?: number;
  warnings?: string[];
}

export interface LessonEntry {
  id: string;
  scope_type: "os" | "app" | "site" | "global" | string;
  scope_key: string;
  trigger_pattern: string;
  wrong_action: string;
  right_action: string;
  rule_text: string;
  confidence: number;
  evidence_count: number;
  failure_count: number;
  status: "candidate" | "active" | "disabled" | string;
  source: string;
}

export interface EnvironmentInfo {
  os_name: string;
  distro_id: string;
  distro_pretty: string;
  desktop: string;
  session_type: string;
  hot_corners_enabled?: boolean | null;
  has_persistent_taskbar?: boolean | null;
  shell_traits: string[];
  available_tools: string[];
}

export interface EpisodeSummary {
  id: string;
  instruction: string;
  mode: string;
  initial_app: string;
  initial_window: string;
  active_skill_ids: string[];
  verified_ok: boolean;
  had_retries: boolean;
  user_feedback: string;
  correction_note: string;
  step_count: number;
}

declare global {
  interface Window {
    yooNotch?: {
      brainUrl?: string;
      clientToken?: string;
      setBounds?: (width: number, height: number) => void;
      setHitRects?: (rects: HitRect[]) => void;
      focusWindow?: () => void;
      setIgnoreMouse?: (ignore: boolean) => void;
      openExternal: (url: string) => Promise<boolean>;
      getShortcutStatus?: () => Promise<Record<string, boolean>>;
      quit: () => void;
      onToggleDrawer: (cb: () => void) => () => void;
      onKillSwitch: (cb: () => void) => () => void;
      onNativeHover?: (cb: (inside: boolean) => void) => () => void;
      onShortcutStatus?: (cb: (status: Record<string, boolean>) => void) => () => void;
    };
  }
}
