import { authFetch } from "../lib/brainAuth";
import { useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Crosshair, Eye, EyeOff, FileAudio, Loader2, Save } from "lucide-react";
import type { CalibrationResult, CaptureRectInfo, KeyTestResult, ProviderMode, PublicConfig } from "../types";
import { CustomSelect } from "./CustomSelect";
import { SkillsSettingsSection } from "./SkillsSettingsSection";

interface SettingsPanelProps {
  brainUrl: string;
  config: PublicConfig;
  activeRect?: CaptureRectInfo | null;
  skillsRefreshToken?: number;
  onSaved: (updated: PublicConfig) => void;
  onDone?: () => void;
  onMenuOpenChange?: (open: boolean) => void;
}

export function SettingsPanel({
  brainUrl,
  config,
  activeRect,
  skillsRefreshToken = 0,
  onSaved,
  onDone,
  onMenuOpenChange,
}: SettingsPanelProps) {
  const [newKey, setNewKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [providerMode, setProviderMode] = useState<ProviderMode>(config.provider_mode);
  const [liveModel, setLiveModel] = useState(config.live_model);
  const [deciderModel, setDeciderModel] = useState(config.decider_model);
  const [plannerModel, setPlannerModel] = useState(config.planner_model);
  const [ollamaModel, setOllamaModel] = useState(config.ollama_model);
  const [voiceName, setVoiceName] = useState(config.voice_name);
  const [hoverDelayMs, setHoverDelayMs] = useState(config.hover_delay_ms);
  const [autoSleepSec, setAutoSleepSec] = useState(config.auto_sleep_seconds);
  const [wakeSensitivity, setWakeSensitivity] = useState(config.wake_word_sensitivity);
  const [onnxPath, setOnnxPath] = useState(config.wake_word_onnx_path);
  const [excludedApps, setExcludedApps] = useState(config.excluded_apps.join(", "));
  const [allowShell, setAllowShell] = useState(config.allow_shell);
  const [requireConfirmation, setRequireConfirmation] = useState(config.require_confirmation);
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [uploadingOnnx, setUploadingOnnx] = useState(false);
  const [calibrating, setCalibrating] = useState(false);
  const [calibrationResult, setCalibrationResult] = useState<CalibrationResult | null>(null);
  const [keyStatus, setKeyStatus] = useState<KeyTestResult | null>(null);
  const [savedNotice, setSavedNotice] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const doneTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (doneTimerRef.current !== null) {
        window.clearTimeout(doneTimerRef.current);
      }
    };
  }, []);

  const handleTestKey = async () => {
    if (!newKey.trim()) return;
    setTesting(true);
    setKeyStatus(null);
    setActionError(null);
    try {
      const resp = await authFetch(`${brainUrl}/api/config/test-key`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: newKey.trim() }),
      });
      if (!resp.ok) {
        setKeyStatus({
          valid: false,
          latency_ms: null,
          models_count: 0,
          error: `Key check failed (${resp.status})`,
        });
        return;
      }
      setKeyStatus(await resp.json());
    } catch (err) {
      setKeyStatus({
        valid: false,
        latency_ms: null,
        models_count: 0,
        error: err instanceof Error ? err.message : "Network error",
      });
    } finally {
      setTesting(false);
    }
  };

  const handleUploadOnnx = async (files: FileList | null) => {
    const file = files?.[0];
    if (!file) return;
    setUploadingOnnx(true);
    setActionError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const resp = await authFetch(`${brainUrl}/api/wake-word/onnx`, {
        method: "POST",
        body: form,
      });
      if (!resp.ok) {
        setActionError(`ONNX upload failed (${resp.status})`);
        return;
      }
      const data = await resp.json();
      setOnnxPath(data.path);
      if (data.config) onSaved(data.config as PublicConfig);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "ONNX upload failed");
    } finally {
      setUploadingOnnx(false);
    }
  };

  const handleTestCalibration = async () => {
    setCalibrating(true);
    setCalibrationResult(null);
    setActionError(null);
    try {
      const resp = await authFetch(`${brainUrl}/api/calibration/test`, { method: "POST" });
      if (!resp.ok) {
        setActionError(`Calibration test failed (${resp.status})`);
        return;
      }
      setCalibrationResult(await resp.json());
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Calibration test failed");
    } finally {
      setCalibrating(false);
    }
  };

  const handleSave = async () => {
    setSaving(true);
    setSavedNotice(false);
    setActionError(null);
    try {
      const payload: Record<string, unknown> = {
        provider_mode: providerMode,
        live_model: liveModel,
        decider_model: deciderModel,
        planner_model: plannerModel,
        ollama_model: ollamaModel,
        voice_name: voiceName,
        hover_delay_ms: hoverDelayMs,
        auto_sleep_seconds: autoSleepSec,
        wake_word_sensitivity: wakeSensitivity,
        wake_word_onnx_path: onnxPath,
        excluded_apps: excludedApps
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        allow_shell: allowShell,
        require_confirmation: requireConfirmation,
      };
      if (newKey.trim()) {
        payload.gemini_api_key = newKey.trim();
      }
      const resp = await authFetch(`${brainUrl}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        setActionError(`Save failed (${resp.status})`);
        return;
      }
      const updated: PublicConfig = await resp.json();
      onSaved(updated);
      setSavedNotice(true);
      if (onDone) {
        if (doneTimerRef.current !== null) window.clearTimeout(doneTimerRef.current);
        doneTimerRef.current = window.setTimeout(() => {
          doneTimerRef.current = null;
          onDone();
        }, 350);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not save settings");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="flex h-full flex-col">
      {/* Scrollable body */}
      <div className="flex-1 space-y-2.5 overflow-y-auto px-3.5 py-2.5 notch-scroll">
        {/* API Key */}
        <div className="space-y-1.5 rounded-xl border border-white/10 bg-white/[0.03] p-2.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-medium text-zinc-200">Gemini API Key</span>
            <span className="font-mono text-[10px] text-zinc-400">
              {config.has_api_key ? config.masked_api_key : "Not set"}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="flex flex-1 items-center rounded-lg border border-white/10 bg-black px-2 py-1">
              <input
                type={showKey ? "text" : "password"}
                aria-label="New Gemini API key"
                value={newKey}
                onChange={(e) => {
                  setNewKey(e.target.value);
                  setKeyStatus(null);
                }}
                placeholder="Update key (AIzaSy...)"
                className="w-full bg-transparent font-mono text-[11px] text-zinc-100 placeholder-zinc-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setShowKey((v) => !v)}
                className="text-zinc-400 hover:text-zinc-200"
                title={showKey ? "Hide key" : "Show key"}
                aria-label={showKey ? "Hide API key" : "Show API key"}
              >
                {showKey ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}
              </button>
            </div>
            <button
              type="button"
              disabled={testing || !newKey.trim()}
              onClick={() => void handleTestKey()}
              className="rounded-lg bg-white/10 px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-white/15 disabled:opacity-40"
            >
              {testing ? <Loader2 className="h-3 w-3 animate-spin" /> : "Test"}
            </button>
          </div>
          {keyStatus && (
            <div
              className={`flex items-center gap-1 text-[10px] ${
                keyStatus.valid ? "text-emerald-400" : "text-red-400"
              }`}
            >
              {keyStatus.valid ? <CheckCircle2 className="h-3 w-3" /> : <AlertCircle className="h-3 w-3" />}
              <span>{keyStatus.valid ? `Valid (${keyStatus.latency_ms} ms)` : keyStatus.error}</span>
            </div>
          )}
        </div>

        {/* Provider + Models */}
        <div className="grid grid-cols-3 gap-2 text-[11px]">
          <div className="space-y-1">
            <span className="block text-zinc-400">Provider</span>
            <CustomSelect
              ariaLabel="Provider"
              value={providerMode}
              options={config.available_provider_modes.map((p) => ({ value: p, label: p }))}
              onChange={(val) => setProviderMode(val as ProviderMode)}
              onOpenChange={onMenuOpenChange}
            />
          </div>
          <div className="space-y-1">
            <span className="block text-zinc-400">Live Voice</span>
            <CustomSelect
              ariaLabel="Live Voice"
              value={liveModel}
              options={config.available_live_models.map((m) => ({ value: m, label: m }))}
              onChange={setLiveModel}
              onOpenChange={onMenuOpenChange}
            />
          </div>
          <div className="space-y-1">
            <span className="block text-zinc-400">Voice</span>
            <CustomSelect
              ariaLabel="Voice"
              value={voiceName}
              options={config.available_voices.map((v) => ({ value: v, label: v }))}
              onChange={setVoiceName}
              onOpenChange={onMenuOpenChange}
            />
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2 text-[11px]">
          <div className="space-y-1">
            <span className="block text-zinc-400">Decider</span>
            <CustomSelect
              ariaLabel="Decider"
              value={deciderModel}
              options={config.available_decider_models.map((m) => ({ value: m, label: m }))}
              onChange={setDeciderModel}
              onOpenChange={onMenuOpenChange}
            />
          </div>
          <div className="space-y-1">
            <span className="block text-zinc-400">Vision Planner</span>
            <CustomSelect
              ariaLabel="Vision Planner"
              value={plannerModel}
              options={config.available_planner_models.map((m) => ({ value: m, label: m }))}
              onChange={setPlannerModel}
              onOpenChange={onMenuOpenChange}
            />
          </div>
          <label className="space-y-1">
            <span className="block text-zinc-400">Ollama Model</span>
            <input
              type="text"
              value={ollamaModel}
              onChange={(e) => setOllamaModel(e.target.value)}
              className="w-full rounded-lg border border-white/10 bg-black px-2 py-1 font-mono text-[11px] text-zinc-100"
            />
          </label>
        </div>

        {/* Sliders: Hover Delay, Auto-Sleep, Wake Sensitivity */}
        <div className="grid grid-cols-3 gap-2.5 rounded-xl border border-white/10 bg-white/[0.03] p-2.5 text-[11px]">
          <label className="space-y-1">
            <div className="flex items-center justify-between text-zinc-300">
              <span>Hover Delay</span>
              <span className="font-mono text-[10px] text-emerald-400">{hoverDelayMs}ms</span>
            </div>
            <input
              type="range"
              min={0}
              max={600}
              step={25}
              value={hoverDelayMs}
              onChange={(e) => setHoverDelayMs(Number(e.target.value))}
              className="w-full accent-emerald-400"
            />
          </label>

          <label className="space-y-1">
            <div className="flex items-center justify-between text-zinc-300">
              <span>Auto-Sleep</span>
              <span className="font-mono text-[10px] text-sky-400">{autoSleepSec}s</span>
            </div>
            <input
              type="range"
              min={5}
              max={60}
              step={5}
              value={autoSleepSec}
              onChange={(e) => setAutoSleepSec(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </label>

          <label className="space-y-1">
            <div className="flex items-center justify-between text-zinc-300">
              <span>Wake Sens.</span>
              <span className="font-mono text-[10px] text-amber-400">{wakeSensitivity.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.95}
              step={0.05}
              value={wakeSensitivity}
              onChange={(e) => setWakeSensitivity(Number(e.target.value))}
              className="w-full accent-amber-400"
            />
            <span className="block text-[9px] text-zinc-500">Lower = easier wake detection</span>
          </label>
        </div>

        {/* Custom ONNX Wake Model Picker */}
        <div className="flex items-center justify-between gap-2 rounded-xl border border-white/10 bg-white/[0.03] px-2.5 py-2 text-[11px]">
          <div className="min-w-0 flex-1">
            <div className="font-medium text-zinc-200">Wake-Word Model (Optional .onnx)</div>
            <div className="truncate font-mono text-[10px] text-zinc-400">
              Built-in: Silero VAD + Whisper · {onnxPath}
            </div>
          </div>
          <label
            title="Optional: upload a custom openWakeWord .onnx file. Not required—Yoo uses local Silero VAD + faster-whisper by default."
            className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded-lg border border-white/10 bg-white/[0.06] px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:bg-white/12"
          >
            {uploadingOnnx ? <Loader2 className="h-3 w-3 animate-spin" /> : <FileAudio className="h-3 w-3 text-emerald-400" />}
            Load .onnx
            <input
              type="file"
              accept=".onnx"
              className="hidden"
              onChange={(e) => void handleUploadOnnx(e.target.files)}
            />
          </label>
        </div>

        {/* Display & Click Calibration (Dry-Run Safe) */}
        <div className="space-y-1.5 rounded-xl border border-white/10 bg-white/[0.03] p-2.5 text-[11px]">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="font-medium text-zinc-200">Display &amp; Click Calibration</div>
              <div className="truncate font-mono text-[10px] text-zinc-400">
                {activeRect
                  ? `${activeRect.label} · (${activeRect.left},${activeRect.top}) ${activeRect.width}×${activeRect.height} · ${activeRect.dpi_scale}x`
                  : config.vision_target}
              </div>
            </div>
            <button
              type="button"
              disabled={calibrating}
              onClick={() => void handleTestCalibration()}
              className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-amber-400/30 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-300 transition-colors hover:bg-amber-500/20 disabled:opacity-50"
            >
              {calibrating ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Crosshair className="h-3 w-3" />
              )}
              Test Click Calibration
            </button>
          </div>

          {calibrationResult && (
            <div className="space-y-1 pt-1">
              <div
                className={`flex items-center gap-1 font-mono text-[10px] ${
                  calibrationResult.zero_drift ? "text-emerald-400" : "text-amber-400"
                }`}
              >
                {calibrationResult.zero_drift ? (
                  <CheckCircle2 className="h-3 w-3" />
                ) : (
                  <AlertCircle className="h-3 w-3" />
                )}
                <span>
                  {calibrationResult.zero_drift
                    ? "0px drift — Calibrated across center & all 4 corners"
                    : `Max drift: ${calibrationResult.max_drift_px}px`}
                </span>
              </div>
              <div className="grid grid-cols-5 gap-1">
                {calibrationResult.points.map((pt) => (
                  <div
                    key={pt.point}
                    className={`rounded-md px-1.5 py-0.5 text-center font-mono text-[9px] ${
                      pt.drift_px === 0
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-red-500/15 text-red-300"
                    }`}
                    title={`Requested (${pt.requested.x},${pt.requested.y}) -> Actual (${pt.actual.x},${pt.actual.y})`}
                  >
                    {pt.point.replace("top_", "T").replace("bottom_", "B").replace("left", "L").replace("right", "R")}:{" "}
                    {pt.drift_px}px
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <label className="block space-y-1 text-[11px]">
          <span className="text-zinc-400">Excluded Apps (Privacy Redaction)</span>
          <input
            type="text"
            value={excludedApps}
            onChange={(e) => setExcludedApps(e.target.value)}
            className="w-full rounded-lg border border-white/10 bg-black px-2.5 py-1 font-mono text-[11px] text-zinc-200"
          />
        </label>

        <div className="flex items-center justify-between pt-0.5 text-[11px] text-zinc-300">
          <label className="flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={allowShell}
              onChange={(e) => setAllowShell(e.target.checked)}
              className="accent-emerald-400"
            />
            Allow shell commands
          </label>
          <label className="flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={requireConfirmation}
              onChange={(e) => setRequireConfirmation(e.target.checked)}
              className="accent-emerald-400"
            />
            Enforce safety gate
          </label>
        </div>

        <SkillsSettingsSection brainUrl={brainUrl} refreshToken={skillsRefreshToken} />
      </div>

      {/* Sticky Footer */}
      <div className="flex items-center justify-between gap-2 border-t border-white/[0.08] bg-[#050507]/95 px-3.5 py-2">
        <span
          role={actionError ? "alert" : undefined}
          className={`max-w-[45%] truncate font-mono text-[10px] ${
            actionError ? "text-rose-400" : "text-emerald-400"
          }`}
          title={actionError || undefined}
        >
          {actionError ? actionError : savedNotice ? "Saved & hot-reloaded" : ""}
        </span>
        <button
          type="button"
          disabled={saving}
          onClick={() => void handleSave()}
          className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-emerald-400 py-1.5 text-xs font-semibold text-black transition-transform hover:bg-emerald-300 active:scale-[0.99] disabled:opacity-60"
        >
          {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
          Save &amp; Hot-Reload
        </button>
      </div>
    </div>
  );
}
