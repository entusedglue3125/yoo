import { useState } from "react";
import { motion } from "framer-motion";
import { CheckCircle2, AlertCircle, Eye, EyeOff, Loader2, Save, Shield, X } from "lucide-react";
import type { KeyTestResult, PublicConfig } from "../types";

interface SettingsDrawerProps {
  agentUrl: string;
  config: PublicConfig;
  onClose: () => void;
  onSaved: (updated: PublicConfig) => void;
}

export function SettingsDrawer({ agentUrl, config, onClose, onSaved }: SettingsDrawerProps) {
  const [newKey, setNewKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [liveModel, setLiveModel] = useState(config.live_model);
  const [plannerModel, setPlannerModel] = useState(config.planner_model);
  const [voiceName, setVoiceName] = useState(config.voice_name);
  const [allowShell, setAllowShell] = useState(config.allow_shell);
  const [requireConfirmation, setRequireConfirmation] = useState(config.require_confirmation);
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [keyStatus, setKeyStatus] = useState<KeyTestResult | null>(null);

  const handleTestKey = async () => {
    if (!newKey.trim()) return;
    setTesting(true);
    setKeyStatus(null);
    try {
      const resp = await fetch(`${agentUrl}/api/config/test-key`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: newKey.trim() }),
      });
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

  const handleSave = async () => {
    setSaving(true);
    try {
      const payload: Record<string, unknown> = {
        live_model: liveModel,
        planner_model: plannerModel,
        voice_name: voiceName,
        allow_shell: allowShell,
        require_confirmation: requireConfirmation,
      };
      if (newKey.trim()) {
        payload.gemini_api_key = newKey.trim();
      }
      const resp = await fetch(`${agentUrl}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const updated: PublicConfig = await resp.json();
      onSaved(updated);
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 10 }}
      transition={{ duration: 0.18, ease: "easeOut" }}
      className="no-drag flex max-h-[520px] flex-col gap-4 overflow-y-auto px-4 pb-4 pt-2 yoo-scroll"
    >
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">Settings &amp; API</h3>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1 text-zinc-400 transition-colors hover:bg-white/5 hover:text-zinc-200"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* API Key */}
      <div className="space-y-2 rounded-xl bg-obsidian-950/70 p-3 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.06)]">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-zinc-300">Gemini API Key</span>
          <span className="font-mono text-[11px] text-zinc-500">
            {config.has_api_key ? config.masked_api_key : "Not configured"}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <div className="flex flex-1 items-center rounded-lg bg-obsidian-900 px-2.5 py-1.5 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)]">
            <input
              type={showKey ? "text" : "password"}
              value={newKey}
              onChange={(e) => {
                setNewKey(e.target.value);
                setKeyStatus(null);
              }}
              placeholder="Replace key (AIzaSy...)"
              className="w-full bg-transparent font-mono text-xs text-zinc-100 placeholder-zinc-600 focus:outline-none"
            />
            <button
              type="button"
              onClick={() => setShowKey((v) => !v)}
              className="text-zinc-400 hover:text-zinc-200"
            >
              {showKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
            </button>
          </div>
          <button
            type="button"
            disabled={testing || !newKey.trim()}
            onClick={() => void handleTestKey()}
            className="rounded-lg bg-white/10 px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition-colors hover:bg-white/15 disabled:opacity-40"
          >
            {testing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : "Test"}
          </button>
        </div>
        {keyStatus && (
          <div
            className={`flex items-center gap-1.5 text-[11px] ${
              keyStatus.valid ? "text-emerald-400" : "text-red-400"
            }`}
          >
            {keyStatus.valid ? <CheckCircle2 className="h-3.5 w-3.5" /> : <AlertCircle className="h-3.5 w-3.5" />}
            <span>{keyStatus.valid ? `Valid (${keyStatus.latency_ms} ms)` : keyStatus.error}</span>
          </div>
        )}
      </div>

      {/* Models & Voice */}
      <div className="grid grid-cols-1 gap-3">
        <label className="space-y-1 text-xs">
          <span className="text-zinc-400">Live Voice Model</span>
          <select
            value={liveModel}
            onChange={(e) => setLiveModel(e.target.value)}
            className="w-full rounded-lg bg-obsidian-950 px-3 py-2 text-xs text-zinc-100 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] focus:outline-none"
          >
            {config.available_live_models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </label>

        <div className="grid grid-cols-2 gap-2.5">
          <label className="space-y-1 text-xs">
            <span className="text-zinc-400">Planner / Vision</span>
            <select
              value={plannerModel}
              onChange={(e) => setPlannerModel(e.target.value)}
              className="w-full rounded-lg bg-obsidian-950 px-2.5 py-2 text-xs text-zinc-100 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] focus:outline-none"
            >
              {config.available_planner_models.map((m) => (
                <option key={m} value={m}>
                  {m === "ollama" ? "Ollama (Local)" : m}
                </option>
              ))}
            </select>
          </label>

          <label className="space-y-1 text-xs">
            <span className="text-zinc-400">Voice Preset</span>
            <select
              value={voiceName}
              onChange={(e) => setVoiceName(e.target.value)}
              className="w-full rounded-lg bg-obsidian-950 px-2.5 py-2 text-xs text-zinc-100 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] focus:outline-none"
            >
              {config.available_voices.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {/* Safety Guardrails */}
      <div className="space-y-2 rounded-xl bg-obsidian-950/70 p-3 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.06)]">
        <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-300">
          <Shield className="h-3.5 w-3.5 text-teal-400" />
          <span>OS Permissions &amp; Safety</span>
        </div>
        <label className="flex cursor-pointer items-center justify-between text-xs text-zinc-300">
          <span>Allow shell command execution</span>
          <input
            type="checkbox"
            checked={allowShell}
            onChange={(e) => setAllowShell(e.target.checked)}
            className="h-4 w-4 accent-teal-400"
          />
        </label>
        <label className="flex cursor-pointer items-center justify-between text-xs text-zinc-300">
          <span>Confirm destructive actions</span>
          <input
            type="checkbox"
            checked={requireConfirmation}
            onChange={(e) => setRequireConfirmation(e.target.checked)}
            className="h-4 w-4 accent-teal-400"
          />
        </label>
      </div>

      <button
        type="button"
        disabled={saving}
        onClick={() => void handleSave()}
        className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-teal-500 py-2.5 text-xs font-semibold text-obsidian-950 transition-transform hover:bg-teal-400 active:scale-[0.98] disabled:opacity-60"
      >
        {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
        Save &amp; Hot-Reload
      </button>
    </motion.div>
  );
}
