import { authFetch } from "../lib/brainAuth";
import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ClipboardPaste,
  Cpu,
  ExternalLink,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  Sparkles,
} from "lucide-react";
import type { KeyTestResult, PublicConfig } from "../types";

interface OnboardingPanelProps {
  brainUrl: string;
  onComplete: (updated: PublicConfig, triggerDemo: boolean) => void;
}

export function OnboardingPanel({ brainUrl, onComplete }: OnboardingPanelProps) {
  const [apiKey, setApiKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [busy, setBusy] = useState(false);
  const [testResult, setTestResult] = useState<KeyTestResult | null>(null);
  const completeTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (completeTimerRef.current !== null) {
        window.clearTimeout(completeTimerRef.current);
      }
    };
  }, []);

  const handlePaste = async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (text) {
        setApiKey(text.trim());
        setTestResult(null);
      }
    } catch {
      // Ignore clipboard permission errors
    }
  };

  const handleOpenAiStudio = () => {
    const url = "https://aistudio.google.com/apikey";
    if (window.yooNotch?.openExternal) {
      void window.yooNotch.openExternal(url);
    } else {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  };

  const handleTestAndSave = async () => {
    if (!apiKey.trim()) {
      setTestResult({ valid: false, latency_ms: null, models_count: 0, error: "Enter a Gemini API key." });
      return;
    }
    setBusy(true);
    setTestResult(null);
    try {
      const testResp = await authFetch(`${brainUrl}/api/config/test-key`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: apiKey.trim() }),
      });
      if (!testResp.ok) {
        setTestResult({
          valid: false,
          latency_ms: null,
          models_count: 0,
          error: `Key check failed (${testResp.status}).`,
        });
        return;
      }
      const result: KeyTestResult = await testResp.json();
      setTestResult(result);
      if (result.valid) {
        const saveResp = await authFetch(`${brainUrl}/api/config`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            gemini_api_key: apiKey.trim(),
            provider_mode: "gemini",
            execution_mode: "dry_run",
          }),
        });
        if (!saveResp.ok) {
          setTestResult({
            valid: false,
            latency_ms: null,
            models_count: 0,
            error: `Failed to save config (${saveResp.status}).`,
          });
          return;
        }
        const updated: PublicConfig = await saveResp.json();
        if (completeTimerRef.current !== null) {
          window.clearTimeout(completeTimerRef.current);
        }
        completeTimerRef.current = window.setTimeout(() => {
          completeTimerRef.current = null;
          onComplete(updated, true);
        }, 500);
      }
    } catch (err) {
      setTestResult({
        valid: false,
        latency_ms: null,
        models_count: 0,
        error: err instanceof Error ? err.message : "Brain server unreachable.",
      });
    } finally {
      setBusy(false);
    }
  };

  const handleZeroKeyMode = async (providerMode: "ollama" | "demo") => {
    setBusy(true);
    try {
      const payload =
        providerMode === "ollama"
          ? {
              provider_mode: "ollama",
              decider_model: "ollama",
              planner_model: "ollama",
              execution_mode: "dry_run",
            }
          : {
              provider_mode: "demo",
              decider_model: "demo",
              planner_model: "demo",
              execution_mode: "dry_run",
            };
      const resp = await authFetch(`${brainUrl}/api/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        setTestResult({
          valid: false,
          latency_ms: null,
          models_count: 0,
          error: `Could not switch to ${providerMode} mode (${resp.status}).`,
        });
        return;
      }
      const updated: PublicConfig = await resp.json();
      onComplete(updated, true);
    } catch (err) {
      setTestResult({
        valid: false,
        latency_ms: null,
        models_count: 0,
        error: err instanceof Error ? err.message : "Brain server unreachable.",
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-3 p-3.5">
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-400">
            <KeyRound className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-xs font-semibold text-zinc-100">Connect Gemini API</h2>
            <p className="text-[11px] text-zinc-400">
              Saved locally in <code className="font-mono text-zinc-300">~/.yoo/.env</code>. Starts in safe{" "}
              <span className="text-amber-300">Dry-Run</span>.
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={handleOpenAiStudio}
          className="inline-flex shrink-0 items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium text-emerald-400 transition-colors hover:bg-emerald-500/10 hover:text-emerald-300"
        >
          Get key
          <ExternalLink className="h-3 w-3" />
        </button>
      </div>

      <div className="flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.04] px-2.5 py-2 focus-within:border-emerald-400/50">
        <input
          type={showKey ? "text" : "password"}
          aria-label="Gemini API key"
          value={apiKey}
          onChange={(e) => {
            setApiKey(e.target.value);
            setTestResult(null);
          }}
          placeholder="AIzaSy..."
          className="w-full bg-transparent font-mono text-xs text-zinc-100 placeholder-zinc-500 focus:outline-none"
        />
        <button
          type="button"
          onClick={() => setShowKey((v) => !v)}
          className="rounded p-1 text-zinc-400 hover:text-zinc-200"
          title={showKey ? "Hide key" : "Show key"}
          aria-label={showKey ? "Hide API key" : "Show API key"}
        >
          {showKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
        </button>
        <button
          type="button"
          onClick={() => void handlePaste()}
          className="rounded p-1 text-zinc-400 hover:text-zinc-200"
          title="Paste"
          aria-label="Paste API key from clipboard"
        >
          <ClipboardPaste className="h-3.5 w-3.5" />
        </button>
      </div>

      {testResult && (
        <div
          className={`flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-[11px] ${
            testResult.valid ? "bg-emerald-500/15 text-emerald-300" : "bg-red-500/15 text-red-300"
          }`}
        >
          {testResult.valid ? (
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
          ) : (
            <AlertCircle className="h-3.5 w-3.5 shrink-0 text-red-400" />
          )}
          <span className="truncate">
            {testResult.valid
              ? `Connected (${testResult.latency_ms} ms) — running Dry-Run reticle demo`
              : testResult.error || "Invalid key"}
          </span>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleZeroKeyMode("ollama")}
            className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-[11px] text-zinc-300 transition-colors hover:bg-white/10"
          >
            <Cpu className="h-3 w-3 text-sky-400" />
            Use Local Ollama
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleZeroKeyMode("demo")}
            className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1.5 text-[11px] text-zinc-300 transition-colors hover:bg-white/10"
          >
            <Sparkles className="h-3 w-3 text-amber-400" />
            Try Demo Mode
          </button>
        </div>

        <button
          type="button"
          disabled={busy}
          onClick={() => void handleTestAndSave()}
          className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-400 px-3 py-1.5 text-[11px] font-semibold text-black transition-transform hover:bg-emerald-300 active:scale-95 disabled:opacity-60"
        >
          {busy && <Loader2 className="h-3 w-3 animate-spin" />}
          Test &amp; Save Key
        </button>
      </div>
    </div>
  );
}
