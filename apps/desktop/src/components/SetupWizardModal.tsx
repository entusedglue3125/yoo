import { useState } from "react";
import { motion } from "framer-motion";
import { CheckCircle2, ClipboardPaste, ExternalLink, Eye, EyeOff, KeyRound, Loader2, AlertCircle } from "lucide-react";
import type { KeyTestResult, PublicConfig } from "../types";

interface SetupWizardModalProps {
  agentUrl: string;
  onComplete: (config: PublicConfig) => void;
}

export function SetupWizardModal({ agentUrl, onComplete }: SetupWizardModalProps) {
  const [apiKey, setApiKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<KeyTestResult | null>(null);

  const handlePaste = async () => {
    try {
      const clip = await navigator.clipboard.readText();
      if (clip) {
        setApiKey(clip.trim());
        setTestResult(null);
      }
    } catch {
      // Clipboard permission may be denied in some contexts
    }
  };

  const handleOpenAiStudio = () => {
    const url = "https://aistudio.google.com/apikey";
    if (window.yooDesktop?.openExternal) {
      void window.yooDesktop.openExternal(url);
    } else {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  };

  const handleTestAndSave = async () => {
    if (!apiKey.trim()) {
      setTestResult({ valid: false, latency_ms: null, models_count: 0, error: "Please enter your Gemini API key." });
      return;
    }
    setTesting(true);
    setTestResult(null);
    try {
      const testResp = await fetch(`${agentUrl}/api/config/test-key`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: apiKey.trim() }),
      });
      const result: KeyTestResult = await testResp.json();
      setTestResult(result);

      if (result.valid) {
        const saveResp = await fetch(`${agentUrl}/api/config`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ gemini_api_key: apiKey.trim() }),
        });
        const updated: PublicConfig = await saveResp.json();
        setTimeout(() => onComplete(updated), 650);
      }
    } catch (err) {
      setTestResult({
        valid: false,
        latency_ms: null,
        models_count: 0,
        error: err instanceof Error ? err.message : "Could not reach Yoo backend.",
      });
    } finally {
      setTesting(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 12, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: 8, scale: 0.98 }}
      transition={{ duration: 0.22, ease: "easeOut" }}
      className="no-drag mx-4 my-4 rounded-2xl bg-obsidian-900/95 p-6 shadow-glass backdrop-blur-xl"
    >
      <div className="flex items-start gap-3">
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-teal-500/15 text-teal-400">
          <KeyRound className="h-5 w-5" />
        </div>
        <div>
          <h2 className="text-base font-semibold tracking-tight text-zinc-100">Connect Gemini API</h2>
          <p className="mt-1 text-xs leading-relaxed text-zinc-400">
            Yoo stores your key locally in <code className="font-mono text-zinc-300">~/.yoo/.env</code> and connects
            directly to Gemini Live &amp; Vision.
          </p>
        </div>
      </div>

      <div className="mt-5 space-y-3">
        <label className="block text-xs font-medium text-zinc-300" htmlFor="yoo-setup-key">
          Gemini API Key
        </label>
        <div className="flex items-center gap-2 rounded-xl bg-obsidian-950/90 px-3 py-2.5 shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08)] focus-within:shadow-[inset_0_0_0_1px_rgba(45,212,191,0.5)]">
          <input
            id="yoo-setup-key"
            type={showKey ? "text" : "password"}
            value={apiKey}
            onChange={(e) => {
              setApiKey(e.target.value);
              setTestResult(null);
            }}
            placeholder="AIzaSy..."
            className="w-full bg-transparent font-mono text-xs text-zinc-100 placeholder-zinc-600 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => setShowKey((v) => !v)}
            className="rounded-md p-1 text-zinc-400 transition-colors hover:text-zinc-200"
            title={showKey ? "Hide key" : "Show key"}
          >
            {showKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
          </button>
          <button
            type="button"
            onClick={() => void handlePaste()}
            className="rounded-md p-1 text-zinc-400 transition-colors hover:text-zinc-200"
            title="Paste from clipboard"
          >
            <ClipboardPaste className="h-4 w-4" />
          </button>
        </div>

        {testResult && (
          <div
            className={`flex items-start gap-2 rounded-xl px-3 py-2.5 text-xs ${
              testResult.valid
                ? "bg-emerald-500/12 text-emerald-300"
                : "bg-red-500/12 text-red-300"
            }`}
          >
            {testResult.valid ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
            )}
            <span className="leading-relaxed">
              {testResult.valid
                ? `Connected (${testResult.latency_ms} ms) — key verified & saved.`
                : testResult.error || "Invalid API key."}
            </span>
          </div>
        )}

        <div className="flex items-center justify-between pt-2">
          <button
            type="button"
            onClick={handleOpenAiStudio}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-teal-400 transition-colors hover:text-teal-300"
          >
            Get key from Google AI Studio
            <ExternalLink className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            disabled={testing}
            onClick={() => void handleTestAndSave()}
            className="inline-flex items-center gap-2 rounded-xl bg-teal-500 px-4 py-2 text-xs font-semibold text-obsidian-950 transition-transform hover:bg-teal-400 active:scale-95 disabled:opacity-60"
          >
            {testing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Test &amp; Save Key
          </button>
        </div>
      </div>
    </motion.div>
  );
}
