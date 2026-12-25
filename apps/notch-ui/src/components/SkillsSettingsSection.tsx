import { authFetch } from "../lib/brainAuth";
import { useCallback, useEffect, useState } from "react";
import { BookOpen, Check, Download, Loader2, Trash2, Upload, X } from "lucide-react";
import type { LessonEntry, SkillSummary } from "../types";

interface SkillsSettingsSectionProps {
  brainUrl: string;
  refreshToken?: number;
}

export function SkillsSettingsSection({ brainUrl, refreshToken = 0 }: SkillsSettingsSectionProps) {
  const [skills, setSkills] = useState<SkillSummary[]>([]);
  const [activeIds, setActiveIds] = useState<Set<string>>(new Set());
  const [lessons, setLessons] = useState<LessonEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [importUrl, setImportUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ tone: "ok" | "err"; text: string } | null>(null);

  const loadData = useCallback(async () => {
    try {
      const [skResp, lsResp] = await Promise.all([
        authFetch(`${brainUrl}/api/skills`),
        authFetch(`${brainUrl}/api/lessons`),
      ]);
      if (skResp.ok) {
        const skData = await skResp.json();
        setSkills(Array.isArray(skData.skills) ? skData.skills : []);
        const activeList: SkillSummary[] = Array.isArray(skData.active) ? skData.active : [];
        setActiveIds(new Set(activeList.map((s) => s.id)));
      }
      if (lsResp.ok) {
        const lsData = await lsResp.json();
        setLessons(Array.isArray(lsData.lessons) ? lsData.lessons : []);
      }
      if (!skResp.ok || !lsResp.ok) {
        setNotice({ tone: "err", text: "Failed to load skills/lessons." });
      }
    } catch {
      setNotice({ tone: "err", text: "Brain server unreachable." });
    } finally {
      setLoading(false);
    }
  }, [brainUrl]);

  useEffect(() => {
    void loadData();
  }, [loadData, refreshToken]);

  const handleToggleSkill = async (skill: SkillSummary) => {
    setNotice(null);
    try {
      const resp = await authFetch(`${brainUrl}/api/skills/toggle`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ skill_id: skill.id, enabled: !skill.enabled }),
      });
      if (!resp.ok) {
        setNotice({ tone: "err", text: `Failed to toggle ${skill.name} (${resp.status})` });
        return;
      }
      await loadData();
    } catch (err) {
      setNotice({ tone: "err", text: err instanceof Error ? err.message : "Toggle failed" });
    }
  };

  const handleDeleteSkill = async (skillId: string) => {
    setNotice(null);
    try {
      const resp = await authFetch(`${brainUrl}/api/skills/${encodeURIComponent(skillId)}`, {
        method: "DELETE",
      });
      if (!resp.ok) {
        setNotice({ tone: "err", text: `Failed to remove ${skillId} (${resp.status})` });
        return;
      }
      setNotice({ tone: "ok", text: `Removed ${skillId}` });
      await loadData();
    } catch (err) {
      setNotice({ tone: "err", text: err instanceof Error ? err.message : "Delete failed" });
    }
  };

  const handleImportUrl = async () => {
    const trimmed = importUrl.trim();
    if (!trimmed) return;
    setBusy(true);
    setNotice(null);
    try {
      const resp = await authFetch(`${brainUrl}/api/skills/import`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: trimmed }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        setNotice({ tone: "err", text: data.detail || "Import failed" });
      } else {
        setImportUrl("");
        setNotice({ tone: "ok", text: `Imported ${data.imported?.length ?? 0} skill(s)` });
        await loadData();
      }
    } catch (err) {
      setNotice({ tone: "err", text: err instanceof Error ? err.message : "Network error" });
    } finally {
      setBusy(false);
    }
  };

  const handleImportFile = async (files: FileList | null) => {
    const file = files?.[0];
    if (!file) return;
    setBusy(true);
    setNotice(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const resp = await authFetch(`${brainUrl}/api/skills/import-file`, {
        method: "POST",
        body: form,
      });
      const data = await resp.json();
      if (!resp.ok) {
        setNotice({ tone: "err", text: data.detail || "File import failed" });
      } else {
        setNotice({ tone: "ok", text: `Imported ${data.imported?.length ?? 0} skill(s)` });
        await loadData();
      }
    } catch (err) {
      setNotice({ tone: "err", text: err instanceof Error ? err.message : "Upload error" });
    } finally {
      setBusy(false);
    }
  };

  const handleLessonStatus = async (lessonId: string, status: "active" | "disabled") => {
    setNotice(null);
    try {
      const resp = await authFetch(`${brainUrl}/api/lessons/${encodeURIComponent(lessonId)}/status`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
      });
      if (!resp.ok) {
        setNotice({ tone: "err", text: `Failed to update rule (${resp.status})` });
        return;
      }
      await loadData();
    } catch (err) {
      setNotice({ tone: "err", text: err instanceof Error ? err.message : "Update failed" });
    }
  };

  const candidates = lessons.filter((l) => l.status === "candidate");
  const activeLessonCount = lessons.filter((l) => l.status === "active").length;

  return (
    <div className="space-y-2 rounded-xl border border-white/10 bg-white/[0.03] p-2.5 text-[11px]">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-medium text-zinc-200">
          <BookOpen className="h-3.5 w-3.5 text-emerald-400" />
          <span>Skill Library &amp; Learning</span>
        </div>
        <span className="font-mono text-[10px] text-zinc-400">
          {skills.filter((s) => s.enabled).length} on · {activeLessonCount} learned
        </span>
      </div>

      {/* Candidate Lessons Approval Strip */}
      {candidates.length > 0 && (
        <div className="space-y-1.5 rounded-lg border border-amber-400/25 bg-amber-500/10 p-2">
          <div className="font-mono text-[9px] uppercase tracking-wider text-amber-300">
            Pending Learned Rules ({candidates.length})
          </div>
          {candidates.slice(0, 3).map((lesson) => (
            <div key={lesson.id} className="flex items-start justify-between gap-2 text-[10px]">
              <div className="min-w-0">
                <span className="mr-1 rounded bg-white/10 px-1 py-0.5 font-mono text-[9px] text-zinc-200">
                  {lesson.scope_type}:{lesson.scope_key}
                </span>
                <span className="text-zinc-200">{lesson.rule_text}</span>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  title="Approve rule"
                  onClick={() => void handleLessonStatus(lesson.id, "active")}
                  className="rounded bg-emerald-400/20 p-1 text-emerald-300 transition-colors hover:bg-emerald-400/35"
                >
                  <Check className="h-3 w-3" />
                </button>
                <button
                  type="button"
                  title="Dismiss rule"
                  onClick={() => void handleLessonStatus(lesson.id, "disabled")}
                  className="rounded bg-white/10 p-1 text-zinc-300 transition-colors hover:bg-rose-500/25 hover:text-rose-300"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Skill Toggles */}
      <div className="max-h-28 space-y-1 overflow-y-auto pr-0.5 notch-scroll">
        {loading ? (
          <div className="flex items-center gap-1.5 px-2 py-2 font-mono text-[10px] text-zinc-400">
            <Loader2 className="h-3 w-3 animate-spin" />
            Loading skills...
          </div>
        ) : skills.length === 0 ? (
          <div className="px-2 py-2 font-mono text-[10px] text-zinc-500">
            No skills installed yet. Import a SKILL.md or .zip below.
          </div>
        ) : (
          skills.map((skill) => {
            const isActive = activeIds.has(skill.id);
            return (
              <div
                key={skill.id}
                className="flex items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-black/60 px-2 py-1"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="truncate font-medium text-zinc-200">{skill.name}</span>
                    {isActive && (
                      <span className="shrink-0 rounded bg-emerald-500/20 px-1 py-0.2 font-mono text-[8px] uppercase text-emerald-300">
                        active
                      </span>
                    )}
                  </div>
                  <div className="font-mono text-[9px] text-zinc-500">
                    {skill.source} · {skill.category} · p{skill.priority}
                  </div>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  {skill.source !== "bundled" && (
                    <button
                      type="button"
                      title="Delete skill"
                      aria-label={`Delete ${skill.name}`}
                      onClick={() => void handleDeleteSkill(skill.id)}
                      className="rounded p-1 text-zinc-500 transition-colors hover:bg-rose-500/20 hover:text-rose-300"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                  <button
                    type="button"
                    aria-label={`Toggle ${skill.name}`}
                    onClick={() => void handleToggleSkill(skill)}
                    className={`rounded-md px-1.5 py-0.5 font-mono text-[9px] uppercase transition-colors ${
                      skill.enabled
                        ? "bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/30"
                        : "bg-white/10 text-zinc-400 hover:bg-white/15"
                    }`}
                  >
                    {skill.enabled ? "On" : "Off"}
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* Import from HTTPS URL or File */}
      <div className="flex items-center gap-1.5 pt-0.5">
        <input
          type="text"
          aria-label="Skill import URL"
          value={importUrl}
          onChange={(e) => setImportUrl(e.target.value)}
          placeholder="https://.../SKILL.md or .zip"
          className="min-w-0 flex-1 rounded-lg border border-white/10 bg-black px-2 py-1 font-mono text-[10px] text-zinc-200 placeholder-zinc-500 focus:border-emerald-400/50 focus:outline-none"
        />
        <button
          type="button"
          disabled={busy || !importUrl.trim()}
          onClick={() => void handleImportUrl()}
          title="Import skill pack from HTTPS URL"
          className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-white/10 bg-white/[0.06] px-2 py-1 text-[10px] text-zinc-200 transition-colors hover:bg-white/12 disabled:opacity-40"
        >
          {busy ? <Loader2 className="h-3 w-3 animate-spin" /> : <Download className="h-3 w-3" />}
          URL
        </button>
        <label
          title="Upload .md or .zip skill pack"
          className="inline-flex shrink-0 cursor-pointer items-center gap-1 rounded-lg border border-white/10 bg-white/[0.06] px-2 py-1 text-[10px] text-zinc-200 transition-colors hover:bg-white/12"
        >
          <Upload className="h-3 w-3" />
          File
          <input
            type="file"
            accept=".md,.zip"
            className="hidden"
            onChange={(e) => {
              void handleImportFile(e.target.files);
              e.target.value = "";
            }}
          />
        </label>
      </div>

      {notice && (
        <div className={`font-mono text-[10px] ${notice.tone === "ok" ? "text-emerald-400" : "text-rose-400"}`}>
          {notice.text}
        </div>
      )}
    </div>
  );
}
