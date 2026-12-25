import { authFetch } from "../lib/brainAuth";
import { useState } from "react";
import { FileUp, Paperclip, Trash2, UploadCloud } from "lucide-react";
import type { DroppedFileItem } from "../types";

interface DropShelfProps {
  brainUrl: string;
  files: DroppedFileItem[];
  onAdded: (file: DroppedFileItem) => void;
  onRemoved: (id: string) => void;
  fullWidth?: boolean;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DropShelf({ brainUrl, files, onAdded, onRemoved, fullWidth = false }: DropShelfProps) {
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const uploadFiles = async (list: FileList | null) => {
    if (!list) return;
    setError(null);
    for (const file of Array.from(list)) {
      try {
        const form = new FormData();
        form.append("file", file);
        const resp = await authFetch(`${brainUrl}/api/upload`, { method: "POST", body: form });
        if (!resp.ok) {
          setError(`Upload failed for ${file.name} (${resp.status})`);
          continue;
        }
        const item: DroppedFileItem = await resp.json();
        onAdded(item);
      } catch (err) {
        setError(err instanceof Error ? err.message : `Upload failed for ${file.name}`);
      }
    }
  };

  const handleRemove = async (id: string) => {
    setError(null);
    try {
      const resp = await authFetch(`${brainUrl}/api/upload/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!resp.ok) {
        setError(`Could not remove file (${resp.status})`);
        return;
      }
      onRemoved(id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not remove file");
    }
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        void uploadFiles(e.dataTransfer.files);
      }}
      className={`flex h-full flex-col justify-between rounded-2xl border p-3 transition-colors ${
        fullWidth ? "w-full" : "w-40 shrink-0"
      } ${
        dragging
          ? "border-emerald-400/60 bg-emerald-500/10"
          : "border-white/10 bg-white/[0.03]"
      }`}
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-zinc-200">
          <FileUp className="h-3.5 w-3.5 text-emerald-400" />
          Drop Shelf
        </div>
        <span className="font-mono text-[10px] text-zinc-400">
          {files.length > 0 ? `${files.length} attached` : "Context tray"}
        </span>
      </div>

      {files.length === 0 ? (
        <label className="my-2.5 flex flex-1 cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-white/15 bg-white/[0.015] p-4 text-center transition-colors hover:border-white/30 hover:bg-white/[0.03]">
          <UploadCloud className="h-5 w-5 text-zinc-400" />
          <span className="text-xs leading-snug text-zinc-300">
            Drop screenshots, logs, or documents here to attach them to Yoo&apos;s next command
          </span>
          <input
            type="file"
            multiple
            className="hidden"
            onChange={(e) => void uploadFiles(e.target.files)}
          />
        </label>
      ) : (
        <div className="my-2.5 flex-1 space-y-1.5 overflow-y-auto notch-scroll">
          {files.map((f) => (
            <div
              key={f.id}
              className="flex items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-black/80 px-2.5 py-2 text-xs text-zinc-200"
            >
              <span className="flex min-w-0 items-center gap-2">
                <Paperclip className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                <span className="truncate font-medium">{f.filename}</span>
                <span className="shrink-0 font-mono text-[10px] text-zinc-400">{formatBytes(f.size)}</span>
              </span>
              <button
                type="button"
                onClick={() => void handleRemove(f.id)}
                className="shrink-0 rounded-lg p-1 text-zinc-400 hover:bg-white/10 hover:text-red-400"
                title="Remove file"
                aria-label={`Remove ${f.filename}`}
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}

      {error && (
        <div role="alert" className="mb-1.5 rounded-lg bg-red-500/15 px-2 py-1 font-mono text-[10px] text-red-300">
          {error}
        </div>
      )}

      <label className="cursor-pointer rounded-xl border border-white/10 bg-white/[0.06] py-1.5 text-center text-xs font-medium text-zinc-200 transition-colors hover:bg-white/12">
        Browse Files
        <input
          type="file"
          multiple
          className="hidden"
          onChange={(e) => void uploadFiles(e.target.files)}
        />
      </label>
    </div>
  );
}
