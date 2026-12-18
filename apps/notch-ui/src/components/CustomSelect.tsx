import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";

export interface SelectOption {
  value: string;
  label: string;
  dot?: string;
}

interface CustomSelectProps {
  value: string;
  options: SelectOption[];
  onChange: (value: string) => void;
  ariaLabel?: string;
  compact?: boolean;
  onOpenChange?: (open: boolean) => void;
}

interface MenuCoords {
  left: number;
  top?: number;
  bottom?: number;
  minWidth: number;
  maxHeight: number;
}

export function CustomSelect({
  value,
  options,
  onChange,
  ariaLabel,
  compact = false,
  onOpenChange,
}: CustomSelectProps) {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<MenuCoords>({ left: 0, top: 0, minWidth: 140, maxHeight: 200 });
  const rootRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  const selected = options.find((o) => o.value === value) ?? { value, label: value };
  const onOpenChangeRef = useRef(onOpenChange);
  onOpenChangeRef.current = onOpenChange;
  const didNotifyOpenRef = useRef(false);

  useEffect(() => {
    if (open) {
      didNotifyOpenRef.current = true;
      onOpenChangeRef.current?.(true);
      return () => {
        didNotifyOpenRef.current = false;
        onOpenChangeRef.current?.(false);
      };
    } else if (didNotifyOpenRef.current) {
      didNotifyOpenRef.current = false;
      onOpenChangeRef.current?.(false);
    }
    return undefined;
  }, [open]);

  const updateOpen = (next: boolean) => {
    setOpen(next);
  };

  useLayoutEffect(() => {
    if (!open || !triggerRef.current) return;
    const rect = triggerRef.current.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const menuWidth = Math.max(rect.width, compact ? 132 : 176);
    const clampedLeft = Math.max(12, Math.min(rect.left, vw - menuWidth - 12));
    const spaceBelow = vh - rect.bottom - 12;
    const spaceAbove = rect.top - 12;

    if (spaceBelow >= 120 || spaceBelow >= spaceAbove) {
      setCoords({
        left: clampedLeft,
        top: rect.bottom + 4,
        minWidth: menuWidth,
        maxHeight: Math.max(96, Math.min(220, spaceBelow)),
      });
    } else {
      setCoords({
        left: clampedLeft,
        bottom: vh - rect.top + 4,
        minWidth: menuWidth,
        maxHeight: Math.max(96, Math.min(220, spaceAbove)),
      });
    }
  }, [open, compact]);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        updateOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        updateOpen(false);
      }
    };
    document.addEventListener("pointerdown", handlePointerDown, true);
    document.addEventListener("keydown", handleKeyDown, true);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown, true);
      document.removeEventListener("keydown", handleKeyDown, true);
    };
  }, [open]);

  return (
    <div ref={rootRef} className="relative inline-block w-full">
      <button
        ref={triggerRef}
        type="button"
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          updateOpen(!open);
        }}
        className={`flex w-full items-center justify-between gap-1.5 rounded-lg border text-left transition-colors focus:outline-none ${
          compact
            ? "border-white/10 bg-white/[0.04] px-2 py-0.5 text-[11px] font-medium text-zinc-200 hover:bg-white/[0.08]"
            : "border-white/10 bg-black px-2 py-1 text-[11px] text-zinc-100 hover:border-white/25"
        }`}
      >
        <span className="flex min-w-0 items-center gap-1.5">
          {selected.dot && <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${selected.dot}`} />}
          <span className="truncate">{selected.label}</span>
        </span>
        <ChevronDown
          className={`h-3 w-3 shrink-0 text-zinc-400 transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>

      {open && (
        <div
          role="listbox"
          aria-label={ariaLabel}
          style={{
            position: "fixed",
            left: coords.left,
            top: coords.top,
            bottom: coords.bottom,
            minWidth: coords.minWidth,
            maxHeight: coords.maxHeight,
            zIndex: 9999,
          }}
          className="overflow-y-auto rounded-xl border border-white/15 bg-zinc-950 p-1 shadow-[0_14px_40px_rgba(0,0,0,0.9)] notch-scroll"
        >
          {options.map((opt) => {
            const isSelected = opt.value === value;
            return (
              <button
                key={opt.value}
                type="button"
                role="option"
                aria-selected={isSelected}
                onClick={(e) => {
                  e.stopPropagation();
                  onChange(opt.value);
                  updateOpen(false);
                }}
                className={`flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[11px] transition-colors ${
                  isSelected
                    ? "bg-emerald-500/20 font-medium text-emerald-300"
                    : "text-zinc-200 hover:bg-white/10"
                }`}
              >
                <span className="flex min-w-0 items-center gap-1.5">
                  {opt.dot && <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${opt.dot}`} />}
                  <span className="truncate">{opt.label}</span>
                </span>
                {isSelected && <Check className="h-3 w-3 shrink-0 text-emerald-400" />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
