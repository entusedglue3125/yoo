import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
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
  const [activeIndex, setActiveIndex] = useState<number>(-1);
  const [coords, setCoords] = useState<MenuCoords>({ left: 0, top: 0, minWidth: 140, maxHeight: 200 });
  const rootRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const listboxRef = useRef<HTMLDivElement | null>(null);
  const listboxId = useId();

  const selected = options.find((o) => o.value === value) ?? { value, label: value };
  const onOpenChangeRef = useRef(onOpenChange);
  onOpenChangeRef.current = onOpenChange;
  const didNotifyOpenRef = useRef(false);

  useEffect(() => {
    if (open) {
      didNotifyOpenRef.current = true;
      onOpenChangeRef.current?.(true);
      const selIdx = options.findIndex((o) => o.value === value);
      setActiveIndex(selIdx >= 0 ? selIdx : options.length > 0 ? 0 : -1);
      return () => {
        didNotifyOpenRef.current = false;
        onOpenChangeRef.current?.(false);
      };
    } else if (didNotifyOpenRef.current) {
      didNotifyOpenRef.current = false;
      onOpenChangeRef.current?.(false);
    }
    return undefined;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  const closeMenu = (restoreFocus = false) => {
    setOpen(false);
    if (restoreFocus) {
      window.requestAnimationFrame(() => triggerRef.current?.focus());
    }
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
    if (!open || activeIndex < 0 || !listboxRef.current) return;
    const el = listboxRef.current.querySelector<HTMLElement>(`[data-option-index="${activeIndex}"]`);
    el?.scrollIntoView({ block: "nearest" });
  }, [open, activeIndex]);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        closeMenu(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        closeMenu(true);
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        e.stopPropagation();
        if (options.length > 0) {
          setActiveIndex((prev) => (prev + 1) % options.length);
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        e.stopPropagation();
        if (options.length > 0) {
          setActiveIndex((prev) => (prev <= 0 ? options.length - 1 : prev - 1));
        }
      } else if (e.key === "Home") {
        e.preventDefault();
        e.stopPropagation();
        if (options.length > 0) setActiveIndex(0);
      } else if (e.key === "End") {
        e.preventDefault();
        e.stopPropagation();
        if (options.length > 0) setActiveIndex(options.length - 1);
      } else if (e.key === "Enter" || e.key === " ") {
        if (activeIndex >= 0 && activeIndex < options.length) {
          e.preventDefault();
          e.stopPropagation();
          onChange(options[activeIndex].value);
          closeMenu(true);
        }
      }
    };
    const handleScroll = (e: Event) => {
      // Allow scrolling inside the open listbox itself
      if (listboxRef.current && e.target instanceof Node && listboxRef.current.contains(e.target)) {
        return;
      }
      closeMenu(false);
    };
    const handleResize = () => closeMenu(false);

    document.addEventListener("pointerdown", handlePointerDown, true);
    document.addEventListener("keydown", handleKeyDown, true);
    window.addEventListener("scroll", handleScroll, true);
    window.addEventListener("resize", handleResize);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown, true);
      document.removeEventListener("keydown", handleKeyDown, true);
      window.removeEventListener("scroll", handleScroll, true);
      window.removeEventListener("resize", handleResize);
    };
  }, [open, activeIndex, options, onChange]);

  const handleTriggerKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (!open && (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Enter" || e.key === " ")) {
      e.preventDefault();
      e.stopPropagation();
      setOpen(true);
    }
  };

  return (
    <div ref={rootRef} className="relative inline-block w-full">
      <button
        ref={triggerRef}
        type="button"
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        onKeyDown={handleTriggerKeyDown}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        className={`flex w-full items-center justify-between gap-1.5 rounded-lg border text-left transition-colors focus:outline-none focus-visible:ring-1 focus-visible:ring-white/40 ${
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
          ref={listboxRef}
          id={listboxId}
          role="listbox"
          aria-label={ariaLabel}
          aria-activedescendant={activeIndex >= 0 ? `${listboxId}-opt-${activeIndex}` : undefined}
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
          {options.map((opt, idx) => {
            const isSelected = opt.value === value;
            const isActive = idx === activeIndex;
            return (
              <button
                key={opt.value}
                id={`${listboxId}-opt-${idx}`}
                data-option-index={idx}
                type="button"
                role="option"
                aria-selected={isSelected}
                onMouseEnter={() => setActiveIndex(idx)}
                onClick={(e) => {
                  e.stopPropagation();
                  onChange(opt.value);
                  closeMenu(true);
                }}
                className={`flex w-full items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left text-[11px] transition-colors ${
                  isSelected
                    ? isActive
                      ? "bg-emerald-500/30 font-medium text-emerald-200"
                      : "bg-emerald-500/20 font-medium text-emerald-300"
                    : isActive
                      ? "bg-white/15 text-white"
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
