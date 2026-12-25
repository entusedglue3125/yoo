import { Component, type ErrorInfo, type ReactNode } from "react";

interface ErrorBoundaryProps {
  children: ReactNode;
  label?: string;
  compact?: boolean;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, message: "" };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || "Unexpected rendering error.",
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[ErrorBoundary${this.props.label ? `:${this.props.label}` : ""}]`, error, info.componentStack);
  }

  private handleReset = (): void => {
    this.setState({ hasError: false, message: "" });
  };

  render(): ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    if (this.props.compact) {
      return (
        <div
          role="alert"
          className="flex h-full flex-col items-center justify-center gap-2 rounded-2xl border border-white/15 bg-white/[0.04] p-4 text-center text-xs text-zinc-200"
        >
          <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
            {this.props.label || "Panel"} Error
          </span>
          <p className="max-w-xs truncate font-mono text-[11px] text-zinc-300">{this.state.message}</p>
          <button
            type="button"
            onClick={this.handleReset}
            className="rounded-full bg-white/15 px-3 py-1 text-[11px] font-medium text-white transition-colors hover:bg-white/25"
          >
            Retry
          </button>
        </div>
      );
    }

    return (
      <div className="flex h-full w-full items-start justify-center bg-transparent pt-0">
        <div
          role="alert"
          className="flex w-[320px] flex-col items-center gap-2 rounded-b-2xl border border-white/15 border-t-0 bg-[#050507] px-4 py-3 text-center text-zinc-100 shadow-2xl"
        >
          <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
            Yoo UI Error
          </span>
          <p className="w-full truncate font-mono text-[11px] text-zinc-300">{this.state.message}</p>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={this.handleReset}
              className="rounded-full bg-white/15 px-3 py-1 text-[11px] font-medium text-white transition-colors hover:bg-white/25"
            >
              Retry
            </button>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="rounded-full bg-white px-3 py-1 text-[11px] font-semibold text-black transition-colors hover:bg-zinc-200"
            >
              Reload
            </button>
          </div>
        </div>
      </div>
    );
  }
}
