import { AlertCircle, RefreshCw } from "lucide-react";

export function LoadingState({ message = "Loading telemetry and model data..." }: { message?: string }) {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="apple-card p-5 animate-pulse">
            <div className="h-3 w-24 rounded bg-black/10" />
            <div className="mt-4 h-7 w-20 rounded bg-black/10" />
            <div className="mt-3 h-3 w-36 rounded bg-black/5" />
          </div>
        ))}
      </div>
      <div className="apple-card p-10 text-center text-sm text-[#86868B]">{message}</div>
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="apple-card p-8 text-center max-w-xl mx-auto my-8">
      <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-full bg-[#FF3B30]/10 text-[#C91C15]">
        <AlertCircle className="h-5 w-5" />
      </div>
      <h3 className="mt-3 text-[16px] font-semibold text-[#1D1D1F]">
        Unable to Load Data
      </h3>
      <p className="mt-1.5 text-[13px] text-[#86868B] leading-relaxed">{message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="mt-4 inline-flex items-center gap-1.5 rounded-full bg-[#0071E3] px-4 py-2 text-[13px] font-medium text-white transition hover:bg-[#0062C4]"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Retry
        </button>
      )}
    </div>
  );
}
