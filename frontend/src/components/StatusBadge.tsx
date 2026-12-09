import type { RiskLevel } from "../types/dashboard";

const toneMap: Record<string, string> = {
  Low: "bg-[#28CD41]/14 text-[#1B7A2B] border-[#28CD41]/25",
  Healthy: "bg-[#28CD41]/14 text-[#1B7A2B] border-[#28CD41]/25",
  Medium: "bg-[#FF9F0A]/14 text-[#A85B00] border-[#FF9F0A]/25",
  "At Risk": "bg-[#FF9F0A]/14 text-[#A85B00] border-[#FF9F0A]/25",
  Monitor: "bg-[#0071E3]/10 text-[#0071E3] border-[#0071E3]/20",
  High: "bg-[#FF6B00]/14 text-[#B83E00] border-[#FF6B00]/25",
  Critical: "bg-[#FF3B30]/14 text-[#C91C15] border-[#FF3B30]/25",
  Unknown: "bg-black/5 text-[#86868B] border-black/10",
};

const dotMap: Record<string, string> = {
  Low: "bg-[#28CD41]",
  Healthy: "bg-[#28CD41]",
  Medium: "bg-[#FF9F0A]",
  "At Risk": "bg-[#FF9F0A]",
  Monitor: "bg-[#0071E3]",
  High: "bg-[#FF6B00]",
  Critical: "bg-[#FF3B30]",
  Unknown: "bg-[#86868B]",
};

export function StatusBadge({ label }: { label: RiskLevel | string }) {
  const cls = toneMap[label] || toneMap.Unknown;
  const dot = dotMap[label] || dotMap.Unknown;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[12px] font-medium ${cls}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {label}
    </span>
  );
}
