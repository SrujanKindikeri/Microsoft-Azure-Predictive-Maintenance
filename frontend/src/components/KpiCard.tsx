import type { ReactNode } from "react";

interface KpiCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  badge?: string;
  badgeTone?: "blue" | "green" | "orange" | "red" | "neutral";
  icon?: ReactNode;
}

const badgeStyles: Record<NonNullable<KpiCardProps["badgeTone"]>, string> = {
  blue: "bg-[#0071E3]/10 text-[#0071E3]",
  green: "bg-[#28CD41]/15 text-[#1B7A2B]",
  orange: "bg-[#FF9F0A]/15 text-[#A85B00]",
  red: "bg-[#FF3B30]/12 text-[#C91C15]",
  neutral: "bg-black/5 text-[#86868B]",
};

export function KpiCard({
  title,
  value,
  subtitle,
  badge,
  badgeTone = "neutral",
  icon,
}: KpiCardProps) {
  return (
    <div className="apple-card p-5 transition-all duration-200 hover:shadow-apple-hover">
      <div className="flex items-start justify-between gap-3">
        <span className="text-[13px] font-medium text-[#86868B] tracking-tight">
          {title}
        </span>
        {icon && (
          <span className="flex h-8 w-8 items-center justify-center rounded-full bg-[#F5F5F7] text-[#1D1D1F]">
            {icon}
          </span>
        )}
      </div>
      <div className="mt-3 flex items-baseline justify-between gap-2">
        <span className="text-[28px] font-semibold tracking-tight text-[#1D1D1F] tabular-nums">
          {value}
        </span>
        {badge && (
          <span
            className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-medium ${badgeStyles[badgeTone]}`}
          >
            {badge}
          </span>
        )}
      </div>
      {subtitle && (
        <p className="mt-1.5 text-[12px] text-[#86868B] leading-relaxed">{subtitle}</p>
      )}
    </div>
  );
}
