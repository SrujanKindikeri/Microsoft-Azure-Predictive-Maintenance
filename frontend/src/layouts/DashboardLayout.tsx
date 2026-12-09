import { useState, type ReactNode } from "react";
import {
  Activity,
  Cpu,
  Gauge,
  LayoutDashboard,
  Menu,
  ShieldAlert,
  Wrench,
  X,
} from "lucide-react";
import { SimulationControlPanel } from "../components/SimulationControlPanel";
import { useSimulation } from "../context/SimulationContext";
import type { HealthStatus, PageId } from "../types/dashboard";

const NAV_ITEMS: { id: PageId; label: string; icon: ReactNode }[] = [
  { id: "overview", label: "Overview", icon: <LayoutDashboard className="h-4 w-4" /> },
  { id: "monitoring", label: "Machine Monitoring", icon: <Activity className="h-4 w-4" /> },
  { id: "prediction", label: "Failure Prediction", icon: <ShieldAlert className="h-4 w-4" /> },
  { id: "performance", label: "Model Performance", icon: <Gauge className="h-4 w-4" /> },
  { id: "maintenance", label: "Maintenance Insights", icon: <Wrench className="h-4 w-4" /> },
];

export function DashboardLayout({
  activePage,
  onNavigate,
  health,
  children,
}: {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  health: HealthStatus | null;
  children: ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { status: simStatus } = useSimulation();

  const currentLabel = NAV_ITEMS.find((n) => n.id === activePage)?.label || "Overview";

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between p-4">
      <div>
        <div className="flex items-center gap-2.5 px-2.5 py-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#0071E3] text-white shadow-sm">
            <Cpu className="h-4 w-4" />
          </div>
          <div>
            <div className="text-[14px] font-semibold tracking-tight text-[#1D1D1F]">
              Azure PdM
            </div>
            <div className="text-[11px] text-[#86868B]">Predictive Analytics</div>
          </div>
        </div>

        <nav className="mt-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  onNavigate(item.id);
                  setMobileOpen(false);
                }}
                className={`flex w-full items-center gap-2.5 rounded-xl px-3 py-2.5 text-[13px] font-medium transition-all ${
                  active
                    ? "bg-[#0071E3] text-white shadow-sm"
                    : "text-[#1D1D1F]/80 hover:bg-black/[0.04] hover:text-[#1D1D1F]"
                }`}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="rounded-2xl border border-black/[0.06] bg-[#F5F5F7]/80 p-3.5 text-[11px]">
        <div className="flex items-center justify-between">
          <span className="font-medium text-[#1D1D1F]">Backend Status</span>
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium ${
              health?.model_loaded
                ? "bg-[#28CD41]/15 text-[#1B7A2B]"
                : "bg-[#FF9F0A]/15 text-[#A85B00]"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                health?.model_loaded ? "bg-[#28CD41]" : "bg-[#FF9F0A]"
              }`}
            />
            {health?.model_loaded ? "Ready" : "Check API"}
          </span>
        </div>
        <div className="mt-2 text-[#86868B] leading-relaxed">
          Model:{" "}
          <span className="font-medium text-[#1D1D1F]">
            {health?.model_name || "Unavailable"}
          </span>
        </div>
        <div className="mt-0.5 text-[#86868B]">
          Scope: Historical Azure PdM (2015–2016)
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#F5F5F7] text-[#1D1D1F]">
      {/* Desktop Sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 border-r border-black/[0.06] bg-white/85 backdrop-blur-xl lg:block">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <div
            className="fixed inset-0 bg-black/25 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="fixed inset-y-0 left-0 w-72 bg-white shadow-2xl">
            <div className="flex justify-end p-3">
              <button
                onClick={() => setMobileOpen(false)}
                className="rounded-lg p-1.5 text-[#86868B] hover:bg-black/5"
                aria-label="Close navigation"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="lg:pl-64">
        <header className="sticky top-0 z-20 border-b border-black/[0.06] liquid-glass">
          <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6 lg:px-8">
            <div className="flex items-center gap-3">
              <button
                onClick={() => setMobileOpen(true)}
                className="rounded-lg p-1.5 text-[#1D1D1F] hover:bg-black/5 lg:hidden"
                aria-label="Open navigation"
              >
                <Menu className="h-5 w-5" />
              </button>
              <div>
                <h1 className="text-[18px] font-semibold tracking-tight text-[#1D1D1F]">
                  {currentLabel}
                </h1>
                <p className="text-[12px] text-[#86868B]">
                  Microsoft Azure Predictive Maintenance Analytics
                </p>
              </div>
            </div>
            <div className="hidden sm:flex items-center gap-2 rounded-full border border-black/[0.06] bg-white/80 px-3 py-1.5 text-[12px] text-[#86868B]">
              <span
                className={`h-2 w-2 rounded-full ${
                  simStatus?.active
                    ? simStatus.status === "running"
                      ? "bg-[#28CD41] animate-pulse"
                      : "bg-[#FF9F0A]"
                    : "bg-[#0071E3]"
                }`}
              />
              <span>
                {simStatus?.active
                  ? `Historical Replay: ${simStatus.current_timestamp}`
                  : "Dataset: Historical Telemetry (2015–2016)"}
              </span>
            </div>
          </div>
        </header>

        <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
          <SimulationControlPanel />
          {children}
        </main>
      </div>
    </div>
  );
}
