import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { SimulationProvider } from "./context/SimulationContext";
import { DashboardLayout } from "./layouts/DashboardLayout";
import { FailurePrediction } from "./pages/FailurePrediction";
import { MachineMonitoring } from "./pages/MachineMonitoring";
import { MaintenanceInsights } from "./pages/MaintenanceInsights";
import { ModelPerformance } from "./pages/ModelPerformance";
import { Overview } from "./pages/Overview";
import { dashboardApi } from "./services/api";
import type { HealthStatus, PageId } from "./types/dashboard";

export default function App() {
  const [activePage, setActivePage] = useState<PageId>("overview");
  const [health, setHealth] = useState<HealthStatus | null>(null);

  useEffect(() => {
    dashboardApi
      .getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  const renderPage = () => {
    switch (activePage) {
      case "overview":
        return <Overview />;
      case "monitoring":
        return <MachineMonitoring />;
      case "prediction":
        return <FailurePrediction />;
      case "performance":
        return <ModelPerformance />;
      case "maintenance":
        return <MaintenanceInsights />;
    }
  };

  return (
    <SimulationProvider>
      <DashboardLayout activePage={activePage} onNavigate={setActivePage} health={health}>
        <AnimatePresence mode="wait">
          <motion.div
            key={activePage}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.18, ease: "easeOut" }}
          >
            {renderPage()}
          </motion.div>
        </AnimatePresence>
      </DashboardLayout>
    </SimulationProvider>
  );
}
