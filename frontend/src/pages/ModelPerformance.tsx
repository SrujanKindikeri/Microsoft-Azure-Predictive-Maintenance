import { useCallback, useEffect, useMemo, useState } from "react";
import { Award, CheckCircle2 } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { SectionCard } from "../components/SectionCard";
import { ErrorState, LoadingState } from "../components/StateViews";
import { useSimulation } from "../context/SimulationContext";
import { dashboardApi, extractErrorMessage } from "../services/api";
import type { ModelPerformanceResponse } from "../types/dashboard";

const MODEL_COLORS: Record<string, string> = {
  "Random Forest": "#0071E3",
  "Gradient Boosting": "#28CD41",
  "Decision Tree": "#FF9F0A",
  "Logistic Regression": "#86868B",
};

export function ModelPerformance() {
  const { status: simStatus } = useSimulation();
  const [data, setData] = useState<ModelPerformanceResponse | null>(null);
  const [selectedCmModel, setSelectedCmModel] = useState<string>("Random Forest");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await dashboardApi.getModelPerformance();
      setData(res);
      setSelectedCmModel(res.best_model_name);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const bestRow = useMemo(() => {
    if (!data) return null;
    return (
      data.comparison.find(
        (r) => r.model_name === data.best_model_name && r.stage === "tuned"
      ) || null
    );
  }, [data]);

  const rocPlotData = useMemo(() => {
    if (!data || !data.curves_available) return [];
    const grid = Array.from({ length: 51 }, (_, i) => Number((i / 50).toFixed(2)));
    return grid.map((fprTarget) => {
      const row: Record<string, number> = { fpr: fprTarget };
      for (const [mName, pts] of Object.entries(data.roc_curves)) {
        let closest = pts[0];
        let minDiff = Infinity;
        for (const pt of pts) {
          const d = Math.abs(pt.fpr - fprTarget);
          if (d < minDiff) {
            minDiff = d;
            closest = pt;
          }
        }
        row[mName] = closest?.tpr ?? 0;
      }
      return row;
    });
  }, [data]);

  const prPlotData = useMemo(() => {
    if (!data || !data.curves_available) return [];
    const grid = Array.from({ length: 51 }, (_, i) => Number((i / 50).toFixed(2)));
    return grid.map((recTarget) => {
      const row: Record<string, number> = { recall: recTarget };
      for (const [mName, pts] of Object.entries(data.pr_curves)) {
        let closest = pts[0];
        let minDiff = Infinity;
        for (const pt of pts) {
          const d = Math.abs(pt.recall - recTarget);
          if (d < minDiff) {
            minDiff = d;
            closest = pt;
          }
        }
        row[mName] = closest?.precision ?? 0;
      }
      return row;
    });
  }, [data]);

  if (loading) return <LoadingState message="Loading Module V model evaluation results..." />;
  if (error || !data) return <ErrorState message={error || "Evaluation data unavailable."} onRetry={load} />;

  const cm = data.confusion_matrices[selectedCmModel];

  return (
    <div className="space-y-6">
      {/* Winner Summary Banner */}
      <div className="apple-card p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-2 rounded-full bg-[#0071E3]/10 px-3 py-1 text-[12px] font-medium text-[#0071E3]">
              <Award className="h-3.5 w-3.5" />
              Selected Production Pipeline: {data.best_model_name}
            </div>
            <h2 className="text-[18px] font-semibold text-[#1D1D1F]">
              Why {data.best_model_name} Was Chosen
            </h2>
            <p className="max-w-3xl text-[13px] text-[#86868B] leading-relaxed">
              {data.selection_rationale} Because failure rows represent ~2% of the dataset, accuracy
              alone is insufficient. Selection prioritized failure-class <strong>F1-score</strong>,{" "}
              <strong>Recall</strong>, and minimizing costly <strong>False Negatives</strong> on the
              chronological test split with a 24-hour purge gap.
            </p>
            {simStatus?.active && (
              <p className="text-[12px] font-medium text-[#0071E3]">
                Simulation Note: Model evaluation metrics below remain static on the saved Module V
                chronological test benchmark and do not change during historical replay.
              </p>
            )}
          </div>
          <div className="rounded-2xl bg-[#F5F5F7] p-3.5 text-[12px] text-[#86868B]">
            <div className="font-semibold text-[#1D1D1F] mb-1">Validation Configuration</div>
            <div>Split: {String(data.validation_strategy.split_strategy ?? "chronological")}</div>
            <div>
              CV: {String(data.validation_strategy.cv_strategy ?? "PurgedChronologicalSplit")} (
              {String(data.validation_strategy.cv_folds ?? 3)} folds)
            </div>
            <div>Purge Gap: {String(data.validation_strategy.gap_hours ?? 24)} hours</div>
          </div>
        </div>
      </div>

      {/* Selected Model KPIs */}
      {bestRow && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <KpiCard
            title="Accuracy"
            value={`${(bestRow.accuracy * 100).toFixed(2)}%`}
            subtitle="Chronological test set"
            icon={<CheckCircle2 className="h-4 w-4" />}
          />
          <KpiCard
            title="Precision (Failure)"
            value={`${(bestRow.precision * 100).toFixed(2)}%`}
            subtitle={`False Positives: ${bestRow.fp}`}
            badgeTone="blue"
            badge="Tuned"
          />
          <KpiCard
            title="Recall (Failure)"
            value={`${(bestRow.recall * 100).toFixed(2)}%`}
            subtitle={`Missed Failures (FN): ${bestRow.fn}`}
            badgeTone="green"
            badge="Priority Metric"
          />
          <KpiCard
            title="F1-Score (Failure)"
            value={bestRow.f1_score.toFixed(4)}
            subtitle={`CV F1: ${bestRow.cv_score?.toFixed(4) ?? "N/A"}`}
            badgeTone="blue"
            badge="Primary Rank"
          />
          <KpiCard
            title="ROC-AUC / PR-AUC"
            value={bestRow.roc_auc ? bestRow.roc_auc.toFixed(4) : "N/A"}
            subtitle={`PR-AUC: ${bestRow.average_precision?.toFixed(4) ?? "N/A"}`}
          />
        </div>
      )}

      {/* ROC & PR Curves */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="ROC Curves (Chronological Test Set)"
          subtitle={
            data.curves_available
              ? "Computed from saved Module V tuned pipelines on data/interim/test.csv"
              : "Evaluation probability curves unavailable"
          }
        >
          {data.curves_available ? (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rocPlotData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" />
                  <XAxis dataKey="fpr" tick={{ fontSize: 11, fill: "#86868B" }} label={{ value: "False Positive Rate", position: "insideBottom", offset: -2, fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#86868B" }} label={{ value: "True Positive Rate", angle: -90, position: "insideLeft", fontSize: 11 }} />
                  <Tooltip contentStyle={{ borderRadius: 12, fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {Object.keys(data.roc_curves).map((mName) => (
                    <Line
                      key={mName}
                      type="monotone"
                      dataKey={mName}
                      stroke={MODEL_COLORS[mName] || "#0071E3"}
                      strokeWidth={2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-[13px] text-[#86868B]">ROC curve inputs unavailable.</p>
          )}
        </SectionCard>

        <SectionCard
          title="Precision-Recall Curves"
          subtitle="Failure-class trade-off under ~2% positive class imbalance"
        >
          {data.curves_available ? (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={prPlotData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E5EA" />
                  <XAxis dataKey="recall" tick={{ fontSize: 11, fill: "#86868B" }} label={{ value: "Recall", position: "insideBottom", offset: -2, fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "#86868B" }} label={{ value: "Precision", angle: -90, position: "insideLeft", fontSize: 11 }} />
                  <Tooltip contentStyle={{ borderRadius: 12, fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {Object.keys(data.pr_curves).map((mName) => (
                    <Line
                      key={mName}
                      type="monotone"
                      dataKey={mName}
                      stroke={MODEL_COLORS[mName] || "#0071E3"}
                      strokeWidth={2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-[13px] text-[#86868B]">Precision-Recall curve inputs unavailable.</p>
          )}
        </SectionCard>
      </div>

      {/* Confusion Matrix + Comparison Table */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <SectionCard
          title="Confusion Matrix"
          subtitle="Select a tuned model to inspect TN / FP / FN / TP counts"
          action={
            <select
              value={selectedCmModel}
              onChange={(e) => setSelectedCmModel(e.target.value)}
              className="rounded-xl border border-black/10 bg-[#F5F5F7] px-3 py-1.5 text-[12px] font-medium"
            >
              {Object.keys(data.confusion_matrices).map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          }
        >
          {cm ? (
            <div className="grid grid-cols-2 gap-3 text-center tabular-nums">
              <div className="rounded-2xl bg-[#28CD41]/12 p-4">
                <div className="text-[11px] font-medium text-[#1B7A2B]">True Negative (TN)</div>
                <div className="mt-1 text-[22px] font-semibold text-[#1D1D1F]">
                  {cm.tn.toLocaleString()}
                </div>
              </div>
              <div className="rounded-2xl bg-[#FF9F0A]/14 p-4">
                <div className="text-[11px] font-medium text-[#A85B00]">False Positive (FP)</div>
                <div className="mt-1 text-[22px] font-semibold text-[#1D1D1F]">
                  {cm.fp.toLocaleString()}
                </div>
              </div>
              <div className="rounded-2xl bg-[#FF3B30]/12 p-4">
                <div className="text-[11px] font-medium text-[#C91C15]">False Negative (FN)</div>
                <div className="mt-1 text-[22px] font-semibold text-[#C91C15]">
                  {cm.fn.toLocaleString()}
                </div>
              </div>
              <div className="rounded-2xl bg-[#0071E3]/12 p-4">
                <div className="text-[11px] font-medium text-[#0071E3]">True Positive (TP)</div>
                <div className="mt-1 text-[22px] font-semibold text-[#1D1D1F]">
                  {cm.tp.toLocaleString()}
                </div>
              </div>
            </div>
          ) : (
            <p className="text-[13px] text-[#86868B]">Confusion matrix unavailable.</p>
          )}
        </SectionCard>

        <SectionCard
          title="Module V Model Comparison"
          subtitle="Actual saved results from artifacts/module_5/results/model_comparison.csv"
          className="lg:col-span-2"
        >
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[12.5px]">
              <thead>
                <tr className="border-b border-black/[0.06] text-[#86868B]">
                  <th className="py-2 font-medium">Model</th>
                  <th className="py-2 font-medium">Stage</th>
                  <th className="py-2 font-medium text-right">CV F1</th>
                  <th className="py-2 font-medium text-right">Accuracy</th>
                  <th className="py-2 font-medium text-right">Precision</th>
                  <th className="py-2 font-medium text-right">Recall</th>
                  <th className="py-2 font-medium text-right">F1</th>
                  <th className="py-2 font-medium text-right">ROC-AUC</th>
                  <th className="py-2 font-medium text-right">FN</th>
                </tr>
              </thead>
              <tbody>
                {data.comparison.map((row, idx) => {
                  const isWinner =
                    row.model_name === data.best_model_name && row.stage === "tuned";
                  return (
                    <tr
                      key={`${row.model_name}-${row.stage}-${idx}`}
                      className={`border-b border-black/[0.04] last:border-0 ${
                        isWinner ? "bg-[#0071E3]/[0.06] font-medium" : ""
                      }`}
                    >
                      <td className="py-2.5 text-[#1D1D1F]">{row.model_name}</td>
                      <td className="py-2.5 capitalize text-[#86868B]">{row.stage}</td>
                      <td className="py-2.5 text-right tabular-nums">
                        {row.cv_score !== null ? row.cv_score.toFixed(4) : "—"}
                      </td>
                      <td className="py-2.5 text-right tabular-nums">{row.accuracy.toFixed(4)}</td>
                      <td className="py-2.5 text-right tabular-nums">{row.precision.toFixed(4)}</td>
                      <td className="py-2.5 text-right tabular-nums">{row.recall.toFixed(4)}</td>
                      <td className="py-2.5 text-right tabular-nums text-[#0071E3]">
                        {row.f1_score.toFixed(4)}
                      </td>
                      <td className="py-2.5 text-right tabular-nums">
                        {row.roc_auc !== null ? row.roc_auc.toFixed(4) : "N/A"}
                      </td>
                      <td className="py-2.5 text-right tabular-nums">{row.fn}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </SectionCard>
      </div>
    </div>
  );
}
