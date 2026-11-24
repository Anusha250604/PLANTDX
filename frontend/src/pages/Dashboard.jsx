import React, { useState, useEffect, useCallback } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ShieldCheck,
  AlertOctagon,
  Percent,
  RefreshCw,
  PlusCircle,
  HelpCircle,
  TrendingUp,
  BarChart2,
  Info,
} from "lucide-react";
import { getDashboardStats, getPredictionHistory } from "../services/api";
import DashboardStatCard from "../components/DashboardStatCard";
import DiseaseDistribution from "../components/DiseaseDistribution";
import HealthDistribution from "../components/HealthDistribution";
import RecentPredictions from "../components/RecentPredictions";
import LoadingState from "../components/LoadingState";
import ErrorMessage from "../components/ErrorMessage";

export default function Dashboard({ backendHealth }) {
  const [stats, setStats] = useState(null);
  const [recentItems, setRecentItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [statsData, historyData] = await Promise.all([
        getDashboardStats(),
        getPredictionHistory({ page: 1, pageSize: 5 }),
      ]);
      setStats(statsData);
      setRecentItems(historyData.items || []);
    } catch (err) {
      setError(err.message || "Failed to load dashboard data. Please verify backend server connection.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  if (loading) {
    return (
      <div style={{ padding: "3rem 0" }}>
        <LoadingState message="Loading diagnostic activity statistics..." />
      </div>
    );
  }

  if (error) {
    return (
      <div style={{ padding: "2rem 0" }}>
        <ErrorMessage message={error} onRetry={loadData} />
      </div>
    );
  }

  const total = stats?.total_predictions ?? 0;
  const isZero = total === 0;

  return (
    <div style={{ padding: "2rem 0 3.5rem" }}>
      {/* Page Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          marginBottom: "2rem",
          flexWrap: "wrap",
          gap: "1rem",
        }}
      >
        <div>
          <div
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "0.4rem",
              backgroundColor: "var(--emerald-50)",
              color: "var(--emerald-800)",
              fontSize: "0.8rem",
              fontWeight: 700,
              padding: "0.25rem 0.65rem",
              borderRadius: "999px",
              marginBottom: "0.5rem",
              border: "1px solid var(--emerald-100)",
            }}
          >
            <Activity size={13} />
            <span>Telemetry & Analytics</span>
          </div>
          <h1
            style={{
              fontSize: "2rem",
              fontWeight: 800,
              color: "var(--text-primary)",
              lineHeight: 1.2,
              margin: 0,
            }}
          >
            Diagnostic Dashboard
          </h1>
          <p
            style={{
              color: "var(--text-secondary)",
              fontSize: "0.95rem",
              marginTop: "0.35rem",
              marginBottom: 0,
            }}
          >
            Overview of historical PlantDx foliar analyses, disease prevalence, and model performance.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap" }}>
          <button
            onClick={loadData}
            className="btn btn-secondary"
            style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}
            aria-label="Refresh dashboard statistics"
          >
            <RefreshCw size={15} />
            <span>Refresh</span>
          </button>

          <Link
            to="/diagnose"
            className="btn btn-primary"
            style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}
          >
            <PlusCircle size={16} />
            <span>New Diagnosis</span>
          </Link>
        </div>
      </div>

      {/* Empty State */}
      {isZero ? (
        <div
          className="card"
          style={{
            padding: "3.5rem 2rem",
            textAlign: "center",
            maxWidth: "600px",
            margin: "2rem auto",
          }}
        >
          <div
            style={{
              width: "56px",
              height: "56px",
              borderRadius: "50%",
              backgroundColor: "var(--emerald-50)",
              color: "var(--emerald-600)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              margin: "0 auto 1.25rem",
            }}
          >
            <Activity size={28} />
          </div>
          <h2
            style={{
              fontSize: "1.4rem",
              fontWeight: 700,
              color: "var(--text-primary)",
              marginBottom: "0.5rem",
            }}
          >
            No analysis activity yet
          </h2>
          <p
            style={{
              color: "var(--text-secondary)",
              fontSize: "0.95rem",
              lineHeight: 1.5,
              marginBottom: "1.75rem",
            }}
          >
            Your prediction statistics, disease frequencies, and explainability insights will appear here
            after you analyze your first plant leaf.
          </p>
          <Link
            to="/diagnose"
            className="btn btn-primary"
            style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem", padding: "0.65rem 1.4rem" }}
          >
            <PlusCircle size={18} />
            <span>Analyze a Leaf</span>
          </Link>
        </div>
      ) : (
        <>
          {/* Summary Metric Cards */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))",
              gap: "1rem",
              marginBottom: "2rem",
            }}
          >
            <DashboardStatCard
              title="Total Analyses"
              value={stats.total_predictions}
              subtitle="Leaf images evaluated"
              icon={Activity}
              badgeText="All Time"
              badgeType="neutral"
              accentColor="var(--emerald-600)"
              iconBg="var(--emerald-50)"
            />

            <DashboardStatCard
              title="Healthy Foliage"
              value={stats.healthy_count}
              subtitle={`${Math.round((stats.healthy_count / total) * 100)}% of evaluations`}
              icon={ShieldCheck}
              badgeText="Optimal"
              badgeType="healthy"
              accentColor="var(--status-healthy)"
              iconBg="#ecfdf5"
            />

            <DashboardStatCard
              title="Diseased Plants"
              value={stats.diseased_count}
              subtitle={`${Math.round((stats.diseased_count / total) * 100)}% diagnosed positive`}
              icon={AlertOctagon}
              badgeText="Pathology"
              badgeType="diseased"
              accentColor="var(--status-diseased)"
              iconBg="#fef2f2"
            />

            <DashboardStatCard
              title="Average Confidence"
              value={`${(stats.average_confidence * 100).toFixed(1)}%`}
              subtitle={
                stats.min_confidence !== undefined && stats.max_confidence !== undefined
                  ? `Range: ${(stats.min_confidence * 100).toFixed(0)}% – ${(stats.max_confidence * 100).toFixed(0)}%`
                  : "EfficientNet-B0 probability"
              }
              icon={Percent}
              badgeText="Top-1 Prob"
              badgeType="neutral"
              accentColor="#0284c7"
              iconBg="#e0f2fe"
            />
          </div>

          {/* Confidence Insights Banner */}
          <div
            className="card"
            style={{
              padding: "1rem 1.25rem",
              marginBottom: "2rem",
              backgroundColor: "var(--bg-muted)",
              border: "1px solid var(--border-subtle)",
              display: "flex",
              alignItems: "flex-start",
              gap: "0.75rem",
            }}
          >
            <Info size={18} color="var(--emerald-700)" style={{ flexShrink: 0, marginTop: "2px" }} />
            <div style={{ fontSize: "0.83rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
              <strong style={{ color: "var(--text-primary)" }}>Confidence Insight: </strong>
              Model confidence reflects the classifier's predicted probability across 38 PlantVillage categories,
              not a guarantee of biological certainty. Field inspection and agronomic context should always accompany
              automated recommendations.
            </div>
          </div>

          {/* Analytical Charts Grid */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
              gap: "1.5rem",
              marginBottom: "2rem",
            }}
          >
            <DiseaseDistribution
              distribution={stats.disease_distribution}
              totalPredictions={stats.total_predictions}
            />

            <HealthDistribution
              healthyCount={stats.healthy_count}
              diseasedCount={stats.diseased_count}
              lowConfidenceCount={stats.low_confidence_count}
              totalPredictions={stats.total_predictions}
            />
          </div>

          {/* Recent Predictions Section */}
          <RecentPredictions items={recentItems} />
        </>
      )}
    </div>
  );
}
