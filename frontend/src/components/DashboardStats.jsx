import React from "react";
import { Activity, CheckCircle2, AlertOctagon, Percent, PieChart } from "lucide-react";

export default function DashboardStats({ stats }) {
  if (!stats || stats.total_predictions === 0) {
    return (
      <div className="glass-card animate-fade-in" style={{ textAlign: "center", padding: "3rem 1.5rem" }}>
        <PieChart size={40} color="var(--emerald-400)" style={{ margin: "0 auto 1rem auto", opacity: 0.8 }} />
        <h3 style={{ fontSize: "1.25rem", fontWeight: 700, color: "var(--text-main)", marginBottom: "0.5rem" }}>
          No Prediction Data Available Yet
        </h3>
        <p style={{ fontSize: "0.9rem", color: "var(--text-muted)", maxWidth: "450px", margin: "0 auto" }}>
          Run your first plant leaf diagnosis using the Diagnose tab. Diagnostic metrics, health ratios, and pathogen frequencies will populate here automatically.
        </p>
      </div>
    );
  }

  const { total_predictions, healthy_count, diseased_count, low_confidence_count, average_confidence, disease_distribution } = stats;
  const avgConfPercent = Math.round(average_confidence * 1000) / 10;

  return (
    <div className="animate-fade-in" style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      
      {/* 4 Stat Cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "1rem" }}>
        
        {/* Total */}
        <div className="glass-card" style={{ display: "flex", alignItems: "center", gap: "1rem" }}>
          <div style={{ background: "rgba(16, 185, 129, 0.15)", padding: "0.85rem", borderRadius: "12px", color: "var(--emerald-400)" }}>
            <Activity size={24} />
          </div>
          <div>
            <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", textTransform: "uppercase" }}>Total Diagnoses</div>
            <div style={{ fontSize: "1.6rem", fontWeight: 800, color: "var(--text-main)" }}>{total_predictions}</div>
          </div>
        </div>

        {/* Healthy */}
        <div className="glass-card" style={{ display: "flex", alignItems: "center", gap: "1rem" }}>
          <div style={{ background: "rgba(16, 185, 129, 0.15)", padding: "0.85rem", borderRadius: "12px", color: "var(--emerald-400)" }}>
            <CheckCircle2 size={24} />
          </div>
          <div>
            <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", textTransform: "uppercase" }}>Healthy Foliage</div>
            <div style={{ fontSize: "1.6rem", fontWeight: 800, color: "var(--emerald-400)" }}>{healthy_count}</div>
          </div>
        </div>

        {/* Diseased */}
        <div className="glass-card" style={{ display: "flex", alignItems: "center", gap: "1rem" }}>
          <div style={{ background: "rgba(239, 68, 68, 0.15)", padding: "0.85rem", borderRadius: "12px", color: "#f87171" }}>
            <AlertOctagon size={24} />
          </div>
          <div>
            <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", textTransform: "uppercase" }}>Diseased Crops</div>
            <div style={{ fontSize: "1.6rem", fontWeight: 800, color: "#f87171" }}>{diseased_count}</div>
          </div>
        </div>

        {/* Average Confidence */}
        <div className="glass-card" style={{ display: "flex", alignItems: "center", gap: "1rem" }}>
          <div style={{ background: "rgba(59, 130, 246, 0.15)", padding: "0.85rem", borderRadius: "12px", color: "#60a5fa" }}>
            <Percent size={24} />
          </div>
          <div>
            <div style={{ fontSize: "0.8rem", color: "var(--text-muted)", textTransform: "uppercase" }}>Avg Confidence</div>
            <div style={{ fontSize: "1.6rem", fontWeight: 800, color: "#60a5fa" }}>{avgConfPercent}%</div>
          </div>
        </div>

      </div>

      {/* Disease Distribution Breakdown */}
      {disease_distribution && Object.keys(disease_distribution).length > 0 && (
        <div className="glass-card">
          <h3 style={{ fontSize: "1.15rem", fontWeight: 700, color: "var(--text-main)", marginBottom: "1rem" }}>
            Observed Pathogen Frequency Breakdown
          </h3>

          <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
            {Object.entries(disease_distribution).map(([diseaseName, count]) => {
              const freqPct = Math.round((count / total_predictions) * 100);
              return (
                <div key={diseaseName}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.85rem", marginBottom: "0.25rem" }}>
                    <span style={{ fontWeight: 600, color: "var(--text-main)" }}>{diseaseName}</span>
                    <span style={{ color: "var(--text-muted)" }}>{count} ({freqPct}%)</span>
                  </div>
                  <div style={{ height: "6px", background: "rgba(255, 255, 255, 0.08)", borderRadius: "999px", overflow: "hidden" }}>
                    <div style={{ height: "100%", width: `${freqPct}%`, background: "var(--emerald-500)", borderRadius: "999px" }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

    </div>
  );
}
