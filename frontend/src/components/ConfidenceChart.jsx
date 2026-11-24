import React from "react";
import { BarChart2 } from "lucide-react";

export default function ConfidenceChart({ topPredictions }) {
  if (!topPredictions || topPredictions.length === 0) return null;

  return (
    <div className="glass-card animate-fade-in">
      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "1rem" }}>
        <BarChart2 size={20} color="var(--emerald-400)" />
        <h3 style={{ fontSize: "1.1rem", fontWeight: 700, color: "var(--text-main)" }}>
          Top Model Candidate Probabilities
        </h3>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
        {topPredictions.map((item, idx) => {
          const percent = Math.round(item.confidence * 1000) / 10;
          const isHealthy = item.class_name?.toLowerCase().includes("healthy") || item.disease?.toLowerCase().includes("healthy");

          return (
            <div key={idx} style={{ background: "rgba(255, 255, 255, 0.02)", padding: "0.75rem", borderRadius: "8px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.35rem" }}>
                <div>
                  <span style={{ fontWeight: 600, fontSize: "0.92rem", color: "var(--text-main)" }}>
                    {item.plant} &bull; {item.disease}
                  </span>
                  <span style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginLeft: "0.5rem" }}>
                    ({item.class_name})
                  </span>
                </div>
                <span style={{ fontWeight: 700, fontSize: "0.95rem", color: isHealthy ? "var(--emerald-400)" : "#fca5a5" }}>
                  {percent}%
                </span>
              </div>

              {/* Bar track */}
              <div style={{ height: "6px", background: "rgba(255, 255, 255, 0.08)", borderRadius: "999px", overflow: "hidden" }}>
                <div
                  style={{
                    height: "100%",
                    width: `${percent}%`,
                    background: isHealthy 
                      ? "linear-gradient(90deg, #059669, #34d399)" 
                      : "linear-gradient(90deg, #dc2626, #f87171)",
                    borderRadius: "999px",
                    transition: "width 0.6s ease"
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <p style={{ fontSize: "0.75rem", color: "var(--text-dim)", marginTop: "1rem", textAlign: "right" }}>
        Probabilities represent normalized softmax distribution over all classes.
      </p>
    </div>
  );
}
