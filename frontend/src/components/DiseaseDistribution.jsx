import React from "react";
import { BarChart3 } from "lucide-react";

export default function DiseaseDistribution({ distribution = {}, totalPredictions = 0 }) {
  // Sort descending by count
  const entries = Object.entries(distribution)
    .filter(([_, count]) => count > 0)
    .sort((a, b) => b[1] - a[1]);

  const maxCount = entries.length > 0 ? Math.max(...entries.map(([_, c]) => c)) : 1;

  return (
    <div className="card" style={{ padding: "1.5rem" }} role="region" aria-label="Disease distribution">
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          marginBottom: "1.25rem",
          borderBottom: "1px solid var(--border-subtle)",
          paddingBottom: "0.75rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
          <div
            style={{
              padding: "0.4rem",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--emerald-50)",
              color: "var(--emerald-700)",
              display: "flex",
            }}
          >
            <BarChart3 size={18} />
          </div>
          <div>
            <h3
              style={{
                fontSize: "1.05rem",
                fontWeight: 700,
                color: "var(--text-primary)",
                margin: 0,
              }}
            >
              Disease Distribution
            </h3>
            <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
              Frequency of identified plant conditions
            </span>
          </div>
        </div>
        <span className="badge badge-neutral" style={{ fontSize: "0.75rem" }}>
          {entries.length} {entries.length === 1 ? "Condition" : "Conditions"}
        </span>
      </div>

      {entries.length === 0 ? (
        <div
          style={{
            padding: "2rem 1rem",
            textAlign: "center",
            color: "var(--text-muted)",
            fontSize: "0.9rem",
            backgroundColor: "var(--bg-muted)",
            borderRadius: "var(--radius-sm)",
          }}
        >
          No disease records found in historical predictions.
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
          {entries.map(([diseaseName, count]) => {
            const percentage = totalPredictions > 0 ? Math.round((count / totalPredictions) * 100) : 0;
            const barWidth = Math.max(8, Math.round((count / maxCount) * 100));
            const isHealthy = diseaseName.toLowerCase().includes("healthy");

            return (
              <div key={diseaseName}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "baseline",
                    marginBottom: "0.3rem",
                    fontSize: "0.875rem",
                  }}
                >
                  <span
                    style={{
                      fontWeight: 600,
                      color: "var(--text-primary)",
                      display: "flex",
                      alignItems: "center",
                      gap: "0.4rem",
                    }}
                  >
                    <span>{diseaseName}</span>
                    {isHealthy && (
                      <span className="badge badge-healthy" style={{ fontSize: "0.7rem", padding: "0.1rem 0.4rem" }}>
                        Healthy
                      </span>
                    )}
                  </span>
                  <div style={{ display: "flex", alignItems: "baseline", gap: "0.5rem" }}>
                    <span style={{ fontWeight: 700, color: "var(--text-primary)" }}>{count}</span>
                    <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>({percentage}%)</span>
                  </div>
                </div>

                <div
                  style={{
                    height: "8px",
                    backgroundColor: "var(--bg-muted)",
                    borderRadius: "999px",
                    overflow: "hidden",
                    border: "1px solid var(--border-subtle)",
                  }}
                  role="progressbar"
                  aria-valuenow={count}
                  aria-valuemin="0"
                  aria-valuemax={maxCount}
                  aria-label={`${diseaseName}: ${count} predictions`}
                >
                  <div
                    style={{
                      width: `${barWidth}%`,
                      height: "100%",
                      backgroundColor: isHealthy ? "var(--emerald-500)" : "var(--status-diseased)",
                      borderRadius: "999px",
                      transition: "width 0.4s ease",
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
