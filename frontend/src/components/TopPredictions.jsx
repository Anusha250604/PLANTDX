import React from "react";
import { ListOrdered } from "lucide-react";

export default function TopPredictions({ topPredictions = [] }) {
  if (!topPredictions || !Array.isArray(topPredictions) || topPredictions.length === 0) {
    return null;
  }

  return (
    <div className="card animate-fade-in" style={{ width: "100%" }}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "0.5rem",
          marginBottom: "1rem",
          borderBottom: "1px solid var(--border-subtle)",
          paddingBottom: "0.75rem",
        }}
      >
        <ListOrdered size={18} color="var(--emerald-600)" />
        <h3 style={{ fontSize: "1.05rem", fontWeight: 700, color: "var(--text-main)" }}>
          Top Model Candidate Predictions
        </h3>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
        {topPredictions.map((pred, index) => {
          const className = pred.class || pred.class_name || "";
          const plant = pred.plant || "";
          const disease = pred.disease || "";
          const confidence = typeof pred.confidence === "number" ? pred.confidence : 0;
          const clamped = Math.min(100, Math.max(0, confidence * 100));
          const percentage = clamped.toFixed(2);

          const isHealthy =
            className.toLowerCase().includes("healthy") ||
            disease.toLowerCase().includes("healthy");

          return (
            <div
              key={index}
              style={{
                backgroundColor: "var(--bg-surface-subtle)",
                padding: "0.85rem 1rem",
                borderRadius: "var(--radius-sm)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  marginBottom: "0.45rem",
                  flexWrap: "wrap",
                  gap: "0.4rem",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                  <span
                    style={{
                      width: "22px",
                      height: "22px",
                      borderRadius: "var(--radius-full)",
                      backgroundColor: index === 0 ? "var(--emerald-600)" : "#cbd5e1",
                      color: index === 0 ? "#ffffff" : "var(--text-secondary)",
                      fontSize: "0.75rem",
                      fontWeight: 700,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    {index + 1}
                  </span>
                  <div>
                    <span style={{ fontWeight: 700, fontSize: "0.92rem", color: "var(--text-main)" }}>
                      {plant ? `${plant} — ${disease}` : className.replace(/___/g, " — ").replace(/_/g, " ")}
                    </span>
                    {className && (
                      <span
                        style={{
                          fontSize: "0.75rem",
                          color: "var(--text-muted)",
                          marginLeft: "0.45rem",
                        }}
                      >
                        ({className})
                      </span>
                    )}
                  </div>
                </div>

                <span
                  style={{
                    fontWeight: 700,
                    fontSize: "0.92rem",
                    color: isHealthy ? "var(--emerald-700)" : "var(--text-main)",
                  }}
                >
                  {percentage}%
                </span>
              </div>

              {/* Relative Progress Bar */}
              <div
                role="progressbar"
                aria-valuenow={percentage}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label={`Rank ${index + 1}: ${plant} ${disease} (${percentage}%)`}
                style={{
                  height: "6px",
                  backgroundColor: "#e2e8f0",
                  borderRadius: "var(--radius-full)",
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    height: "100%",
                    width: `${Math.min(100, Math.max(0, percentage))}%`,
                    backgroundColor:
                      index === 0
                        ? isHealthy
                          ? "var(--emerald-500)"
                          : "var(--emerald-600)"
                        : "#94a3b8",
                    borderRadius: "var(--radius-full)",
                    transition: "width 0.6s ease",
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div
        style={{
          marginTop: "0.85rem",
          fontSize: "0.74rem",
          color: "var(--text-dim)",
          textAlign: "right",
        }}
      >
        Softmax probability distribution over all 38 PlantVillage target classes
      </div>
    </div>
  );
}
