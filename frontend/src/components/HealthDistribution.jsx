import React from "react";
import { PieChart, ShieldCheck, AlertOctagon, HelpCircle } from "lucide-react";

export default function HealthDistribution({
  healthyCount = 0,
  diseasedCount = 0,
  lowConfidenceCount = 0,
  totalPredictions = 0,
}) {
  const healthyPct = totalPredictions > 0 ? Math.round((healthyCount / totalPredictions) * 100) : 0;
  const diseasedPct = totalPredictions > 0 ? Math.round((diseasedCount / totalPredictions) * 100) : 0;
  const lowConfPct = totalPredictions > 0 ? Math.max(0, 100 - healthyPct - diseasedPct) : 0;

  return (
    <div className="card" style={{ padding: "1.5rem" }} role="region" aria-label="Health breakdown">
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
            <PieChart size={18} />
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
              Health Breakdown
            </h3>
            <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
              Healthy foliage vs pathology diagnoses
            </span>
          </div>
        </div>
        <span className="badge badge-neutral" style={{ fontSize: "0.75rem" }}>
          {totalPredictions} Total
        </span>
      </div>

      {totalPredictions === 0 ? (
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
          No diagnostic activity recorded yet.
        </div>
      ) : (
        <div>
          {/* Proportion Bar */}
          <div
            style={{
              display: "flex",
              height: "18px",
              borderRadius: "999px",
              overflow: "hidden",
              marginBottom: "1.25rem",
              border: "1px solid var(--border-subtle)",
            }}
            role="progressbar"
            aria-label={`Healthy: ${healthyPct}%, Diseased: ${diseasedPct}%`}
          >
            {healthyPct > 0 && (
              <div
                style={{
                  width: `${healthyPct}%`,
                  backgroundColor: "var(--status-healthy)",
                  transition: "width 0.4s ease",
                }}
                title={`Healthy: ${healthyCount} (${healthyPct}%)`}
              />
            )}
            {diseasedPct > 0 && (
              <div
                style={{
                  width: `${diseasedPct}%`,
                  backgroundColor: "var(--status-diseased)",
                  transition: "width 0.4s ease",
                }}
                title={`Diseased: ${diseasedCount} (${diseasedPct}%)`}
              />
            )}
            {lowConfPct > 0 && (
              <div
                style={{
                  width: `${lowConfPct}%`,
                  backgroundColor: "var(--status-warning)",
                  transition: "width 0.4s ease",
                }}
                title={`Low Confidence: ${lowConfidenceCount} (${lowConfPct}%)`}
              />
            )}
          </div>

          {/* Breakdown cards */}
          <div
            style={{
              display: "grid",
              gridTemplateColumns: lowConfidenceCount > 0 ? "repeat(3, 1fr)" : "repeat(2, 1fr)",
              gap: "0.75rem",
            }}
          >
            {/* Healthy */}
            <div
              style={{
                padding: "0.75rem",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "var(--emerald-50)",
                border: "1px solid var(--emerald-100)",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "0.35rem", marginBottom: "0.35rem" }}>
                <ShieldCheck size={16} color="var(--status-healthy)" />
                <span style={{ fontSize: "0.8rem", fontWeight: 700, color: "var(--emerald-900)" }}>
                  Healthy
                </span>
              </div>
              <div style={{ display: "flex", alignItems: "baseline", gap: "0.4rem" }}>
                <span style={{ fontSize: "1.35rem", fontWeight: 800, color: "var(--emerald-950)" }}>
                  {healthyCount}
                </span>
                <span style={{ fontSize: "0.75rem", color: "var(--emerald-700)", fontWeight: 600 }}>
                  ({healthyPct}%)
                </span>
              </div>
            </div>

            {/* Diseased */}
            <div
              style={{
                padding: "0.75rem",
                borderRadius: "var(--radius-sm)",
                backgroundColor: "#fef2f2",
                border: "1px solid #fee2e2",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "0.35rem", marginBottom: "0.35rem" }}>
                <AlertOctagon size={16} color="var(--status-diseased)" />
                <span style={{ fontSize: "0.8rem", fontWeight: 700, color: "#991b1b" }}>
                  Diseased
                </span>
              </div>
              <div style={{ display: "flex", alignItems: "baseline", gap: "0.4rem" }}>
                <span style={{ fontSize: "1.35rem", fontWeight: 800, color: "#7f1d1d" }}>
                  {diseasedCount}
                </span>
                <span style={{ fontSize: "0.75rem", color: "#b91c1c", fontWeight: 600 }}>
                  ({diseasedPct}%)
                </span>
              </div>
            </div>

            {/* Low Confidence */}
            {lowConfidenceCount > 0 && (
              <div
                style={{
                  padding: "0.75rem",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: "#fffbeb",
                  border: "1px solid #fef3c7",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "0.35rem", marginBottom: "0.35rem" }}>
                  <HelpCircle size={16} color="var(--status-warning)" />
                  <span style={{ fontSize: "0.8rem", fontWeight: 700, color: "#92400e" }}>
                    Uncertain
                  </span>
                </div>
                <div style={{ display: "flex", alignItems: "baseline", gap: "0.4rem" }}>
                  <span style={{ fontSize: "1.35rem", fontWeight: 800, color: "#78350f" }}>
                    {lowConfidenceCount}
                  </span>
                  <span style={{ fontSize: "0.75rem", color: "#b45309", fontWeight: 600 }}>
                    ({lowConfPct}%)
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
