import React from "react";
import { Link } from "react-router-dom";
import { Clock, ExternalLink, ArrowRight, ShieldCheck, AlertOctagon, HelpCircle } from "lucide-react";

export function formatDateTime(isoString) {
  if (!isoString) return "N/A";
  try {
    const d = new Date(isoString);
    if (isNaN(d.getTime())) return isoString;
    return d.toLocaleDateString("en-US", {
      day: "2-digit",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch (_) {
    return isoString;
  }
}

export default function RecentPredictions({ items = [] }) {
  return (
    <div className="card" style={{ padding: "1.5rem" }} role="region" aria-label="Recent analysis activity">
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          marginBottom: "1.25rem",
          borderBottom: "1px solid var(--border-subtle)",
          paddingBottom: "0.75rem",
          flexWrap: "wrap",
          gap: "0.5rem",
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
            <Clock size={18} />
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
              Recent Analyses
            </h3>
            <span style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
              Latest foliar diagnostic reports
            </span>
          </div>
        </div>

        <Link
          to="/history"
          style={{
            fontSize: "0.85rem",
            fontWeight: 600,
            color: "var(--emerald-700)",
            textDecoration: "none",
            display: "flex",
            alignItems: "center",
            gap: "0.25rem",
          }}
        >
          <span>View All History</span>
          <ArrowRight size={14} />
        </Link>
      </div>

      {items.length === 0 ? (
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
          No recent analysis records available.
        </div>
      ) : (
        <div style={{ overflowX: "auto" }}>
          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
              textAlign: "left",
              fontSize: "0.875rem",
            }}
          >
            <thead>
              <tr
                style={{
                  borderBottom: "2px solid var(--border-subtle)",
                  color: "var(--text-secondary)",
                  fontSize: "0.75rem",
                  textTransform: "uppercase",
                  letterSpacing: "0.04em",
                }}
              >
                <th style={{ padding: "0.6rem 0.75rem" }}>Plant</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>Condition</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>Status</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>Confidence</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>Timestamp</th>
                <th style={{ padding: "0.6rem 0.75rem", textAlign: "right" }}>Action</th>
              </tr>
            </thead>
            <tbody>
              {items.map((p) => {
                const isHealthy =
                  p.is_healthy ??
                  (p.status?.toLowerCase().includes("healthy") ||
                    p.predicted_class?.toLowerCase().includes("healthy"));
                const isLowConf = p.status?.toLowerCase().includes("low-confidence");

                return (
                  <tr
                    key={p.id}
                    style={{
                      borderBottom: "1px solid var(--border-subtle)",
                      transition: "background-color 0.15s ease",
                    }}
                    onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = "var(--bg-muted)")}
                    onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = "transparent")}
                  >
                    <td style={{ padding: "0.75rem", fontWeight: 700, color: "var(--text-primary)" }}>
                      {p.plant_name}
                    </td>
                    <td style={{ padding: "0.75rem", color: "var(--text-primary)" }}>
                      {p.disease_name}
                    </td>
                    <td style={{ padding: "0.75rem" }}>
                      {isHealthy ? (
                        <span className="badge badge-healthy" style={{ fontSize: "0.75rem" }}>
                          <ShieldCheck size={12} style={{ marginRight: "3px" }} />
                          Healthy
                        </span>
                      ) : isLowConf ? (
                        <span className="badge badge-warning" style={{ fontSize: "0.75rem" }}>
                          <HelpCircle size={12} style={{ marginRight: "3px" }} />
                          Uncertain
                        </span>
                      ) : (
                        <span className="badge badge-diseased" style={{ fontSize: "0.75rem" }}>
                          <AlertOctagon size={12} style={{ marginRight: "3px" }} />
                          Diseased
                        </span>
                      )}
                    </td>
                    <td style={{ padding: "0.75rem", fontWeight: 600 }}>
                      {(p.confidence * 100).toFixed(1)}%
                    </td>
                    <td style={{ padding: "0.75rem", color: "var(--text-muted)", fontSize: "0.8rem" }}>
                      {formatDateTime(p.created_at)}
                    </td>
                    <td style={{ padding: "0.75rem", textAlign: "right" }}>
                      <Link
                        to={`/predictions/${p.id}`}
                        className="btn btn-secondary"
                        style={{
                          fontSize: "0.78rem",
                          padding: "0.3rem 0.65rem",
                          display: "inline-flex",
                          alignItems: "center",
                          gap: "0.3rem",
                        }}
                        aria-label={`View details for prediction #${p.id}`}
                      >
                        <span>View</span>
                        <ExternalLink size={12} />
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
