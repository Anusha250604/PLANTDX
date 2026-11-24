import React from "react";
import { Link } from "react-router-dom";
import { Eye, Trash2, ShieldCheck, AlertOctagon, HelpCircle } from "lucide-react";
import { formatDateTime } from "./RecentPredictions";

export default function HistoryTable({
  predictions = [],
  onDeleteRequest,
}) {
  if (predictions.length === 0) return null;

  return (
    <div className="card" style={{ padding: "0.5rem", overflow: "hidden" }}>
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
                backgroundColor: "var(--bg-muted)",
              }}
            >
              <th style={{ padding: "0.75rem 1rem" }}>ID</th>
              <th style={{ padding: "0.75rem 1rem" }}>Plant</th>
              <th style={{ padding: "0.75rem 1rem" }}>Condition</th>
              <th style={{ padding: "0.75rem 1rem" }}>Status</th>
              <th style={{ padding: "0.75rem 1rem" }}>Confidence</th>
              <th style={{ padding: "0.75rem 1rem" }}>Timestamp</th>
              <th style={{ padding: "0.75rem 1rem", textAlign: "right" }}>Actions</th>
            </tr>
          </thead>
          <tbody>
            {predictions.map((p) => {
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
                  <td style={{ padding: "0.85rem 1rem", color: "var(--text-muted)", fontSize: "0.8rem", fontFamily: "monospace" }}>
                    #{p.id}
                  </td>
                  <td style={{ padding: "0.85rem 1rem", fontWeight: 700, color: "var(--text-primary)" }}>
                    {p.plant_name}
                  </td>
                  <td style={{ padding: "0.85rem 1rem", color: "var(--text-primary)" }}>
                    {p.disease_name}
                  </td>
                  <td style={{ padding: "0.85rem 1rem" }}>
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
                  <td style={{ padding: "0.85rem 1rem", fontWeight: 600 }}>
                    {(p.confidence * 100).toFixed(1)}%
                  </td>
                  <td style={{ padding: "0.85rem 1rem", color: "var(--text-muted)", fontSize: "0.8rem" }}>
                    {formatDateTime(p.created_at)}
                  </td>
                  <td style={{ padding: "0.85rem 1rem", textAlign: "right" }}>
                    <div style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
                      <Link
                        to={`/predictions/${p.id}`}
                        className="btn btn-secondary"
                        style={{
                          fontSize: "0.78rem",
                          padding: "0.35rem 0.65rem",
                          display: "inline-flex",
                          alignItems: "center",
                          gap: "0.3rem",
                        }}
                        aria-label={`View details for prediction #${p.id}`}
                      >
                        <Eye size={13} />
                        <span>View</span>
                      </Link>

                      <button
                        onClick={() => onDeleteRequest(p)}
                        className="btn"
                        style={{
                          fontSize: "0.78rem",
                          padding: "0.35rem 0.65rem",
                          display: "inline-flex",
                          alignItems: "center",
                          gap: "0.3rem",
                          backgroundColor: "#fee2e2",
                          color: "var(--status-diseased)",
                          border: "1px solid #fecaca",
                          borderRadius: "var(--radius-sm)",
                          cursor: "pointer",
                        }}
                        aria-label={`Delete prediction #${p.id}`}
                      >
                        <Trash2 size={13} />
                        <span>Delete</span>
                      </button>
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
