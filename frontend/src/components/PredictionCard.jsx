import React from "react";
import { CheckCircle2, AlertOctagon, HelpCircle, ShieldAlert, Clock } from "lucide-react";

export default function PredictionCard({ prediction }) {
  if (!prediction) return null;

  const { plant, disease, status, confidence, is_low_confidence, created_at, disclaimer } = prediction;
  const confPercent = Math.round(confidence * 1000) / 10;

  const isHealthy = status?.toLowerCase().includes("healthy");
  const isWarning = is_low_confidence || status?.toLowerCase().includes("low-confidence");

  return (
    <div className="glass-card animate-fade-in" style={{ borderLeft: `5px solid ${isWarning ? "var(--status-warning)" : isHealthy ? "var(--status-healthy)" : "var(--status-diseased)"}` }}>
      
      {/* Header with Plant & Status */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: "1rem" }}>
        <div>
          <span style={{ fontSize: "0.8rem", textTransform: "uppercase", letterSpacing: "0.05em", color: "var(--text-muted)" }}>
            Crop Species
          </span>
          <h2 style={{ fontSize: "1.75rem", fontWeight: 800, color: "var(--text-main)" }}>
            {plant}
          </h2>
        </div>

        {/* Status Badge */}
        {isWarning ? (
          <div className="badge badge-warning">
            <HelpCircle size={14} />
            <span>Low Confidence</span>
          </div>
        ) : isHealthy ? (
          <div className="badge badge-healthy">
            <CheckCircle2 size={14} />
            <span>Healthy Crop</span>
          </div>
        ) : (
          <div className="badge badge-diseased">
            <AlertOctagon size={14} />
            <span>Diseased</span>
          </div>
        )}
      </div>

      {/* Diagnosis Details */}
      <div style={{ background: "rgba(0, 0, 0, 0.25)", padding: "1rem", borderRadius: "10px", marginBottom: "1.25rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
          <span style={{ color: "var(--text-muted)", fontSize: "0.9rem" }}>Diagnosed Condition:</span>
          <span style={{ fontSize: "1.2rem", fontWeight: 700, color: isHealthy ? "var(--emerald-400)" : "#fca5a5" }}>
            {disease}
          </span>
        </div>

        {/* Confidence Progress Bar */}
        <div>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.85rem", marginBottom: "0.3rem" }}>
            <span style={{ color: "var(--text-muted)" }}>Inference Confidence:</span>
            <span style={{ fontWeight: 700, color: "var(--text-main)" }}>{confPercent}%</span>
          </div>
          <div style={{ height: "8px", background: "rgba(255, 255, 255, 0.08)", borderRadius: "999px", overflow: "hidden" }}>
            <div
              style={{
                height: "100%",
                width: `${confPercent}%`,
                background: isHealthy ? "var(--emerald-400)" : isWarning ? "#f59e0b" : "#ef4444",
                borderRadius: "999px",
                transition: "width 0.8s cubic-bezier(0.16, 1, 0.3, 1)"
              }}
            />
          </div>
        </div>
      </div>

      {/* Date */}
      {created_at && (
        <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", fontSize: "0.78rem", color: "var(--text-dim)", marginBottom: "1rem" }}>
          <Clock size={14} />
          <span>Timestamp: {new Date(created_at).toLocaleString()}</span>
        </div>
      )}

      {/* Mandatory Regulatory / Agricultural Disclaimer */}
      <div style={{
        display: "flex",
        alignItems: "flex-start",
        gap: "0.6rem",
        background: "rgba(52, 211, 153, 0.05)",
        border: "1px dashed var(--border-subtle)",
        borderRadius: "8px",
        padding: "0.75rem 0.9rem"
      }}>
        <ShieldAlert size={18} color="var(--emerald-400)" style={{ flexShrink: 0, marginTop: "2px" }} />
        <p style={{ fontSize: "0.78rem", color: "var(--text-muted)", lineHeight: 1.4 }}>
          {disclaimer || "Disclaimer: This prediction is an AI-based preliminary classification and not a definitive agricultural diagnosis."}
        </p>
      </div>

    </div>
  );
}
