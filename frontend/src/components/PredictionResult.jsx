import React from "react";
import { CheckCircle2, AlertOctagon, AlertTriangle, Clock, Sprout } from "lucide-react";
import ConfidenceBar from "./ConfidenceBar";

export default function PredictionResult({ prediction }) {
  if (!prediction) return null;

  const {
    plant,
    disease,
    status = "Diseased",
    confidence = 0,
    display_name,
    is_low_confidence = false,
    created_at,
    inference_timing,
  } = prediction;

  const isHealthy =
    status?.toLowerCase().includes("healthy") ||
    disease?.toLowerCase().includes("healthy") ||
    display_name?.toLowerCase().includes("healthy");

  const isWarning = is_low_confidence || status?.toLowerCase().includes("low-confidence");

  const numericConfidence = typeof confidence === "number" ? confidence : 0;
  const clamped = Math.min(100, Math.max(0, numericConfidence * 100));
  const confPercent = clamped.toFixed(2);

  return (
    <div
      className="card animate-fade-in"
      style={{
        borderLeftWidth: "6px",
        borderLeftColor: isWarning
          ? "var(--status-warning)"
          : isHealthy
          ? "var(--status-healthy)"
          : "var(--status-diseased)",
        width: "100%",
        backgroundColor: "var(--bg-surface)",
      }}
    >
      {/* Category Tag & Diagnostic Status Badge */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "0.85rem",
          flexWrap: "wrap",
          gap: "0.5rem",
        }}
      >
        <span
          style={{
            fontSize: "0.78rem",
            fontWeight: 800,
            textTransform: "uppercase",
            letterSpacing: "0.06em",
            color: "var(--text-muted)",
          }}
        >
          AI Prediction
        </span>

        {/* Status Badge */}
        <div>
          {isWarning ? (
            <div className="badge badge-warning" role="status">
              <AlertTriangle size={14} />
              <span>Low Confidence</span>
            </div>
          ) : isHealthy ? (
            <div className="badge badge-healthy" role="status">
              <CheckCircle2 size={14} />
              <span>Healthy Plant</span>
            </div>
          ) : (
            <div className="badge badge-diseased" role="status">
              <AlertOctagon size={14} />
              <span>Disease Detected</span>
            </div>
          )}
        </div>
      </div>

      {/* Main Condition Header */}
      <div style={{ marginBottom: "1rem" }}>
        <h2
          style={{
            fontSize: "1.85rem",
            fontWeight: 800,
            color: isHealthy ? "var(--emerald-800)" : "#991b1b",
            lineHeight: 1.2,
            marginBottom: "0.35rem",
          }}
        >
          {display_name || (isHealthy ? `${plant} (Healthy)` : `${plant} ${disease}`)}
        </h2>
        <div style={{ fontSize: "0.88rem", color: "var(--text-secondary)" }}>
          {isHealthy
            ? "Plant Health Status: Healthy (No pathological foliar lesions detected)"
            : `Foliar Pathology: ${disease}`}
        </div>
      </div>

      {/* Structured Details Box */}
      <div
        style={{
          backgroundColor: "var(--bg-surface-subtle)",
          border: "1px solid var(--border-subtle)",
          padding: "1.1rem 1.25rem",
          borderRadius: "var(--radius-sm)",
          marginBottom: "1.25rem",
        }}
      >
        {/* Plant & Condition Rows */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
            gap: "0.85rem",
            marginBottom: "1rem",
            borderBottom: "1px solid var(--border-subtle)",
            paddingBottom: "0.85rem",
          }}
        >
          <div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 500 }}>
              Plant:
            </div>
            <div style={{ fontSize: "1.05rem", fontWeight: 700, color: "var(--text-main)" }}>
              {plant || "Unspecified"}
            </div>
          </div>

          <div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 500 }}>
              Condition:
            </div>
            <div
              style={{
                fontSize: "1.05rem",
                fontWeight: 700,
                color: isHealthy ? "var(--emerald-700)" : "#991b1b",
              }}
            >
              {isHealthy ? "Healthy" : disease}
            </div>
          </div>

          <div>
            <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", fontWeight: 500 }}>
              Confidence:
            </div>
            <div style={{ fontSize: "1.05rem", fontWeight: 700, color: "var(--text-main)" }}>
              {confPercent}%
            </div>
          </div>
        </div>

        {/* Visual Confidence Bar */}
        <ConfidenceBar
          confidence={confidence}
          status={status}
          isLowConfidence={is_low_confidence}
          precision={2}
        />
      </div>

      {/* Latency & Timestamp */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.75rem",
          fontSize: "0.76rem",
          color: "var(--text-dim)",
          borderTop: "1px solid var(--border-subtle)",
          paddingTop: "0.75rem",
        }}
      >
        {created_at && (
          <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
            <Clock size={13} />
            <span>Timestamp: {new Date(created_at).toLocaleString()}</span>
          </div>
        )}

        {inference_timing && (
          <div>
            Total: {inference_timing.total_ms?.toFixed(1) || 0} ms &bull; Inference:{" "}
            {inference_timing.inference_ms?.toFixed(1) || 0} ms &bull; Grad-CAM:{" "}
            {inference_timing.gradcam_ms?.toFixed(1) || 0} ms
          </div>
        )}
      </div>
    </div>
  );
}
