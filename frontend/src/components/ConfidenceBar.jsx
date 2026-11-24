import React from "react";

export default function ConfidenceBar({
  confidence,
  status = "Diseased",
  isLowConfidence = false,
  showLabel = true,
  height = 10,
  precision = 1,
}) {
  // Real backend confidence is a float [0.0, 1.0]
  const numericConfidence = typeof confidence === "number" ? confidence : 0;
  const clamped = Math.min(100, Math.max(0, numericConfidence * 100));
  const multiplier = Math.pow(10, precision);
  const percentage = Math.round(clamped * multiplier) / multiplier;

  const isHealthy = status?.toLowerCase().includes("healthy");
  const isWarning = isLowConfidence || status?.toLowerCase().includes("low-confidence");

  let barColor = "var(--emerald-600)";
  if (isWarning) {
    barColor = "var(--status-warning)";
  } else if (!isHealthy) {
    barColor = "var(--status-diseased)";
  }

  return (
    <div style={{ width: "100%" }}>
      {showLabel && (
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            fontSize: "0.85rem",
            marginBottom: "0.4rem",
          }}
        >
          <span style={{ color: "var(--text-secondary)", fontWeight: 500 }}>
            Prediction Confidence
          </span>
          <span style={{ fontWeight: 700, color: "var(--text-main)", fontSize: "0.95rem" }}>
            {percentage.toFixed(precision)}%
          </span>
        </div>
      )}

      {/* Progress Track */}
      <div
        role="progressbar"
        aria-valuenow={percentage}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label={`Confidence: ${percentage.toFixed(precision)}%`}
        style={{
          width: "100%",
          height: `${height}px`,
          backgroundColor: "#e2e8f0",
          borderRadius: "var(--radius-full)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            height: "100%",
            width: `${percentage}%`,
            backgroundColor: barColor,
            borderRadius: "var(--radius-full)",
            transition: "width 0.8s cubic-bezier(0.16, 1, 0.3, 1)",
          }}
        />
      </div>
    </div>
  );
}
