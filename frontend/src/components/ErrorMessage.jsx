import React from "react";
import { AlertCircle, RotateCcw } from "lucide-react";

export default function ErrorMessage({
  title = "Analysis Error",
  message,
  onRetry,
  retryLabel = "Try Again",
}) {
  if (!message) return null;

  return (
    <div
      role="alert"
      className="card animate-fade-in"
      style={{
        backgroundColor: "var(--status-diseased-bg)",
        borderColor: "var(--status-diseased-border)",
        borderLeftWidth: "4px",
        borderLeftColor: "var(--status-diseased)",
        padding: "1.25rem",
      }}
    >
      <div style={{ display: "flex", alignItems: "flex-start", gap: "0.85rem" }}>
        <AlertCircle
          size={22}
          color="var(--status-diseased)"
          style={{ flexShrink: 0, marginTop: "2px" }}
        />
        <div style={{ flex: 1 }}>
          <h4
            style={{
              fontSize: "0.98rem",
              fontWeight: 700,
              color: "#991b1b",
              marginBottom: "0.25rem",
            }}
          >
            {title}
          </h4>
          <p
            style={{
              fontSize: "0.88rem",
              color: "#7f1d1d",
              lineHeight: 1.5,
              marginBottom: onRetry ? "0.85rem" : 0,
            }}
          >
            {message}
          </p>

          {onRetry && (
            <button
              onClick={onRetry}
              className="btn-secondary"
              style={{
                fontSize: "0.82rem",
                padding: "0.45rem 0.9rem",
                borderColor: "var(--status-diseased-border)",
                color: "#991b1b",
                backgroundColor: "#ffffff",
              }}
            >
              <RotateCcw size={14} />
              <span>{retryLabel}</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
