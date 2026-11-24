import React from "react";
import { Loader2 } from "lucide-react";

export default function LoadingState({ message = "Analyzing leaf...", subtitle }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="card animate-fade-in"
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        padding: "3rem 1.5rem",
        textAlign: "center",
        gap: "1rem",
      }}
    >
      <div
        style={{
          width: "56px",
          height: "56px",
          borderRadius: "var(--radius-full)",
          backgroundColor: "var(--emerald-50)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "var(--emerald-600)",
        }}
      >
        <Loader2 size={32} className="animate-spin" />
      </div>

      <div>
        <h3 style={{ fontSize: "1.15rem", fontWeight: 700, color: "var(--text-main)", marginBottom: "0.25rem" }}>
          {message}
        </h3>
        {subtitle && (
          <p style={{ fontSize: "0.85rem", color: "var(--text-muted)", maxWidth: "420px" }}>
            {subtitle}
          </p>
        )}
      </div>
    </div>
  );
}
