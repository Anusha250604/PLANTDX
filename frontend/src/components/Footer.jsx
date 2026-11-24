import React from "react";
import { Sprout } from "lucide-react";

export default function Footer() {
  return (
    <footer
      style={{
        backgroundColor: "var(--bg-surface)",
        borderTop: "1px solid var(--border-subtle)",
        padding: "1.75rem 0",
        marginTop: "auto",
        fontSize: "0.82rem",
        color: "var(--text-muted)",
      }}
    >
      <div
        className="container"
        style={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          textAlign: "center",
          gap: "0.5rem",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.4rem",
            fontWeight: 800,
            color: "var(--emerald-900)",
            fontSize: "0.95rem",
          }}
        >
          <Sprout size={18} color="var(--emerald-600)" />
          <span>PlantDx</span>
          <span style={{ fontWeight: 500, color: "var(--text-muted)", fontSize: "0.82rem" }}>
            &bull; Explainable Plant Disease Detection
          </span>
        </div>

        <div style={{ color: "var(--text-secondary)", fontSize: "0.8rem" }}>
          React &bull; FastAPI &bull; EfficientNetB0 &bull; Grad-CAM &bull; Academic AI Decision Support System
        </div>

        <div style={{ color: "var(--text-dim)", fontSize: "0.76rem", maxWidth: "600px" }}>
          Educational screening only &mdash; not a definitive agricultural diagnosis.
        </div>

        <div style={{ color: "var(--text-dim)", fontSize: "0.74rem", marginTop: "0.25rem" }}>
          &copy; {new Date().getFullYear()} PlantDx. All rights reserved.
        </div>
      </div>
    </footer>
  );
}
