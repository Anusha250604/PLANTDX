import React from "react";
import { Link } from "react-router-dom";
import { Home, AlertCircle, ArrowLeft } from "lucide-react";

export default function NotFound() {
  return (
    <div
      className="card animate-fade-in"
      style={{
        maxWidth: "540px",
        margin: "4rem auto",
        textAlign: "center",
        padding: "3rem 1.5rem",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: "1rem",
      }}
    >
      <div
        style={{
          width: "60px",
          height: "60px",
          borderRadius: "var(--radius-full)",
          backgroundColor: "#fef2f2",
          color: "var(--status-diseased)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        <AlertCircle size={32} />
      </div>

      <h1 style={{ fontSize: "2rem", fontWeight: 800, color: "var(--text-main)" }}>
        Page Not Found
      </h1>

      <p style={{ fontSize: "0.95rem", color: "var(--text-muted)", lineHeight: 1.5 }}>
        The requested URL was not found on the PlantDx application. Please return to the homepage or the diagnostic workspace.
      </p>

      <div style={{ display: "flex", gap: "0.75rem", marginTop: "1rem", flexWrap: "wrap", justifyContent: "center" }}>
        <Link to="/" className="btn-primary" style={{ textDecoration: "none" }}>
          <Home size={16} />
          <span>Return Home</span>
        </Link>
        <Link to="/diagnose" className="btn-secondary" style={{ textDecoration: "none" }}>
          <ArrowLeft size={16} />
          <span>Go to Diagnose</span>
        </Link>
      </div>
    </div>
  );
}
