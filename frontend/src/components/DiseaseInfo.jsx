import React from "react";
import { BookOpen, AlertCircle, Wrench, ShieldCheck, Info } from "lucide-react";

export default function DiseaseInfo({ diseaseInfo }) {
  if (!diseaseInfo) {
    return (
      <div className="glass-card animate-fade-in" style={{ textAlign: "center", padding: "2rem" }}>
        <Info size={28} color="var(--emerald-400)" style={{ margin: "0 auto 0.5rem auto" }} />
        <h3 style={{ fontSize: "1.1rem", color: "var(--text-main)", marginBottom: "0.5rem" }}>
          Botanical Guide Unavailable
        </h3>
        <p style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
          Detailed pathogen documentation for this specific class is being curated. Check the general Disease Knowledge Guide.
        </p>
      </div>
    );
  }

  const { plant_name, disease_name, description, symptoms, general_management, prevention } = diseaseInfo;

  return (
    <div className="glass-card animate-fade-in">
      
      {/* Title */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "1.25rem", borderBottom: "1px solid var(--border-subtle)", paddingBottom: "0.75rem" }}>
        <BookOpen size={22} color="var(--emerald-400)" />
        <div>
          <h3 style={{ fontSize: "1.2rem", fontWeight: 700, color: "var(--text-main)" }}>
            Botanical Pathology & Management Guide
          </h3>
          <span style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
            {plant_name} &bull; {disease_name}
          </span>
        </div>
      </div>

      {/* Grid of Sections */}
      <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
        
        {/* Description */}
        <div>
          <h4 style={{ fontSize: "0.95rem", fontWeight: 700, color: "var(--emerald-400)", marginBottom: "0.3rem", display: "flex", alignItems: "center", gap: "0.4rem" }}>
            <Info size={16} />
            <span>Pathological Profile</span>
          </h4>
          <p style={{ fontSize: "0.88rem", color: "var(--text-main)", lineHeight: 1.5 }}>
            {description}
          </p>
        </div>

        {/* Symptoms */}
        <div>
          <h4 style={{ fontSize: "0.95rem", fontWeight: 700, color: "#fca5a5", marginBottom: "0.3rem", display: "flex", alignItems: "center", gap: "0.4rem" }}>
            <AlertCircle size={16} />
            <span>Characteristic Symptoms</span>
          </h4>
          <p style={{ fontSize: "0.88rem", color: "var(--text-main)", lineHeight: 1.5 }}>
            {symptoms}
          </p>
        </div>

        {/* Management & Prevention 2-col */}
        <div className="grid-2">
          
          <div style={{ background: "rgba(0, 0, 0, 0.2)", padding: "1rem", borderRadius: "10px" }}>
            <h4 style={{ fontSize: "0.9rem", fontWeight: 700, color: "#fbbf24", marginBottom: "0.35rem", display: "flex", alignItems: "center", gap: "0.4rem" }}>
              <Wrench size={16} />
              <span>General Management</span>
            </h4>
            <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", lineHeight: 1.5 }}>
              {general_management}
            </p>
          </div>

          <div style={{ background: "rgba(0, 0, 0, 0.2)", padding: "1rem", borderRadius: "10px" }}>
            <h4 style={{ fontSize: "0.9rem", fontWeight: 700, color: "var(--mint-accent)", marginBottom: "0.35rem", display: "flex", alignItems: "center", gap: "0.4rem" }}>
              <ShieldCheck size={16} />
              <span>Cultural Prevention</span>
            </h4>
            <p style={{ fontSize: "0.82rem", color: "var(--text-muted)", lineHeight: 1.5 }}>
              {prevention}
            </p>
          </div>

        </div>

      </div>

    </div>
  );
}
