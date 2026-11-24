import React from "react";
import { Layers, CheckCircle2, Award, Eye } from "lucide-react";

export default function ProjectStats() {
  const stats = [
    {
      value: "38",
      label: "PlantVillage Classes",
      context: "14 crops & 26 pathologies + 12 healthy",
      icon: <Layers size={20} color="var(--emerald-600)" />,
    },
    {
      value: "95.69%",
      label: "PlantVillage Test Accuracy",
      context: "Stratified benchmark test split (8,146 images)",
      icon: <CheckCircle2 size={20} color="var(--emerald-600)" />,
    },
    {
      value: "94.60%",
      label: "Macro F1 Score",
      context: "Balanced multi-class diagnostic evaluation",
      icon: <Award size={20} color="var(--emerald-600)" />,
    },
    {
      value: "Grad-CAM",
      label: "Explainable AI",
      context: "Visual attention maps from top_conv layer",
      icon: <Eye size={20} color="var(--emerald-600)" />,
    },
  ];

  return (
    <section style={{ maxWidth: "1100px", margin: "0 auto", width: "100%" }}>
      <div
        className="card"
        style={{
          padding: "1.75rem 1.5rem",
          backgroundColor: "var(--bg-surface)",
          border: "1px solid var(--border-subtle)",
        }}
      >
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
            gap: "1.5rem",
          }}
        >
          {stats.map((item, index) => (
            <div
              key={index}
              style={{
                display: "flex",
                flexDirection: "column",
                gap: "0.35rem",
                borderLeft: index > 0 ? "1px solid var(--border-subtle)" : "none",
                paddingLeft: index > 0 ? "1.5rem" : "0",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                {item.icon}
                <div
                  style={{
                    fontSize: "1.75rem",
                    fontWeight: 800,
                    color: "var(--emerald-900)",
                    fontFamily: "var(--font-heading)",
                    lineHeight: 1.1,
                  }}
                >
                  {item.value}
                </div>
              </div>
              <div
                style={{
                  fontSize: "0.9rem",
                  fontWeight: 700,
                  color: "var(--text-main)",
                }}
              >
                {item.label}
              </div>
              <div
                style={{
                  fontSize: "0.76rem",
                  color: "var(--text-muted)",
                  lineHeight: 1.4,
                }}
              >
                {item.context}
              </div>
            </div>
          ))}
        </div>

        {/* Dataset Context Disclaimer */}
        <div
          style={{
            marginTop: "1.25rem",
            paddingTop: "0.85rem",
            borderTop: "1px solid var(--border-subtle)",
            fontSize: "0.76rem",
            color: "var(--text-dim)",
            textAlign: "center",
          }}
        >
          Accuracy and F1 metrics represent laboratory test evaluation on the curated PlantVillage dataset. Real-world field accuracy varies based on background complexity and ambient lighting conditions.
        </div>
      </div>
    </section>
  );
}
