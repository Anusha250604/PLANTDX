import React from "react";
import { Terminal } from "lucide-react";

export default function Technology() {
  const techStack = [
    { name: "React", category: "Frontend" },
    { name: "Vite", category: "Build Tool" },
    { name: "FastAPI", category: "REST Backend" },
    { name: "Python", category: "Core Runtime" },
    { name: "TensorFlow / Keras", category: "Deep Learning" },
    { name: "EfficientNetB0", category: "Convolutional CNN" },
    { name: "SQLite", category: "Database" },
    { name: "Grad-CAM", category: "Explainable AI" },
  ];

  return (
    <section style={{ maxWidth: "1100px", margin: "0 auto", width: "100%" }}>
      <div
        className="card"
        style={{
          padding: "1.5rem",
          backgroundColor: "var(--bg-surface)",
          border: "1px solid var(--border-subtle)",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.5rem",
            marginBottom: "1rem",
          }}
        >
          <Terminal size={18} color="var(--emerald-600)" />
          <h2
            style={{
              fontSize: "1.1rem",
              fontWeight: 700,
              color: "var(--text-main)",
            }}
          >
            Core Technology Stack
          </h2>
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
            gap: "0.75rem",
          }}
        >
          {techStack.map((tech, index) => (
            <div
              key={index}
              style={{
                backgroundColor: "var(--bg-surface-subtle)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "var(--radius-sm)",
                padding: "0.6rem 0.85rem",
                display: "flex",
                flexDirection: "column",
                gap: "0.15rem",
              }}
            >
              <div
                style={{
                  fontWeight: 700,
                  fontSize: "0.92rem",
                  color: "var(--text-main)",
                }}
              >
                {tech.name}
              </div>
              <div
                style={{
                  fontSize: "0.74rem",
                  color: "var(--text-muted)",
                }}
              >
                {tech.category}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
