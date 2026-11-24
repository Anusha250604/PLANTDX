import React from "react";
import { UploadCloud, Cpu, Sparkles, BookOpen } from "lucide-react";

export default function HowItWorks() {
  const steps = [
    {
      num: "01",
      step: "01 — Upload",
      title: "Upload",
      desc: "Upload a plant leaf image in JPG, PNG, or WEBP format.",
      icon: <UploadCloud size={24} color="var(--emerald-600)" />,
    },
    {
      num: "02",
      step: "02 — Analyze",
      title: "Analyze",
      desc: "EfficientNetB0 analyzes the normalized 224×224 tensor image.",
      icon: <Cpu size={24} color="var(--emerald-600)" />,
    },
    {
      num: "03",
      step: "03 — Explain",
      title: "Explain",
      desc: "Grad-CAM visualizes influential regions in the final conv layer.",
      icon: <Sparkles size={24} color="var(--emerald-600)" />,
    },
    {
      num: "04",
      step: "04 — Understand",
      title: "Understand",
      desc: "View disease information and general cultural guidance.",
      icon: <BookOpen size={24} color="var(--emerald-600)" />,
    },
  ];

  return (
    <section id="how-it-works" style={{ maxWidth: "1100px", margin: "0 auto", width: "100%" }}>
      <div style={{ textAlign: "center", marginBottom: "2rem" }}>
        <h2
          style={{
            fontSize: "1.75rem",
            fontWeight: 800,
            color: "var(--text-main)",
            marginBottom: "0.4rem",
          }}
        >
          How It Works
        </h2>
        <p style={{ fontSize: "0.95rem", color: "var(--text-muted)" }}>
          A 4-step pipeline from foliar image acquisition to transparent explanation.
        </p>
      </div>

      <div className="grid-4" style={{ gap: "1.25rem" }}>
        {steps.map((item, idx) => (
          <div
            key={idx}
            className="card"
            style={{
              display: "flex",
              flexDirection: "column",
              gap: "0.75rem",
              backgroundColor: "var(--bg-surface)",
              position: "relative",
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
              }}
            >
              <div
                style={{
                  width: "42px",
                  height: "42px",
                  borderRadius: "var(--radius-sm)",
                  backgroundColor: "var(--emerald-50)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                {item.icon}
              </div>
              <span
                style={{
                  fontSize: "1.25rem",
                  fontWeight: 800,
                  color: "#cbd5e1",
                  fontFamily: "var(--font-heading)",
                }}
              >
                {item.num}
              </span>
            </div>

            <div>
              <h3
                style={{
                  fontSize: "1rem",
                  fontWeight: 700,
                  color: "var(--text-main)",
                  marginBottom: "0.3rem",
                }}
              >
                {item.step}
              </h3>
              <p
                style={{
                  fontSize: "0.85rem",
                  color: "var(--text-secondary)",
                  lineHeight: 1.5,
                }}
              >
                {item.desc}
              </p>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
