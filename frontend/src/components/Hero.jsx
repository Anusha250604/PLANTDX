import React from "react";
import { Link } from "react-router-dom";
import { Sparkles, ArrowRight, HelpCircle } from "lucide-react";

export default function Hero() {
  const scrollToHowItWorks = (e) => {
    e.preventDefault();
    const section = document.getElementById("how-it-works");
    if (section) {
      section.scrollIntoView({ behavior: "smooth" });
    }
  };

  return (
    <section
      style={{
        textAlign: "center",
        maxWidth: "840px",
        margin: "0 auto",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        gap: "1.25rem",
      }}
    >
      {/* Category Badge */}
      <div
        className="badge badge-healthy"
        style={{
          padding: "0.35rem 0.95rem",
          fontSize: "0.82rem",
          fontWeight: 700,
          display: "inline-flex",
          alignItems: "center",
          gap: "0.4rem",
        }}
      >
        <Sparkles size={14} />
        <span>AI-Powered Plant Health Analysis</span>
      </div>

      {/* Main Heading */}
      <h1
        style={{
          fontSize: "clamp(2.3rem, 5vw, 3.4rem)",
          fontWeight: 800,
          lineHeight: 1.15,
          color: "var(--text-main)",
          letterSpacing: "-0.03em",
        }}
      >
        Plant Disease Detection
        <br />
        <span style={{ color: "var(--emerald-700)" }}>with Explainable AI</span>
      </h1>

      {/* Supporting Description */}
      <p
        style={{
          fontSize: "1.1rem",
          color: "var(--text-secondary)",
          lineHeight: 1.6,
          maxWidth: "680px",
        }}
      >
        Analyze plant leaf images using deep learning and visualize the regions influencing each prediction with Grad-CAM.
      </p>

      {/* Primary & Secondary Actions */}
      <div
        style={{
          display: "flex",
          gap: "1rem",
          flexWrap: "wrap",
          justifyContent: "center",
          marginTop: "0.5rem",
        }}
      >
        <Link
          to="/diagnose"
          className="btn-primary"
          style={{
            padding: "0.85rem 2rem",
            fontSize: "1rem",
            textDecoration: "none",
          }}
          id="hero-analyze-leaf-btn"
        >
          <span>Analyze a Leaf</span>
          <ArrowRight size={18} />
        </Link>

        <a
          href="#how-it-works"
          onClick={scrollToHowItWorks}
          className="btn-secondary"
          style={{
            padding: "0.85rem 1.6rem",
            fontSize: "1rem",
            textDecoration: "none",
          }}
        >
          <HelpCircle size={17} />
          <span>How It Works</span>
        </a>
      </div>
    </section>
  );
}
