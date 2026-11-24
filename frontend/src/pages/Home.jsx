import React from "react";
import Hero from "../components/Hero";
import ProjectStats from "../components/ProjectStats";
import HowItWorks from "../components/HowItWorks";
import Technology from "../components/Technology";
import Disclaimer from "../components/Disclaimer";

export default function Home({ backendHealth }) {
  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: "3rem",
        padding: "2.5rem 0 3.5rem 0",
      }}
    >
      {/* 1. Hero Section */}
      <Hero />

      {/* 2. Verified Project Statistics */}
      <ProjectStats />

      {/* 3. 4-Step "How It Works" Workflow */}
      <HowItWorks />

      {/* 4. Compact Technology Section */}
      <Technology />

      {/* 5. Project Advisory Notice */}
      <section style={{ maxWidth: "860px", margin: "0 auto", width: "100%" }}>
        <Disclaimer />
      </section>
    </div>
  );
}
