import React from "react";
import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";

import TopPredictions from "../components/TopPredictions";
import ConfidenceBar from "../components/ConfidenceBar";
import PredictionResult from "../components/PredictionResult";
import DiseaseInformation from "../components/DiseaseInformation";


describe("Phase 18: Confidence Formatting, Monotonicity & Botanical Verification Tests", () => {
  // Test 1: Consistent 2 decimal places for 99.95% top candidate
  it("1. TopPredictions formats top candidate with 2 decimal places matching 99.95% instead of rounding to 100.0%", () => {
    const candidates = [
      { class: "Apple___Apple_scab", plant: "Apple", disease: "Apple Scab", confidence: 0.9995 },
      { class: "Apple___Black_rot", plant: "Apple", disease: "Black Rot", confidence: 0.0004 },
      { class: "Apple___healthy", plant: "Apple", disease: "Healthy", confidence: 0.0001 },
    ];

    render(<TopPredictions topPredictions={candidates} />);

    expect(screen.getByText("99.95%")).toBeInTheDocument();
    expect(screen.queryByText("100.0%")).not.toBeInTheDocument();
    expect(screen.getByText("0.04%")).toBeInTheDocument();
    expect(screen.getByText("0.01%")).toBeInTheDocument();
  });

  // Test 2: Boundary values formatting
  it("2. TopPredictions handles probabilities near 0%, near 100%, and boundary limits safely", () => {
    const boundaryCandidates = [
      { class: "Boundary___High", plant: "Boundary", disease: "High", confidence: 0.99999 },
      { class: "Boundary___Low", plant: "Boundary", disease: "Low", confidence: 0.00001 },
      { class: "Boundary___Zero", plant: "Boundary", disease: "Zero", confidence: 0.0 },
      { class: "Boundary___ExactOne", plant: "Boundary", disease: "One", confidence: 1.0 },
    ];

    render(<TopPredictions topPredictions={boundaryCandidates} />);

    expect(screen.getAllByText("100.00%").length).toBe(2);
    expect(screen.getAllByText("0.00%").length).toBe(2);
  });

  // Test 3: Clamping prevents values outside [0, 100]%
  it("3. TopPredictions clamps negative and >1.0 probabilities within [0.00%, 100.00%]", () => {
    const malformedCandidates = [
      { class: "Malformed___Over", plant: "Malformed", disease: "Over", confidence: 1.05 },
      { class: "Malformed___Under", plant: "Malformed", disease: "Under", confidence: -0.05 },
    ];

    render(<TopPredictions topPredictions={malformedCandidates} />);

    expect(screen.getByText("100.00%")).toBeInTheDocument();
    expect(screen.getByText("0.00%")).toBeInTheDocument();
  });

  // Test 4: ConfidenceBar supports precision prop
  it("4. ConfidenceBar renders precision=2 matching 99.95% and default precision=1 for backward compatibility", () => {
    const { unmount } = render(<ConfidenceBar confidence={0.9995} precision={2} />);
    expect(screen.getByText("99.95%")).toBeInTheDocument();
    unmount();

    render(<ConfidenceBar confidence={0.9569} />);
    expect(screen.getByText("95.7%")).toBeInTheDocument();
  });

  // Test 5: PredictionResult passes precision={2} and displays 99.95% consistently
  it("5. PredictionResult displays 99.95% consistently in both textual badge and ConfidenceBar", () => {
    const pred = {
      prediction_id: 201,
      predicted_class: "Apple___Apple_scab",
      display_name: "Apple Apple Scab",
      plant: "Apple",
      disease: "Apple Scab",
      status: "Diseased",
      confidence: 0.9995,
      is_low_confidence: false,
      created_at: new Date().toISOString(),
    };

    render(<PredictionResult prediction={pred} />);

    // Both badges/labels display 99.95%
    const elements = screen.getAllByText("99.95%");
    expect(elements.length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText("100.0%")).not.toBeInTheDocument();
  });

  // Test 6: Fallback in DiseaseInformation renders informative guidance
  it("6. DiseaseInformation fallback displays Botanical Information Notice, target metadata, and safe guidance", () => {
    const unknownInfo = {
      model_class_name: "NovelCrop___Exotic_Mildew",
      plant_name: "NovelCrop",
      disease_name: "Exotic Milded",
      display_name: "NovelCrop Exotic Mildew",
      information_available: false,
    };

    render(
      <DiseaseInformation
        diseaseInformation={unknownInfo}
        informationAvailable={false}
        isHealthy={false}
      />
    );

    expect(screen.getByText("Botanical Information Notice")).toBeInTheDocument();
    expect(screen.getByText(/Detailed information is currently unavailable for this class/i)).toBeInTheDocument();
    expect(screen.getByText(/NovelCrop Exotic Mildew/i)).toBeInTheDocument();
    expect(screen.getByText("General Cultural Practices")).toBeInTheDocument();
    expect(screen.getByText("Recommended Next Steps")).toBeInTheDocument();
  });

  // Test 7: Null diseaseInformation still renders safe fallback
  it("7. DiseaseInformation with null information renders notice without crashing", () => {
    render(
      <DiseaseInformation
        diseaseInformation={null}
        informationAvailable={false}
        isHealthy={false}
      />
    );

    expect(screen.getByText("Botanical Information Notice")).toBeInTheDocument();
    expect(screen.getByText(/Detailed information is currently unavailable for this class/i)).toBeInTheDocument();
    expect(screen.getByText(/General Specimen/i)).toBeInTheDocument();
  });
});
