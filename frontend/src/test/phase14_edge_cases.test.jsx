import { describe, it, expect, vi, beforeEach } from "vitest";
import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";

import Home from "../pages/Home";
import Diagnose from "../pages/Diagnose";
import Dashboard from "../pages/Dashboard";
import History from "../pages/History";
import PredictionDetail from "../pages/PredictionDetail";
import NotFound from "../pages/NotFound";

import PredictionResult from "../components/PredictionResult";
import DiseaseInformation from "../components/DiseaseInformation";
import GradCAMViewer from "../components/GradCAMViewer";
import ImagePreview from "../components/ImagePreview";
import DashboardStatCard from "../components/DashboardStatCard";
import ErrorMessage from "../components/ErrorMessage";
import * as api from "../services/api";

describe("Phase 14: Comprehensive Frontend Edge Cases & Validation Tests", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  // 1. Healthy Prediction Semantic Display
  it("1. Healthy prediction does not render misleading 'Disease: Healthy', renders 'Healthy Plant'", () => {
    const mockHealthyPred = {
      prediction_id: 10,
      predicted_class: "Tomato___healthy",
      plant: "Tomato",
      disease: "Healthy",
      status: "Healthy",
      confidence: 0.994,
      is_low_confidence: false,
      top_predictions: [
        { class: "Tomato___healthy", confidence: 0.994, plant: "Tomato", disease: "Healthy" },
      ],
      created_at: "2026-10-08T12:00:00Z",
    };

    render(<PredictionResult prediction={mockHealthyPred} />);

    // Must NOT state "Disease: Healthy"
    expect(screen.queryByText("Disease: Healthy")).not.toBeInTheDocument();
    // Must display Healthy Plant badge and status
    expect(screen.getByRole("status")).toHaveTextContent(/Healthy Plant/i);
    expect(screen.getByText(/Plant Health Status: Healthy/i)).toBeInTheDocument();
  });

  // 2. Botanical guidance for healthy foliage
  it("2. Botanical disease information for healthy plants displays cultural care rather than chemical spray", () => {
    const healthyInfo = {
      plant_name: "Tomato",
      disease_name: "Healthy",
      display_name: "Tomato (Healthy)",
      is_healthy: true,
      information_available: true,
      description: "Non-pathological foliar tissue with normal chloroplast density and balanced cellular vigor.",
      symptoms: "Normal pigmentation; no chlorosis, necrotic spotting, or stippling.",
      general_management: "Maintain uniform soil moisture. Scout weekly for early pest vectors.",
      prevention: "Adhere to standard crop rotation schedule and clean pruning tools.",
    };

    render(<DiseaseInformation diseaseInformation={healthyInfo} isHealthy={true} />);

    expect(screen.getByText(/Plant Health Status: Healthy/i)).toBeInTheDocument();
    expect(screen.getByText(/Maintain uniform soil moisture/i)).toBeInTheDocument();
    expect(screen.queryByText(/fungicide spray/i)).not.toBeInTheDocument();
  });

  // 3. Grad-CAM visual explainability & non-causal disclaimer
  it("3. Grad-CAM viewer displays comparison slider and preserves non-causal disclaimer", () => {
    render(
      <GradCAMViewer
        predictionId={42}
        originalImageUrl="http://localhost:8000/api/v1/predictions/42/image"
        gradcamUrl="http://localhost:8000/api/v1/predictions/42/gradcam"
        previewFallbackUrl="http://localhost:8000/api/v1/predictions/42/image"
        predictedClass="Tomato___Early_blight"
      />
    );

    // Verify title and non-causal disclaimer
    expect(screen.getByText("AI Explanation")).toBeInTheDocument();
    expect(screen.getByText(/Grad-CAM highlights image regions associated with the model's prediction/i)).toBeInTheDocument();
    expect(screen.getByText(/It does not establish biological causation/i)).toBeInTheDocument();

    // Switch to Interactive Comparison mode to reveal the blending slider
    const sliderBtn = screen.getByRole("button", { name: /Interactive Comparison/i });
    fireEvent.click(sliderBtn);
    expect(screen.getByRole("slider", { name: /Grad-CAM comparison slider/i })).toBeInTheDocument();
  });

  // 4. Missing / broken Grad-CAM image error state
  it("4. Grad-CAM viewer handles broken image cleanly with informative alert", () => {
    render(
      <GradCAMViewer
        predictionId={99}
        originalImageUrl="http://localhost:8000/api/v1/predictions/99/image"
        gradcamUrl="http://localhost:8000/api/v1/predictions/99/gradcam"
        predictedClass="Apple___Apple_scab"
      />
    );

    const gradcamImg = screen.getByAltText(/Grad-CAM explanation highlighting image regions/i);
    fireEvent.error(gradcamImg);

    expect(screen.getByText(/The Grad-CAM explanation image could not be loaded from the backend/i)).toBeInTheDocument();
  });

  // 5. Routing: NotFound 404 page for unknown URLs
  it("5. Routing: Unmapped URL renders accessible NotFound 404 page with return links", () => {
    render(
      <MemoryRouter initialEntries={["/unmapped/unknown/path"]}>
        <Routes>
          <Route path="/" element={<Home backendHealth={{ online: true }} />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </MemoryRouter>
    );

    expect(screen.getByText("Page Not Found")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Return Home/i })).toBeInTheDocument();
  });

  // 6. Error handling: 400 Bad Request error alert
  it("6. Error handling: Renders user-friendly message for invalid format error", () => {
    render(
      <ErrorMessage
        title="Invalid File"
        message="Unsupported file format '.pdf'. Allowed extensions: .jpg, .jpeg, .png, .webp"
      />
    );

    expect(screen.getByRole("alert")).toBeInTheDocument();
    expect(screen.getByText(/Unsupported file format '\.pdf'/i)).toBeInTheDocument();
  });

  // 7. Error handling: 413 Payload Too Large error
  it("7. Error handling: Renders friendly notice when upload exceeds size cap", () => {
    render(
      <ErrorMessage
        title="File Too Large"
        message="File exceeds maximum allowed size of 10MB."
      />
    );

    expect(screen.getByText(/File exceeds maximum allowed size of 10MB/i)).toBeInTheDocument();
  });

  // 8. Prediction detail 404 handling
  it("8. Prediction detail page renders friendly not-found banner for nonexistent ID", async () => {
    vi.spyOn(api, "fetchPredictionDetail").mockRejectedValue(
      new Error("Prediction with ID 999999 not found.")
    );

    render(
      <MemoryRouter initialEntries={["/predictions/999999"]}>
        <Routes>
          <Route path="/predictions/:id" element={<PredictionDetail />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("Prediction Not Found")).toBeInTheDocument();
      expect(screen.getByText(/Prediction with ID 999999 not found/i)).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /Return to Prediction History/i })).toBeInTheDocument();
    });
  });

  // 9. Dashboard network failure error banner
  it("9. Dashboard renders alert with retry trigger on network timeout", async () => {
    vi.spyOn(api, "getDashboardStats").mockRejectedValue(new Error("Connection refused on port 8000"));
    vi.spyOn(api, "getPredictionHistory").mockRejectedValue(new Error("Connection refused on port 8000"));

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
      expect(screen.getByText(/Connection refused on port 8000/i)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Try Again/i })).toBeInTheDocument();
    });
  });

  // 10. Dashboard empty state without fake numbers
  it("10. Dashboard empty state displays clean prompt with CTA to analyze", async () => {
    vi.spyOn(api, "getDashboardStats").mockResolvedValue({
      total_predictions: 0,
      healthy_count: 0,
      diseased_count: 0,
      low_confidence_count: 0,
      average_confidence: 0.0,
      disease_distribution: {},
    });
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue({ items: [], total: 0 });

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/No analysis activity yet/i)).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /Analyze a Leaf/i })).toBeInTheDocument();
    });
  });

  // 11. History empty state prompt
  it("11. History empty state renders friendly prompt and link to diagnose", async () => {
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue({ items: [], total: 0 });

    render(
      <MemoryRouter>
        <History />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/No predictions yet/i)).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /Analyze a Leaf/i })).toHaveAttribute("href", "/diagnose");
    });
  });

  // 12. History search with zero matching records
  it("12. History search with zero matching results renders clean no-match notice", async () => {
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue({ items: [], total: 0 });

    render(
      <MemoryRouter>
        <History />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByPlaceholderText(/Search by plant or condition/i)).toBeInTheDocument();
    });

    const searchInput = screen.getByPlaceholderText(/Search by plant or condition/i);
    fireEvent.change(searchInput, { target: { value: "NonexistentCrop123" } });

    await waitFor(() => {
      expect(screen.getByText(/No matching predictions found/i)).toBeInTheDocument();
    });
  });

  // 13. Accessible controls have aria-label and accessible interactive roles
  it("13. Accessible stat cards and navigation elements render semantic attributes", () => {
    render(
      <DashboardStatCard
        title="Diseased Plants"
        value={14}
        subtitle="Specimens requiring intervention"
        badgeText="Pathology"
        badgeType="diseased"
        accentColor="var(--status-diseased)"
      />
    );

    const card = screen.getByRole("region", { name: /Diseased Plants statistic/i });
    expect(card).toBeInTheDocument();
    expect(card).toHaveTextContent("14");
    expect(card).toHaveTextContent("Pathology");
  });

  // 14. ImagePreview metadata and actions
  it("14. ImagePreview renders file details, choose different, and analyze button", () => {
    const mockFile = new File(["dummy content"], "sample_tomato.jpg", { type: "image/jpeg" });
    const onAnalyze = vi.fn();
    const onReplace = vi.fn();
    const onRemove = vi.fn();

    render(
      <ImagePreview
        file={mockFile}
        previewUrl="blob:http://localhost:5173/mock-uuid"
        onAnalyze={onAnalyze}
        onReplace={onReplace}
        onRemove={onRemove}
        isLoading={false}
      />
    );

    expect(screen.getByText("sample_tomato.jpg")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Analyze Leaf/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Choose Different/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Remove selected leaf image/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Analyze Leaf/i }));
    expect(onAnalyze).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: /Choose Different/i }));
    expect(onReplace).toHaveBeenCalledTimes(1);
  });
});
