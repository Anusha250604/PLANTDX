import { describe, it, expect, vi } from "vitest";
import React from "react";
import { render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

import Home from "../pages/Home";
import Diagnose from "../pages/Diagnose";
import Navbar from "../components/Navbar";
import ImageUploader from "../components/ImageUploader";
import ImagePreview from "../components/ImagePreview";
import LoadingState from "../components/LoadingState";
import ErrorMessage from "../components/ErrorMessage";
import PredictionResult from "../components/PredictionResult";
import TopPredictions from "../components/TopPredictions";
import DiseaseInformation from "../components/DiseaseInformation";
import GradCAMViewer from "../components/GradCAMViewer";
import ConfidenceBar from "../components/ConfidenceBar";

describe("PlantDx Professional Frontend Unit & Component Tests", () => {
  // Test 1: Home page renders
  it("1. Home page renders hero section, project statistics, workflow, and technology", () => {
    render(
      <MemoryRouter>
        <Home backendHealth={{ online: true }} />
      </MemoryRouter>
    );

    expect(screen.getByText(/Plant Disease Detection/i)).toBeInTheDocument();
    expect(screen.getByText(/with Explainable AI/i)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Analyze a Leaf/i })).toBeInTheDocument();
    expect(screen.getByText(/38/i)).toBeInTheDocument();
    expect(screen.getByText(/95.69%/i)).toBeInTheDocument();
    expect(screen.getByText(/94.60%/i)).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /How It Works/i })).toBeInTheDocument();
    expect(screen.getByText(/Core Technology Stack/i)).toBeInTheDocument();
  });

  // Test 2: Diagnose page renders
  it("2. Diagnose page renders header, subtitle, and uploader", () => {
    render(
      <MemoryRouter>
        <Diagnose backendHealth={{ online: true }} />
      </MemoryRouter>
    );

    expect(screen.getByText(/Plant Disease Diagnosis/i)).toBeInTheDocument();
    expect(
      screen.getByText(/Upload a plant leaf image to analyze it using Explainable AI/i)
    ).toBeInTheDocument();
    expect(screen.getByText(/Drag & drop a leaf image here/i)).toBeInTheDocument();
  });

  // Test 3: Navigation works
  it("3. Navigation renders accessible links to Home, Diagnose, Dashboard, and History with status indicator", () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <Navbar backendHealth={{ online: true }} />
      </MemoryRouter>
    );

    expect(screen.getByRole("link", { name: /PlantDx Home/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^Home$/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^Diagnose$/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^Dashboard$/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /^History$/i })).toBeInTheDocument();
    expect(screen.getByText(/● Backend Online/i)).toBeInTheDocument();
  });

  // Test 4: Upload component renders
  it("4. Upload component renders dropzone, file input, and format guidelines", () => {
    render(<ImageUploader onFileSelect={vi.fn()} />);

    expect(screen.getByText(/Drag & drop a leaf image here/i)).toBeInTheDocument();
    expect(screen.getByText(/choose an image/i)).toBeInTheDocument();
    expect(screen.getByText(/Supported formats: JPG, JPEG, PNG, WEBP/i)).toBeInTheDocument();
  });

  // Test 5: Invalid file is rejected
  it("5. Invalid file format is rejected by client validation without submitting", () => {
    const handleSelect = vi.fn();
    render(<ImageUploader onFileSelect={handleSelect} />);

    const input = document.getElementById("plantdx-file-input");
    const invalidFile = new File(["dummy text"], "notes.txt", { type: "text/plain" });

    fireEvent.change(input, { target: { files: [invalidFile] } });

    expect(handleSelect).not.toHaveBeenCalled();
    expect(screen.getByText(/Unsupported file format/i)).toBeInTheDocument();
  });

  // Test 6: Image preview works
  it("6. Image preview renders selected image filename and control buttons", () => {
    const file = new File(["leaf data"], "tomato_early_blight.jpg", { type: "image/jpeg" });
    const handleRemove = vi.fn();
    const handleAnalyze = vi.fn();
    const handleReplace = vi.fn();

    render(
      <ImagePreview
        file={file}
        previewUrl="blob:mock-url-tomato.jpg"
        onRemove={handleRemove}
        onAnalyze={handleAnalyze}
        onReplace={handleReplace}
        isLoading={false}
      />
    );

    expect(screen.getByText("tomato_early_blight.jpg")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Analyze Leaf/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Choose Different/i })).toBeInTheDocument();
  });

  // Test 7: Analyze button state works
  it("7. Analyze button is disabled during loading state to prevent duplicate submissions", () => {
    const file = new File(["leaf data"], "specimen.png", { type: "image/png" });

    render(
      <ImagePreview
        file={file}
        previewUrl="blob:mock-url-specimen.png"
        onRemove={vi.fn()}
        onAnalyze={vi.fn()}
        isLoading={true}
      />
    );

    const button = screen.getByRole("button", { name: /Analyzing Leaf.../i });
    expect(button).toBeDisabled();
  });

  // Test 8: Loading state works
  it("8. Loading state renders custom status message with accessible aria role", () => {
    render(
      <LoadingState
        message="Analyzing leaf..."
        subtitle="Running deep learning inference"
      />
    );

    expect(screen.getByRole("status")).toBeInTheDocument();
    expect(screen.getByText("Analyzing leaf...")).toBeInTheDocument();
    expect(screen.getByText("Running deep learning inference")).toBeInTheDocument();
  });

  // Test 9: Successful prediction renders
  it("9. Successful prediction renders AI Prediction banner, plant, condition, and status", () => {
    const mockPrediction = {
      prediction_id: 101,
      predicted_class: "Tomato___Early_blight",
      display_name: "Tomato Early Blight",
      plant: "Tomato",
      disease: "Early Blight",
      status: "Diseased",
      confidence: 0.9569,
      is_low_confidence: false,
      created_at: new Date().toISOString(),
    };

    render(<PredictionResult prediction={mockPrediction} />);

    expect(screen.getByText("AI Prediction")).toBeInTheDocument();
    expect(screen.getByText("Tomato")).toBeInTheDocument();
    expect(screen.getByText("Early Blight")).toBeInTheDocument();
    expect(screen.getAllByText("95.69%").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole("status")).toHaveTextContent(/Disease Detected/i);
  });

  // Test 10: Confidence renders
  it("10. Confidence progress bar renders numerical value and semantic progressbar", () => {
    render(<ConfidenceBar confidence={0.9569} status="Diseased" />);

    const bar = screen.getByRole("progressbar");
    expect(bar).toBeInTheDocument();
    expect(bar).toHaveAttribute("aria-valuenow", "95.7");
    expect(screen.getByText("95.7%")).toBeInTheDocument();
  });

  // Test 11: Disease information renders
  it("11. Disease information renders About, Symptoms, General Management, and Prevention", () => {
    const mockDiseaseInfo = {
      plant_name: "Tomato",
      disease_name: "Early Blight",
      display_name: "Tomato Early Blight",
      description: "Fungal pathology caused by Alternaria solani.",
      symptoms: "Concentric ring target spots on lower foliage.",
      general_management: "Remove blighted lower leaves and apply copper fungicide.",
      prevention: "Mulch base of plants and avoid overhead sprinkler watering.",
      source: "University Extension",
      source_url: "https://extension.example.edu/tomato-early-blight",
      is_healthy: false,
    };

    render(
      <DiseaseInformation
        diseaseInformation={mockDiseaseInfo}
        informationAvailable={true}
        isHealthy={false}
      />
    );

    expect(screen.getByText("Disease Information")).toBeInTheDocument();
    expect(screen.getByText("About")).toBeInTheDocument();
    expect(screen.getByText(/Fungal pathology caused by Alternaria solani/i)).toBeInTheDocument();
    expect(screen.getByText("Symptoms")).toBeInTheDocument();
    expect(screen.getByText(/Concentric ring target spots/i)).toBeInTheDocument();
    expect(screen.getByText("General Management")).toBeInTheDocument();
    expect(screen.getByText("Prevention")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /View Source/i })).toHaveAttribute(
      "href",
      "https://extension.example.edu/tomato-early-blight"
    );
  });

  // Test 12: Healthy result renders
  it("12. Healthy result renders Plant Health Status: Healthy without stating 'Disease: Healthy'", () => {
    const mockHealthyInfo = {
      plant_name: "Tomato",
      disease_name: "healthy",
      display_name: "Tomato Healthy",
      description: "Clean foliar specimen free from fungal or bacterial lesions.",
      symptoms: "Normal dark green color and vigorous growth.",
      general_management: "Maintain balanced nutrition and drip irrigation.",
      prevention: "Continue routine scouting.",
      is_healthy: true,
    };

    render(
      <DiseaseInformation
        diseaseInformation={mockHealthyInfo}
        informationAvailable={true}
        isHealthy={true}
      />
    );

    expect(screen.getByText("Plant Health Status: Healthy")).toBeInTheDocument();
    expect(screen.queryByText(/Disease: Healthy/i)).not.toBeInTheDocument();
  });

  // Test 13: Information-unavailable state works
  it("13. Information unavailable state displays notice without failing prediction", () => {
    render(
      <DiseaseInformation
        diseaseInformation={null}
        informationAvailable={false}
        isHealthy={false}
      />
    );

    expect(screen.getByText("Botanical Information Notice")).toBeInTheDocument();
    expect(
      screen.getByText(/Detailed information is currently unavailable for this class/i)
    ).toBeInTheDocument();
  });

  // Test 14: API error state works
  it("14. API error alert renders human-friendly message and retry button", () => {
    const handleRetry = vi.fn();

    render(
      <ErrorMessage
        title="Analysis Notice"
        message="Unable to connect to the PlantDx server. Please make sure the backend is running and try again."
        onRetry={handleRetry}
      />
    );

    expect(screen.getByRole("alert")).toBeInTheDocument();
    expect(
      screen.getByText(/Unable to connect to the PlantDx server/i)
    ).toBeInTheDocument();

    const retryBtn = screen.getByRole("button", { name: /Try Again/i });
    fireEvent.click(retryBtn);
    expect(handleRetry).toHaveBeenCalledTimes(1);
  });

  // Test 15: Grad-CAM renders
  it("15. Grad-CAM renders AI Explanation, original vs explanation labels, and disclaimer", () => {
    render(
      <GradCAMViewer
        predictionId={101}
        originalImageUrl="/api/v1/predictions/101/image"
        gradcamUrl="/api/v1/predictions/101/gradcam"
        predictedClass="Tomato Early Blight"
      />
    );

    expect(screen.getByText("AI Explanation")).toBeInTheDocument();
    expect(
      screen.getByText(/Grad-CAM visualization of regions associated with the model's prediction/i)
    ).toBeInTheDocument();
    expect(screen.getByText("Original Image")).toBeInTheDocument();
    expect(screen.getByText("Grad-CAM Explanation")).toBeInTheDocument();
    expect(
      screen.getByText(/Grad-CAM highlights image regions associated with the model's prediction. It does not establish biological causation/i)
    ).toBeInTheDocument();
  });
});
