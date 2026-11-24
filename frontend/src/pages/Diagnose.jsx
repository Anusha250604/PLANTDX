import React, { useState, useEffect } from "react";
import ImageUploader from "../components/ImageUploader";
import ImagePreview from "../components/ImagePreview";
import LoadingState from "../components/LoadingState";
import ErrorMessage from "../components/ErrorMessage";
import PredictionResult from "../components/PredictionResult";
import TopPredictions from "../components/TopPredictions";
import GradCAMViewer from "../components/GradCAMViewer";
import DiseaseInformation from "../components/DiseaseInformation";
import Disclaimer from "../components/Disclaimer";
import { predictLeaf, API_BASE_URL } from "../services/api";
import { RotateCcw, AlertTriangle } from "lucide-react";

export default function Diagnose({ backendHealth }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [predictionData, setPredictionData] = useState(null);

  // Clean up Object URL when file changes or unmounts
  useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith("blob:")) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const handleFileSelect = (file) => {
    setError(null);
    setPredictionData(null);
    if (previewUrl && previewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleRemoveImage = () => {
    if (previewUrl && previewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setError(null);
    setPredictionData(null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;

    setIsLoading(true);
    setError(null);
    setPredictionData(null);

    try {
      const data = await predictLeaf(selectedFile, 3);
      setPredictionData(data);
    } catch (err) {
      console.error("Prediction analysis failed:", err);
      setError(
        err.message ||
          "Unable to connect to the PlantDx server. Please make sure the backend is running and try again."
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleReset = () => {
    handleRemoveImage();
  };

  const isBackendOffline = backendHealth && !backendHealth.online;

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: "2rem",
        padding: "2rem 0 3.5rem 0",
        maxWidth: "1000px",
        margin: "0 auto",
        width: "100%",
      }}
    >
      {/* Page Title & Subtitle per Section 9 */}
      <div style={{ textAlign: "center" }}>
        <h1
          style={{
            fontSize: "2.2rem",
            fontWeight: 800,
            color: "var(--text-main)",
            marginBottom: "0.4rem",
          }}
        >
          Plant Disease Diagnosis
        </h1>
        <p
          style={{
            fontSize: "1rem",
            color: "var(--text-muted)",
            maxWidth: "640px",
            margin: "0 auto",
          }}
        >
          Upload a plant leaf image to analyze it using Explainable AI.
        </p>
      </div>

      {/* Backend Offline Warning Banner */}
      {isBackendOffline && (
        <div
          role="alert"
          style={{
            backgroundColor: "var(--status-warning-bg)",
            border: "1px solid var(--status-warning-border)",
            borderRadius: "var(--radius-sm)",
            padding: "0.85rem 1.25rem",
            display: "flex",
            alignItems: "center",
            gap: "0.75rem",
            color: "var(--status-warning)",
            fontSize: "0.88rem",
          }}
        >
          <AlertTriangle size={20} style={{ flexShrink: 0 }} />
          <div>
            <strong>Backend Offline: </strong>
            Unable to connect to the PlantDx server at <code>{API_BASE_URL || "/"}</code>. Please make sure the backend is running and try again.
          </div>
        </div>
      )}

      {/* Step 1: Upload */}
      {!selectedFile && !predictionData && (
        <div className="card-elevated animate-fade-in">
          <ImageUploader onFileSelect={handleFileSelect} disabled={isLoading} />
        </div>
      )}

      {/* Step 2: Preview before analysis */}
      {selectedFile && !predictionData && !isLoading && (
        <ImagePreview
          file={selectedFile}
          previewUrl={previewUrl}
          onRemove={handleRemoveImage}
          onAnalyze={handleAnalyze}
          isLoading={isLoading}
          onReplace={() => {
            const input = document.getElementById("plantdx-file-input");
            if (input) input.click();
          }}
        />
      )}

      {/* Step 3: Loading state */}
      {isLoading && (
        <LoadingState
          message="Analyzing leaf..."
          subtitle="Running deep learning inference and generating Grad-CAM visual explanation"
        />
      )}

      {/* Error handling alert */}
      {error && !isLoading && (
        <ErrorMessage
          title="Analysis Notice"
          message={error}
          onRetry={handleAnalyze}
          retryLabel="Try Again"
        />
      )}

      {/* Step 4: Results Display */}
      {predictionData && !isLoading && (
        <div
          className="animate-fade-in"
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "1.75rem",
          }}
        >
          {/* Action Bar: Analyze Another */}
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "1rem",
            }}
          >
            <div style={{ fontSize: "0.9rem", color: "var(--text-muted)" }}>
              Analysis complete for specimen: <strong>{selectedFile?.name || "Leaf image"}</strong>
            </div>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleReset}
              id="analyze-another-btn"
            >
              <RotateCcw size={16} />
              <span>Analyze Another Leaf</span>
            </button>
          </div>

          {/* 1. Prediction Result Card */}
          <PredictionResult prediction={predictionData} />

          {/* 2. Top Candidate Probabilities (if returned) */}
          {predictionData.top_predictions && predictionData.top_predictions.length > 0 && (
            <TopPredictions topPredictions={predictionData.top_predictions} />
          )}

          {/* 3. Grad-CAM Visual Explainability */}
          <GradCAMViewer
            predictionId={predictionData.prediction_id}
            originalImageUrl={predictionData.original_image_url}
            gradcamUrl={predictionData.gradcam_url}
            previewFallbackUrl={previewUrl}
            predictedClass={predictionData.predicted_class}
          />

          {/* 4. Disease / Botanical Information Guide */}
          <DiseaseInformation
            diseaseInformation={predictionData.disease_information || predictionData.disease_info}
            informationAvailable={predictionData.information_available ?? predictionData.disease_information_available ?? true}
            isHealthy={
              predictionData.status?.toLowerCase().includes("healthy") ||
              predictionData.predicted_class?.toLowerCase().includes("healthy")
            }
          />

          {/* 5. Agricultural Advisory Notice */}
          <Disclaimer />
        </div>
      )}
    </div>
  );
}
