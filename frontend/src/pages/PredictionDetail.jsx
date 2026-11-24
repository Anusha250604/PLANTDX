import React, { useState, useEffect, useCallback } from "react";
import { useParams, Link, useNavigate } from "react-router-dom";
import { ArrowLeft, Trash2, Calendar, FileText, CheckCircle2 } from "lucide-react";
import { fetchPredictionDetail, deletePrediction, getOriginalImageUrl, getGradcamUrl } from "../services/api";
import PredictionResult from "../components/PredictionResult";
import TopPredictions from "../components/TopPredictions";
import GradCAMViewer from "../components/GradCAMViewer";
import DiseaseInformation from "../components/DiseaseInformation";
import Disclaimer from "../components/Disclaimer";
import ConfirmDelete from "../components/ConfirmDelete";
import LoadingState from "../components/LoadingState";
import ErrorMessage from "../components/ErrorMessage";
import { formatDateTime } from "../components/RecentPredictions";

export default function PredictionDetail() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Deletion modal state
  const [showDeleteModal, setShowDeleteModal] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);

  const loadPrediction = useCallback(async () => {
    if (!id || isNaN(parseInt(id, 10))) {
      setError(`Invalid prediction identifier "${id}". Expected a numeric ID.`);
      setLoading(false);
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const data = await fetchPredictionDetail(id);
      setDetail(data);
    } catch (err) {
      setError(err.message || `Prediction #${id} could not be found.`);
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    loadPrediction();
  }, [loadPrediction]);

  const handleDeleteConfirm = async () => {
    setIsDeleting(true);
    try {
      await deletePrediction(id);
      setIsDeleting(false);
      setShowDeleteModal(false);
      // Navigate back to history after successful deletion
      navigate("/history", { replace: true });
    } catch (err) {
      setIsDeleting(false);
      setError(`Failed to delete record: ${err.message}`);
      setShowDeleteModal(false);
    }
  };

  if (loading) {
    return (
      <div style={{ padding: "3rem 0" }}>
        <LoadingState message={`Retrieving prediction record #${id}...`} />
      </div>
    );
  }

  if (error || !detail) {
    return (
      <div style={{ padding: "2.5rem 0", maxWidth: "600px", margin: "0 auto" }}>
        <ErrorMessage
          title="Prediction Not Found"
          message={error || `Prediction #${id} does not exist in the database.`}
          onRetry={loadPrediction}
          retryLabel="Try Again"
        />
        <div style={{ marginTop: "1rem", textAlign: "center" }}>
          <Link to="/history" className="btn btn-secondary">
            ← Return to Prediction History
          </Link>
        </div>
      </div>
    );
  }

  const pred = detail.prediction || detail;
  const diseaseInfo = detail.disease_info || pred.disease_information || pred.disease_info;
  const originalImageUrl = pred.original_image_url || getOriginalImageUrl(pred.prediction_id || id);
  const gradcamUrl = pred.gradcam_url || getGradcamUrl(pred.prediction_id || id);

  return (
    <div style={{ padding: "2rem 0 3.5rem" }}>
      {/* Navigation & Action Bar */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "1.75rem",
          flexWrap: "wrap",
          gap: "1rem",
        }}
      >
        <Link
          to="/history"
          className="btn btn-secondary"
          style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", fontSize: "0.88rem" }}
        >
          <ArrowLeft size={16} />
          <span>Back to History</span>
        </Link>

        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
          <span
            style={{
              fontSize: "0.85rem",
              color: "var(--text-muted)",
              display: "flex",
              alignItems: "center",
              gap: "0.35rem",
            }}
          >
            <Calendar size={14} />
            <span>Recorded: {formatDateTime(pred.created_at)}</span>
          </span>

          <button
            onClick={() => setShowDeleteModal(true)}
            className="btn"
            style={{
              fontSize: "0.85rem",
              padding: "0.45rem 0.85rem",
              display: "inline-flex",
              alignItems: "center",
              gap: "0.35rem",
              backgroundColor: "#fee2e2",
              color: "var(--status-diseased)",
              border: "1px solid #fecaca",
              borderRadius: "var(--radius-sm)",
              cursor: "pointer",
            }}
            aria-label={`Delete prediction #${id}`}
          >
            <Trash2 size={14} />
            <span>Delete</span>
          </button>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: "1.75rem" }}>
        {/* 1. Primary Prediction Diagnosis Result Card */}
        <PredictionResult prediction={pred} />

        {/* 2. Top-K Candidate Predictions */}
        {pred.top_predictions && pred.top_predictions.length > 0 && (
          <TopPredictions topPredictions={pred.top_predictions} />
        )}

        {/* 3. Original Leaf Image & Grad-CAM Visual Explainability */}
        <GradCAMViewer
          predictionId={pred.prediction_id || id}
          originalImageUrl={originalImageUrl}
          gradcamUrl={gradcamUrl}
          previewFallbackUrl={originalImageUrl}
          predictedClass={pred.predicted_class}
        />

        {/* 4. Disease Botanical Knowledge & Actionable Management */}
        <DiseaseInformation diseaseInformation={diseaseInfo} />

        {/* 5. Medical / Agronomic Disclaimer */}
        <Disclaimer />
      </div>

      {/* Delete Confirmation Modal */}
      <ConfirmDelete
        prediction={{
          id: pred.prediction_id || id,
          plant_name: pred.plant,
          disease_name: pred.disease,
        }}
        isOpen={showDeleteModal}
        isDeleting={isDeleting}
        onConfirm={handleDeleteConfirm}
        onCancel={() => setShowDeleteModal(false)}
      />
    </div>
  );
}
