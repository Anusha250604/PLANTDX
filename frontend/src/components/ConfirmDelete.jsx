import React, { useEffect } from "react";
import { AlertTriangle, Trash2, X } from "lucide-react";

export default function ConfirmDelete({
  prediction,
  isOpen,
  isDeleting,
  onConfirm,
  onCancel,
}) {
  useEffect(() => {
    function handleKeyDown(e) {
      if (e.key === "Escape" && isOpen && !isDeleting) {
        onCancel();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, isDeleting, onCancel]);

  if (!isOpen || !prediction) return null;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        backgroundColor: "rgba(15, 23, 42, 0.6)",
        backdropFilter: "blur(2px)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 100,
        padding: "1rem",
      }}
      role="dialog"
      aria-modal="true"
      aria-labelledby="delete-dialog-title"
      onClick={(e) => {
        if (e.target === e.currentTarget && !isDeleting) onCancel();
      }}
    >
      <div
        className="card"
        style={{
          width: "100%",
          maxWidth: "460px",
          padding: "1.75rem",
          borderRadius: "var(--radius-md)",
          boxShadow: "0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 8px 10px -6px rgba(0, 0, 0, 0.1)",
        }}
      >
        <div style={{ display: "flex", alignItems: "flex-start", gap: "1rem", marginBottom: "1.25rem" }}>
          <div
            style={{
              padding: "0.6rem",
              borderRadius: "50%",
              backgroundColor: "#fef2f2",
              color: "var(--status-diseased)",
              display: "flex",
              flexShrink: 0,
            }}
          >
            <AlertTriangle size={24} />
          </div>

          <div style={{ flex: 1 }}>
            <h3
              id="delete-dialog-title"
              style={{
                fontSize: "1.15rem",
                fontWeight: 700,
                color: "var(--text-primary)",
                margin: "0 0 0.35rem",
              }}
            >
              Delete prediction from history?
            </h3>
            <p style={{ fontSize: "0.875rem", color: "var(--text-secondary)", margin: 0, lineHeight: 1.5 }}>
              This will permanently remove the record for{" "}
              <strong style={{ color: "var(--text-primary)" }}>
                {prediction.plant_name} — {prediction.disease_name}
              </strong>{" "}
              (Prediction #{prediction.id}) and its stored Grad-CAM heatmaps. This action cannot be undone.
            </p>
          </div>

          <button
            onClick={onCancel}
            disabled={isDeleting}
            style={{
              background: "none",
              border: "none",
              color: "var(--text-muted)",
              cursor: "pointer",
              padding: "0.25rem",
              display: "flex",
            }}
            aria-label="Close dialog"
          >
            <X size={18} />
          </button>
        </div>

        <div style={{ display: "flex", justifyContent: "flex-end", gap: "0.75rem" }}>
          <button
            onClick={onCancel}
            disabled={isDeleting}
            className="btn btn-secondary"
            style={{ padding: "0.5rem 1rem", fontSize: "0.875rem" }}
          >
            Cancel
          </button>
          <button
            onClick={() => onConfirm(prediction.id)}
            disabled={isDeleting}
            className="btn"
            style={{
              backgroundColor: "var(--status-diseased)",
              color: "#ffffff",
              border: "none",
              padding: "0.5rem 1rem",
              fontSize: "0.875rem",
              fontWeight: 600,
              borderRadius: "var(--radius-sm)",
              display: "inline-flex",
              alignItems: "center",
              gap: "0.4rem",
              cursor: isDeleting ? "not-allowed" : "pointer",
              opacity: isDeleting ? 0.7 : 1,
            }}
          >
            <Trash2 size={15} />
            <span>{isDeleting ? "Deleting..." : "Delete Record"}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
