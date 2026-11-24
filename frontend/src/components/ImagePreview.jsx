import React from "react";
import { Sparkles, Trash2, RefreshCw, FileText } from "lucide-react";

export default function ImagePreview({
  file,
  previewUrl,
  onRemove,
  onAnalyze,
  isLoading = false,
  onReplace,
}) {
  if (!file || !previewUrl) return null;

  const formatFileSize = (bytes) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  return (
    <div
      className="card animate-fade-in"
      style={{
        display: "flex",
        flexDirection: "column",
        gap: "1.25rem",
        alignItems: "center",
        maxWidth: "600px",
        margin: "0 auto",
        width: "100%",
      }}
    >
      {/* Image Preview Container */}
      <div
        style={{
          position: "relative",
          width: "100%",
          maxHeight: "360px",
          display: "flex",
          justifyContent: "center",
          alignItems: "center",
          backgroundColor: "#000000",
          borderRadius: "var(--radius-md)",
          overflow: "hidden",
          border: "1px solid var(--border-subtle)",
        }}
      >
        <img
          src={previewUrl}
          alt={`Preview of selected specimen: ${file.name}`}
          style={{
            maxHeight: "360px",
            maxWidth: "100%",
            objectFit: "contain",
            display: "block",
          }}
        />

        {/* Top-Right Remove Button */}
        <button
          onClick={onRemove}
          disabled={isLoading}
          aria-label="Remove selected leaf image"
          title="Remove image"
          style={{
            position: "absolute",
            top: "10px",
            right: "10px",
            backgroundColor: "rgba(0, 0, 0, 0.65)",
            color: "#ffffff",
            border: "1px solid rgba(255, 255, 255, 0.2)",
            borderRadius: "var(--radius-full)",
            width: "36px",
            height: "36px",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            cursor: isLoading ? "not-allowed" : "pointer",
            transition: "var(--transition)",
          }}
        >
          <Trash2 size={16} />
        </button>
      </div>

      {/* File Metadata Bar */}
      <div
        style={{
          width: "100%",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          padding: "0.6rem 0.85rem",
          backgroundColor: "var(--bg-surface-subtle)",
          borderRadius: "var(--radius-sm)",
          fontSize: "0.85rem",
          color: "var(--text-secondary)",
          flexWrap: "wrap",
          gap: "0.5rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", overflow: "hidden" }}>
          <FileText size={15} color="var(--emerald-600)" />
          <span
            style={{
              fontWeight: 600,
              color: "var(--text-main)",
              whiteSpace: "nowrap",
              overflow: "hidden",
              textOverflow: "ellipsis",
              maxWidth: "280px",
            }}
            title={file.name}
          >
            {file.name}
          </span>
        </div>
        <span style={{ color: "var(--text-muted)", fontSize: "0.8rem" }}>
          {formatFileSize(file.size)}
        </span>
      </div>

      {/* Action Buttons */}
      <div
        style={{
          display: "flex",
          gap: "0.75rem",
          width: "100%",
          justifyContent: "center",
          flexWrap: "wrap",
        }}
      >
        {onReplace && (
          <button
            type="button"
            className="btn-secondary"
            onClick={onReplace}
            disabled={isLoading}
            style={{ flex: "1 1 140px" }}
          >
            <RefreshCw size={16} />
            <span>Choose Different</span>
          </button>
        )}

        <button
          type="button"
          className="btn-primary"
          onClick={onAnalyze}
          disabled={isLoading}
          style={{ flex: "2 1 200px" }}
          id="analyze-leaf-btn"
        >
          {isLoading ? (
            <>
              <RefreshCw size={18} className="animate-spin" />
              <span>Analyzing Leaf...</span>
            </>
          ) : (
            <>
              <Sparkles size={18} />
              <span>Analyze Leaf</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
