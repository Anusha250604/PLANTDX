import React, { useState, useRef } from "react";
import { UploadCloud, Image as ImageIcon, AlertCircle } from "lucide-react";

const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
const ALLOWED_MIME_TYPES = [
  "image/jpeg",
  "image/jpg",
  "image/png",
  "image/webp",
];
const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10MB limit matching backend

export default function ImageUploader({ onFileSelect, disabled = false }) {
  const [isDragActive, setIsDragActive] = useState(false);
  const [validationError, setValidationError] = useState(null);
  const fileInputRef = useRef(null);

  const validateAndHandleFile = (file) => {
    setValidationError(null);

    if (!file) return;

    // Check MIME type or extension fallback
    const fileExt = "." + file.name.split(".").pop().toLowerCase();
    const isExtensionAllowed = ALLOWED_EXTENSIONS.includes(fileExt);
    const isMimeAllowed = ALLOWED_MIME_TYPES.includes(file.type.toLowerCase());

    if (!isMimeAllowed && !isExtensionAllowed) {
      const err = `Unsupported file format (${file.type || fileExt}). Please upload a JPG, JPEG, PNG, or WEBP image.`;
      setValidationError(err);
      return;
    }

    if (file.size > MAX_FILE_SIZE_BYTES) {
      const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
      const err = `File size (${sizeMB} MB) exceeds the 10 MB limit. Please select a smaller leaf image.`;
      setValidationError(err);
      return;
    }

    if (file.size === 0) {
      setValidationError("The selected image file is empty (0 bytes).");
      return;
    }

    onFileSelect(file);
  };

  const handleDragEnter = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled) setIsDragActive(true);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled) setIsDragActive(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);
    if (disabled) return;

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndHandleFile(e.dataTransfer.files[0]);
    }
  };

  const handleInputChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      validateAndHandleFile(e.target.files[0]);
    }
  };

  const handleBoxKeyDown = (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInputRef.current?.click();
    }
  };

  return (
    <div style={{ width: "100%" }}>
      {/* Hidden Accessible File Input */}
      <input
        ref={fileInputRef}
        type="file"
        id="plantdx-file-input"
        accept={ALLOWED_EXTENSIONS.join(",")}
        onChange={handleInputChange}
        disabled={disabled}
        style={{ display: "none" }}
        aria-label="Upload leaf image"
      />

      {/* Drag & Drop Zone */}
      <div
        role="button"
        tabIndex={disabled ? -1 : 0}
        onClick={() => !disabled && fileInputRef.current?.click()}
        onKeyDown={handleBoxKeyDown}
        onDragEnter={handleDragEnter}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        style={{
          border: `2px dashed ${
            isDragActive ? "var(--emerald-600)" : "var(--border-subtle)"
          }`,
          borderRadius: "var(--radius-lg)",
          backgroundColor: isDragActive
            ? "var(--emerald-50)"
            : "var(--bg-surface)",
          padding: "3.5rem 1.5rem",
          textAlign: "center",
          cursor: disabled ? "not-allowed" : "pointer",
          transition: "var(--transition)",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: "1rem",
        }}
      >
        <div
          style={{
            width: "64px",
            height: "64px",
            borderRadius: "var(--radius-full)",
            backgroundColor: isDragActive
              ? "var(--emerald-100)"
              : "var(--emerald-50)",
            color: "var(--emerald-600)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            transition: "var(--transition)",
          }}
        >
          <UploadCloud size={32} />
        </div>

        <div>
          <h3
            style={{
              fontSize: "1.15rem",
              fontWeight: 700,
              color: "var(--text-main)",
              marginBottom: "0.25rem",
            }}
          >
            Drag & drop a leaf image here
          </h3>
          <p style={{ fontSize: "0.9rem", color: "var(--text-muted)" }}>
            or{" "}
            <span
              style={{
                color: "var(--emerald-700)",
                fontWeight: 600,
                textDecoration: "underline",
              }}
            >
              choose an image
            </span>{" "}
            from your device
          </p>
        </div>

        <div
          style={{
            fontSize: "0.78rem",
            color: "var(--text-dim)",
            backgroundColor: "var(--bg-surface-subtle)",
            padding: "0.35rem 0.85rem",
            borderRadius: "var(--radius-full)",
          }}
        >
          Supported formats: JPG, JPEG, PNG, WEBP &bull; Max size: 10MB
        </div>
      </div>

      {/* Validation Error Banner */}
      {validationError && (
        <div
          role="alert"
          style={{
            marginTop: "1rem",
            backgroundColor: "var(--status-diseased-bg)",
            border: "1px solid var(--status-diseased-border)",
            borderRadius: "var(--radius-sm)",
            padding: "0.75rem 1rem",
            display: "flex",
            alignItems: "center",
            gap: "0.6rem",
            fontSize: "0.85rem",
            color: "var(--status-diseased)",
          }}
        >
          <AlertCircle size={18} style={{ flexShrink: 0 }} />
          <span>{validationError}</span>
        </div>
      )}
    </div>
  );
}
