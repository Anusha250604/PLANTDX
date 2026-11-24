import React, { useState } from "react";
import { Sparkles, AlertCircle, RefreshCw } from "lucide-react";
import { getFullMediaUrl, getGradcamUrl, getOriginalImageUrl } from "../services/api";

export default function GradCAMViewer({
  predictionId,
  originalImageUrl,
  gradcamUrl,
  previewFallbackUrl,
  predictedClass = "",
}) {
  const [sliderPos, setSliderPos] = useState(50);
  const [viewMode, setViewMode] = useState("side-by-side"); // "side-by-side" | "slider"
  const [imgError, setImgError] = useState(false);
  const [isGradcamLoaded, setIsGradcamLoaded] = useState(false);

  // Compute canonical image URLs
  const resolvedGradcamUrl =
    gradcamUrl ? getFullMediaUrl(gradcamUrl) : (predictionId ? getGradcamUrl(predictionId) : null);

  const resolvedOriginalUrl =
    originalImageUrl
      ? getFullMediaUrl(originalImageUrl)
      : (predictionId ? getOriginalImageUrl(predictionId) : previewFallbackUrl);

  if (!resolvedGradcamUrl && !resolvedOriginalUrl) {
    return null;
  }

  return (
    <div className="card animate-fade-in" style={{ width: "100%", backgroundColor: "var(--bg-surface)" }}>
      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          borderBottom: "1px solid var(--border-subtle)",
          paddingBottom: "1rem",
          marginBottom: "1.25rem",
          flexWrap: "wrap",
          gap: "0.75rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
          <div
            style={{
              padding: "0.45rem",
              borderRadius: "var(--radius-sm)",
              backgroundColor: "var(--emerald-50)",
              color: "var(--emerald-600)",
            }}
          >
            <Sparkles size={20} />
          </div>
          <div>
            <h3 style={{ fontSize: "1.15rem", fontWeight: 700, color: "var(--text-main)" }}>
              AI Explanation
            </h3>
            <p style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
              Grad-CAM visualization of regions associated with the model's prediction.
            </p>
          </div>
        </div>

        {/* View Toggle */}
        <div
          style={{
            display: "flex",
            backgroundColor: "var(--bg-surface-subtle)",
            padding: "0.2rem",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border-subtle)",
          }}
        >
          <button
            type="button"
            onClick={() => setViewMode("side-by-side")}
            style={{
              padding: "0.35rem 0.75rem",
              borderRadius: "6px",
              border: "none",
              fontSize: "0.8rem",
              fontWeight: 600,
              cursor: "pointer",
              backgroundColor: viewMode === "side-by-side" ? "var(--emerald-600)" : "transparent",
              color: viewMode === "side-by-side" ? "#ffffff" : "var(--text-secondary)",
              transition: "var(--transition)",
            }}
          >
            Side-by-Side
          </button>
          <button
            type="button"
            onClick={() => setViewMode("slider")}
            style={{
              padding: "0.35rem 0.75rem",
              borderRadius: "6px",
              border: "none",
              fontSize: "0.8rem",
              fontWeight: 600,
              cursor: "pointer",
              backgroundColor: viewMode === "slider" ? "var(--emerald-600)" : "transparent",
              color: viewMode === "slider" ? "#ffffff" : "var(--text-secondary)",
              transition: "var(--transition)",
            }}
          >
            Interactive Comparison
          </button>
        </div>
      </div>

      {/* Image Display */}
      {imgError ? (
        <div
          style={{
            padding: "2rem",
            textAlign: "center",
            backgroundColor: "var(--bg-surface-subtle)",
            borderRadius: "var(--radius-sm)",
            color: "var(--text-muted)",
          }}
        >
          <AlertCircle size={24} color="var(--status-warning)" style={{ margin: "0 auto 0.5rem auto" }} />
          <p style={{ fontSize: "0.9rem" }}>
            The Grad-CAM explanation image could not be loaded from the backend.
          </p>
        </div>
      ) : viewMode === "side-by-side" ? (
        <div className="grid-2" style={{ alignItems: "stretch", gap: "1.25rem" }}>
          {/* Original Image */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              backgroundColor: "var(--bg-surface-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "1rem",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <div
              style={{
                fontSize: "0.85rem",
                fontWeight: 700,
                color: "var(--text-main)",
                marginBottom: "0.75rem",
              }}
            >
              Original Image
            </div>
            <div
              style={{
                width: "100%",
                height: "280px",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                backgroundColor: "#000000",
                borderRadius: "var(--radius-sm)",
                overflow: "hidden",
              }}
            >
              <img
                src={resolvedOriginalUrl}
                alt="Original uploaded leaf specimen"
                style={{
                  maxHeight: "100%",
                  maxWidth: "100%",
                  objectFit: "contain",
                  display: "block",
                }}
              />
            </div>
          </div>

          {/* Grad-CAM Explanation */}
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              backgroundColor: "var(--bg-surface-subtle)",
              borderRadius: "var(--radius-md)",
              padding: "1rem",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <div
              style={{
                fontSize: "0.85rem",
                fontWeight: 700,
                color: "var(--emerald-800)",
                marginBottom: "0.75rem",
              }}
            >
              Grad-CAM Explanation
            </div>
            <div
              style={{
                width: "100%",
                height: "280px",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                backgroundColor: "#000000",
                borderRadius: "var(--radius-sm)",
                overflow: "hidden",
                position: "relative",
              }}
            >
              {!isGradcamLoaded && (
                <div
                  style={{
                    position: "absolute",
                    inset: 0,
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    backgroundColor: "rgba(0,0,0,0.5)",
                    color: "#ffffff",
                    fontSize: "0.85rem",
                    gap: "0.5rem",
                  }}
                >
                  <RefreshCw size={16} className="animate-spin" />
                  <span>Loading heatmap...</span>
                </div>
              )}
              <img
                src={resolvedGradcamUrl}
                alt="Grad-CAM explanation highlighting image regions associated with the model prediction"
                onLoad={() => setIsGradcamLoaded(true)}
                onError={() => setImgError(true)}
                style={{
                  maxHeight: "100%",
                  maxWidth: "100%",
                  objectFit: "contain",
                  display: "block",
                }}
              />
            </div>
          </div>
        </div>
      ) : (
        /* Slider Overlay View */
        <div style={{ textAlign: "center", padding: "0.5rem 0" }}>
          <div
            style={{
              position: "relative",
              width: "100%",
              maxWidth: "480px",
              height: "320px",
              margin: "0 auto",
              overflow: "hidden",
              borderRadius: "var(--radius-md)",
              border: "1px solid var(--border-subtle)",
              backgroundColor: "#000000",
            }}
          >
            {/* Base Image */}
            <img
              src={resolvedOriginalUrl}
              alt="Original leaf specimen"
              style={{
                width: "100%",
                height: "100%",
                objectFit: "contain",
                display: "block",
              }}
            />

            {/* Overlaid Heatmap with Clip Path */}
            <img
              src={resolvedGradcamUrl}
              alt="Grad-CAM explanation highlighting image regions associated with the model prediction"
              style={{
                position: "absolute",
                top: 0,
                left: 0,
                width: "100%",
                height: "100%",
                objectFit: "contain",
                clipPath: `polygon(${sliderPos}% 0, 100% 0, 100% 100%, ${sliderPos}% 100%)`,
              }}
            />

            {/* Divider Line */}
            <div
              style={{
                position: "absolute",
                top: 0,
                bottom: 0,
                left: `${sliderPos}%`,
                width: "3px",
                backgroundColor: "#ffffff",
                boxShadow: "0 0 8px rgba(0,0,0,0.8)",
              }}
            />
          </div>

          <div style={{ maxWidth: "380px", margin: "1rem auto 0 auto" }}>
            <label
              htmlFor="gradcam-slider"
              style={{
                fontSize: "0.82rem",
                color: "var(--text-secondary)",
                display: "block",
                marginBottom: "0.35rem",
              }}
            >
              Original Specimen &larr; Slide to Compare &rarr; Grad-CAM Explanation
            </label>
            <input
              id="gradcam-slider"
              type="range"
              min="0"
              max="100"
              value={sliderPos}
              onChange={(e) => setSliderPos(Number(e.target.value))}
              aria-label="Grad-CAM comparison slider"
              style={{
                width: "100%",
                accentColor: "var(--emerald-600)",
                cursor: "ew-resize",
              }}
            />
          </div>
        </div>
      )}

      {/* Saliency Legend & Explanatory Guidance */}
      <div
        style={{
          marginTop: "1.25rem",
          borderTop: "1px solid var(--border-subtle)",
          paddingTop: "1rem",
        }}
      >
        {/* Spectrum Bar */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.75rem",
            marginBottom: "0.85rem",
          }}
        >
          <span style={{ fontSize: "0.75rem", color: "var(--text-muted)", fontWeight: 500 }}>
            Low Importance
          </span>
          <div
            style={{
              flex: 1,
              height: "8px",
              borderRadius: "var(--radius-full)",
              background:
                "linear-gradient(90deg, #0000ff 0%, #00ffff 25%, #00ff00 50%, #ffff00 75%, #ff0000 100%)",
            }}
          />
          <span style={{ fontSize: "0.75rem", color: "var(--emerald-700)", fontWeight: 700 }}>
            High Saliency (Influential Regions)
          </span>
        </div>

        {/* Concise Disclaimer per Specification */}
        <div
          style={{
            fontSize: "0.78rem",
            color: "var(--text-secondary)",
            lineHeight: 1.5,
            fontStyle: "italic",
            backgroundColor: "var(--bg-surface-subtle)",
            padding: "0.6rem 0.85rem",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border-subtle)",
          }}
        >
          Grad-CAM highlights image regions associated with the model's prediction. It does not establish biological causation.
        </div>
      </div>
    </div>
  );
}
