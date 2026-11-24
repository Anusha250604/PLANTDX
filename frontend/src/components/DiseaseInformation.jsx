import React from "react";
import { BookOpen, AlertCircle, Wrench, ShieldCheck, ExternalLink, Info, CheckCircle2 } from "lucide-react";

export default function DiseaseInformation({
  diseaseInformation,
  informationAvailable = true,
  isHealthy = false,
}) {
  // If information is not available
  if (!informationAvailable || !diseaseInformation) {
    const fallbackPlant = diseaseInformation?.plant_name || diseaseInformation?.plant || null;
    const fallbackCondition = diseaseInformation?.disease_name || diseaseInformation?.disease || null;
    const fallbackTitle =
      diseaseInformation?.display_name ||
      (fallbackPlant && fallbackCondition ? `${fallbackPlant} (${fallbackCondition})` : "General Specimen");

    return (
      <div
        className="card animate-fade-in"
        style={{
          borderLeft: "4px solid var(--border-subtle)",
          backgroundColor: "var(--bg-surface-subtle)",
          width: "100%",
        }}
      >
        <div style={{ display: "flex", alignItems: "flex-start", gap: "0.75rem", marginBottom: "0.85rem" }}>
          <Info size={20} color="var(--text-muted)" style={{ flexShrink: 0, marginTop: "2px" }} />
          <div>
            <h4 style={{ fontSize: "0.98rem", fontWeight: 700, color: "var(--text-main)", marginBottom: "0.25rem" }}>
              Botanical Information Notice
            </h4>
            <p style={{ fontSize: "0.85rem", color: "var(--text-muted)", lineHeight: 1.5, marginBottom: "0.5rem" }}>
              Detailed information is currently unavailable for this class.
            </p>
            <div style={{ fontSize: "0.82rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
              Target: <strong>{fallbackTitle}</strong>. Class-specific pathology documentation and chemical recommendations are withheld pending verified agronomic evaluation.
            </div>
          </div>
        </div>

        {/* General safe cultural management guidance */}
        <div
          style={{
            borderTop: "1px solid var(--border-subtle)",
            paddingTop: "0.75rem",
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
            gap: "0.75rem",
          }}
        >
          <div style={{ backgroundColor: "var(--bg-surface)", padding: "0.75rem", borderRadius: "var(--radius-sm)" }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.35rem",
                fontSize: "0.82rem",
                fontWeight: 700,
                color: "var(--emerald-700)",
                marginBottom: "0.25rem",
              }}
            >
              <ShieldCheck size={15} />
              <span>General Cultural Practices</span>
            </div>
            <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", lineHeight: 1.4, margin: 0 }}>
              Ensure adequate air circulation between rows, avoid wetting foliar canopies during evening irrigation, and maintain general soil hygiene.
            </p>
          </div>
          <div style={{ backgroundColor: "var(--bg-surface)", padding: "0.75rem", borderRadius: "var(--radius-sm)" }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.35rem",
                fontSize: "0.82rem",
                fontWeight: 700,
                color: "#d97706",
                marginBottom: "0.25rem",
              }}
            >
              <AlertCircle size={15} />
              <span>Recommended Next Steps</span>
            </div>
            <p style={{ fontSize: "0.8rem", color: "var(--text-secondary)", lineHeight: 1.4, margin: 0 }}>
              Isolate suspect plants if lesions rapidly spread. Submit physical foliar specimens to a certified agricultural extension office for diagnostic confirmation.
            </p>
          </div>
        </div>
      </div>
    );
  }

  const {
    plant_name,
    disease_name,
    display_name,
    description,
    symptoms,
    general_management,
    prevention,
    source,
    source_url,
    is_healthy: healthyFlag,
  } = diseaseInformation;

  const healthyStatus = isHealthy || healthyFlag || false;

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
        <div style={{ display: "flex", alignItems: "center", gap: "0.6rem" }}>
          <div
            style={{
              padding: "0.45rem",
              borderRadius: "var(--radius-sm)",
              backgroundColor: healthyStatus ? "var(--emerald-50)" : "#fef2f2",
              color: healthyStatus ? "var(--emerald-600)" : "var(--status-diseased)",
            }}
          >
            {healthyStatus ? <CheckCircle2 size={20} /> : <BookOpen size={20} />}
          </div>
          <div>
            <h3 style={{ fontSize: "1.15rem", fontWeight: 700, color: "var(--text-main)" }}>
              {healthyStatus ? "Plant Health Status: Healthy" : "Disease Information"}
            </h3>
            <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
              {display_name || (healthyStatus ? `${plant_name} (Healthy)` : `${plant_name} — ${disease_name}`)}
            </div>
          </div>
        </div>

        {/* Source Link (Sanitized to prevent javascript: pseudo-protocol XSS) */}
        {source_url && (source_url.startsWith("http://") || source_url.startsWith("https://") || source_url.startsWith("/")) ? (
          <a
            href={source_url}
            target="_blank"
            rel="noopener noreferrer"
            className="btn-secondary"
            style={{
              fontSize: "0.8rem",
              padding: "0.4rem 0.8rem",
              gap: "0.35rem",
            }}
          >
            <span>View Source{source ? ` (${source})` : ""}</span>
            <ExternalLink size={13} />
          </a>
        ) : source ? (
          <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
            Source: {source}
          </div>
        ) : null}
      </div>

      {/* Structured Sections: About, Symptoms, General Management, Prevention */}
      <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
        {/* Section 1: About */}
        {description && (
          <div>
            <h4
              style={{
                fontSize: "0.92rem",
                fontWeight: 700,
                color: "var(--emerald-800)",
                marginBottom: "0.35rem",
                display: "flex",
                alignItems: "center",
                gap: "0.4rem",
              }}
            >
              <Info size={16} />
              <span>About</span>
            </h4>
            <p style={{ fontSize: "0.88rem", color: "var(--text-secondary)", lineHeight: 1.6 }}>
              {description}
            </p>
          </div>
        )}

        {/* Section 2: Symptoms */}
        {symptoms && (
          <div>
            <h4
              style={{
                fontSize: "0.92rem",
                fontWeight: 700,
                color: healthyStatus ? "var(--emerald-700)" : "#b91c1c",
                marginBottom: "0.35rem",
                display: "flex",
                alignItems: "center",
                gap: "0.4rem",
              }}
            >
              <AlertCircle size={16} />
              <span>{healthyStatus ? "Foliage Characteristics" : "Symptoms"}</span>
            </h4>
            <p style={{ fontSize: "0.88rem", color: "var(--text-secondary)", lineHeight: 1.6 }}>
              {symptoms}
            </p>
          </div>
        )}

        {/* Section 3 & 4: General Management & Prevention */}
        {(general_management || prevention) && (
          <div className="grid-2" style={{ gap: "1rem" }}>
            {general_management && (
              <div
                style={{
                  backgroundColor: "var(--bg-surface-subtle)",
                  padding: "1rem",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <h4
                  style={{
                    fontSize: "0.88rem",
                    fontWeight: 700,
                    color: "#b45309",
                    marginBottom: "0.4rem",
                    display: "flex",
                    alignItems: "center",
                    gap: "0.35rem",
                  }}
                >
                  <Wrench size={15} />
                  <span>General Management</span>
                </h4>
                <p style={{ fontSize: "0.84rem", color: "var(--text-secondary)", lineHeight: 1.55 }}>
                  {general_management}
                </p>
              </div>
            )}

            {prevention && (
              <div
                style={{
                  backgroundColor: "var(--bg-surface-subtle)",
                  padding: "1rem",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <h4
                  style={{
                    fontSize: "0.88rem",
                    fontWeight: 700,
                    color: "var(--emerald-700)",
                    marginBottom: "0.4rem",
                    display: "flex",
                    alignItems: "center",
                    gap: "0.35rem",
                  }}
                >
                  <ShieldCheck size={15} />
                  <span>Prevention</span>
                </h4>
                <p style={{ fontSize: "0.84rem", color: "var(--text-secondary)", lineHeight: 1.55 }}>
                  {prevention}
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
