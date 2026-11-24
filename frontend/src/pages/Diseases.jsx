import React, { useEffect, useState, useCallback } from "react";
import { BookOpen, Search, ShieldCheck, Wrench, AlertCircle } from "lucide-react";
import { fetchDiseases } from "../services/api";
import LoadingState from "../components/LoadingState";
import ErrorMessage from "../components/ErrorMessage";

export default function Diseases() {
  const [diseases, setDiseases] = useState([]);
  const [searchTerm, setSearchTerm] = useState("");
  const [selectedCrop, setSelectedCrop] = useState("all");
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadCatalog = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await fetchDiseases();
      setDiseases(Array.isArray(data) ? data : []);
    } catch (err) {
      console.error("Failed to fetch diseases catalog:", err);
      setError(err.message || "Failed to load disease catalog from server.");
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    loadCatalog();
  }, [loadCatalog]);

  const crops = ["all", ...new Set(diseases.map((d) => d?.plant_name).filter(Boolean))];

  const filteredDiseases = diseases.filter((d) => {
    if (!d) return false;
    const plantName = (d.plant_name || "").toLowerCase();
    const diseaseName = (d.disease_name || "").toLowerCase();
    const symptoms = (d.symptoms || "").toLowerCase();
    const displayName = (d.display_name || "").toLowerCase();

    const matchesCrop =
      selectedCrop === "all" || plantName === selectedCrop.toLowerCase();

    const query = (searchTerm || "").toLowerCase().trim();
    if (!query) return matchesCrop;

    const matchesSearch =
      plantName.includes(query) ||
      diseaseName.includes(query) ||
      symptoms.includes(query) ||
      displayName.includes(query);

    return matchesCrop && matchesSearch;
  });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem", padding: "1.5rem 0" }}>
      {/* Header */}
      <div>
        <h2 style={{ fontSize: "1.8rem", fontWeight: 800, color: "var(--text-main)" }}>
          Crop Disease & Pathology Catalog
        </h2>
        <p style={{ fontSize: "0.88rem", color: "var(--text-muted)" }}>
          Curated botanical reference covering symptoms, cultural prevention, and integrated pest management.
        </p>
      </div>

      {/* Filter and Search Bar */}
      <div className="glass-card" style={{ display: "flex", gap: "1rem", flexWrap: "wrap", alignItems: "center" }}>
        {/* Search Input */}
        <div style={{ position: "relative", flex: "1 1 280px" }}>
          <Search
            size={18}
            color="var(--text-muted)"
            style={{ position: "absolute", left: "12px", top: "50%", transform: "translateY(-50%)" }}
          />
          <input
            type="text"
            placeholder="Search crop, symptom, or pathogen..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            style={{
              width: "100%",
              padding: "0.65rem 1rem 0.65rem 2.4rem",
              background: "rgba(0, 0, 0, 0.4)",
              border: "1px solid var(--border-subtle)",
              borderRadius: "8px",
              color: "var(--text-main)",
              fontFamily: "var(--font-body)",
              fontSize: "0.9rem",
              outline: "none",
            }}
          />
        </div>

        {/* Crop Pills */}
        <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
          {crops.map((crop) => (
            <button
              key={crop}
              onClick={() => setSelectedCrop(crop)}
              style={{
                padding: "0.4rem 0.8rem",
                borderRadius: "999px",
                border: "1px solid var(--border-subtle)",
                fontSize: "0.8rem",
                fontWeight: 600,
                cursor: "pointer",
                background: selectedCrop === crop ? "var(--emerald-500)" : "rgba(255, 255, 255, 0.04)",
                color: selectedCrop === crop ? "#041209" : "var(--text-muted)",
                transition: "var(--transition)",
              }}
            >
              {crop === "all" ? "All Crops" : crop}
            </button>
          ))}
        </div>
      </div>

      {/* Disease Cards Grid / Loading / Error / Empty */}
      {isLoading ? (
        <div style={{ padding: "2rem 0" }}>
          <LoadingState
            message="Loading disease knowledge base..."
            subtitle="Retrieving botanical pathology profiles from database"
          />
        </div>
      ) : error ? (
        <div style={{ padding: "1rem 0" }}>
          <ErrorMessage
            title="Unable to Load Disease Catalog"
            message={error}
            onRetry={loadCatalog}
            retryLabel="Retry Connection"
          />
        </div>
      ) : filteredDiseases.length === 0 ? (
        <div className="glass-card" style={{ textAlign: "center", padding: "3rem" }}>
          <BookOpen size={40} color="var(--emerald-400)" style={{ margin: "0 auto 1rem auto", opacity: 0.8 }} />
          <h3 style={{ fontSize: "1.2rem", color: "var(--text-main)", marginBottom: "0.5rem" }}>
            No Matching Disease Profiles Found
          </h3>
          <p style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
            Try adjusting your search keywords or crop filter.
          </p>
        </div>
      ) : (
        <div className="grid-2">
          {filteredDiseases.map((d) => {
            const isHealthy = Boolean(
              d.is_healthy || (d.disease_name && d.disease_name.toLowerCase().includes("healthy"))
            );

            return (
              <div
                key={d.id || d.model_class_name || `${d.plant_name}-${d.disease_name}`}
                className="glass-card"
                style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}
              >
                {/* Header */}
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                  <div>
                    <span
                      style={{
                        fontSize: "0.75rem",
                        textTransform: "uppercase",
                        color: "var(--text-muted)",
                        letterSpacing: "0.05em",
                      }}
                    >
                      {d.plant_name}
                    </span>
                    <h3
                      style={{
                        fontSize: "1.25rem",
                        fontWeight: 700,
                        color: isHealthy ? "var(--emerald-400)" : "var(--text-main)",
                      }}
                    >
                      {d.display_name || d.disease_name}
                    </h3>
                  </div>
                  {isHealthy ? (
                    <span className="badge badge-healthy">Normal Growth</span>
                  ) : (
                    <span className="badge badge-diseased">Pathogen</span>
                  )}
                </div>

                {/* Description */}
                <p style={{ fontSize: "0.85rem", color: "var(--text-muted)", lineHeight: 1.5 }}>
                  {d.description || "Botanical pathology profile recorded in PlantDx catalog."}
                </p>

                {/* Symptoms */}
                <div style={{ background: "rgba(0, 0, 0, 0.25)", padding: "0.75rem", borderRadius: "8px" }}>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: "0.4rem",
                      fontSize: "0.82rem",
                      fontWeight: 700,
                      color: "#fca5a5",
                      marginBottom: "0.25rem",
                    }}
                  >
                    <AlertCircle size={14} />
                    <span>Characteristic Symptoms</span>
                  </div>
                  <p style={{ fontSize: "0.8rem", color: "var(--text-main)", lineHeight: 1.4 }}>
                    {d.symptoms || "No foliar lesions, chlorosis, or necrotic symptoms observed for this class."}
                  </p>
                </div>

                {/* Management and Prevention */}
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.75rem", marginTop: "auto" }}>
                  <div style={{ background: "rgba(255, 255, 255, 0.02)", padding: "0.75rem", borderRadius: "8px" }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "0.3rem",
                        fontSize: "0.78rem",
                        fontWeight: 700,
                        color: "#fbbf24",
                        marginBottom: "0.2rem",
                      }}
                    >
                      <Wrench size={13} />
                      <span>Management</span>
                    </div>
                    <p style={{ fontSize: "0.75rem", color: "var(--text-muted)", lineHeight: 1.4 }}>
                      {d.general_management || d.management || "Maintain standard cultural practices."}
                    </p>
                  </div>

                  <div style={{ background: "rgba(255, 255, 255, 0.02)", padding: "0.75rem", borderRadius: "8px" }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "0.3rem",
                        fontSize: "0.78rem",
                        fontWeight: 700,
                        color: "var(--mint-accent)",
                        marginBottom: "0.2rem",
                      }}
                    >
                      <ShieldCheck size={13} />
                      <span>Prevention</span>
                    </div>
                    <p style={{ fontSize: "0.75rem", color: "var(--text-muted)", lineHeight: 1.4 }}>
                      {d.prevention || "Standard crop hygiene and monitoring."}
                    </p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
