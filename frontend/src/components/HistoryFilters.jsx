import React from "react";
import { Search, X, Filter } from "lucide-react";

export default function HistoryFilters({
  statusFilter = "all",
  onStatusChange,
  searchQuery = "",
  onSearchChange,
  onReset,
}) {
  return (
    <div
      className="card"
      style={{
        padding: "1rem 1.25rem",
        marginBottom: "1.5rem",
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        justifyContent: "space-between",
        gap: "1rem",
      }}
      role="search"
      aria-label="Filter prediction history"
    >
      {/* Search Input */}
      <div style={{ flex: "1 1 280px", position: "relative" }}>
        <div
          style={{
            position: "absolute",
            left: "0.75rem",
            top: "50%",
            transform: "translateY(-50%)",
            color: "var(--text-muted)",
            display: "flex",
            pointerEvents: "none",
          }}
        >
          <Search size={16} />
        </div>

        <input
          type="text"
          value={searchQuery}
          onChange={(e) => onSearchChange(e.target.value)}
          placeholder="Search by plant or condition (e.g. Tomato, Early Blight)..."
          style={{
            width: "100%",
            padding: "0.55rem 2.2rem 0.55rem 2.3rem",
            fontSize: "0.875rem",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border-subtle)",
            backgroundColor: "var(--bg-surface)",
            color: "var(--text-primary)",
            outline: "none",
            transition: "border-color 0.2s",
          }}
          onFocus={(e) => (e.target.style.borderColor = "var(--emerald-500)")}
          onBlur={(e) => (e.target.style.borderColor = "var(--border-subtle)")}
          aria-label="Search prediction records"
        />

        {searchQuery && (
          <button
            onClick={() => onSearchChange("")}
            style={{
              position: "absolute",
              right: "0.6rem",
              top: "50%",
              transform: "translateY(-50%)",
              background: "none",
              border: "none",
              color: "var(--text-muted)",
              cursor: "pointer",
              padding: "0.2rem",
              display: "flex",
            }}
            aria-label="Clear search query"
          >
            <X size={15} />
          </button>
        )}
      </div>

      {/* Status Filter Buttons */}
      <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.3rem", color: "var(--text-secondary)", fontSize: "0.85rem", marginRight: "0.25rem" }}>
          <Filter size={14} />
          <span style={{ fontWeight: 600 }}>Filter:</span>
        </div>

        {["all", "healthy", "diseased"].map((filterKey) => {
          const isActive = statusFilter === filterKey;
          const label = filterKey === "all" ? "All Conditions" : filterKey.charAt(0).toUpperCase() + filterKey.slice(1);

          return (
            <button
              key={filterKey}
              onClick={() => onStatusChange(filterKey)}
              style={{
                padding: "0.4rem 0.8rem",
                borderRadius: "var(--radius-sm)",
                fontSize: "0.85rem",
                fontWeight: 600,
                border: isActive ? "1px solid var(--emerald-600)" : "1px solid var(--border-subtle)",
                backgroundColor: isActive ? "var(--emerald-600)" : "var(--bg-surface)",
                color: isActive ? "#ffffff" : "var(--text-secondary)",
                cursor: "pointer",
                transition: "var(--transition)",
              }}
              aria-pressed={isActive}
            >
              {label}
            </button>
          );
        })}

        {(statusFilter !== "all" || searchQuery) && (
          <button
            onClick={onReset}
            className="btn btn-secondary"
            style={{
              padding: "0.4rem 0.7rem",
              fontSize: "0.8rem",
              marginLeft: "0.25rem",
            }}
            aria-label="Reset all filters"
          >
            Reset
          </button>
        )}
      </div>
    </div>
  );
}
