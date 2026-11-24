import React from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";

export default function Pagination({
  currentPage = 1,
  totalItems = 0,
  pageSize = 10,
  onPageChange,
}) {
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
  const isFirstPage = currentPage <= 1;
  const isLastPage = currentPage >= totalPages;

  if (totalItems === 0) return null;

  return (
    <nav
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        padding: "1rem 0",
        flexWrap: "wrap",
        gap: "0.75rem",
      }}
      aria-label="Pagination navigation"
    >
      <div style={{ fontSize: "0.85rem", color: "var(--text-muted)" }}>
        Showing{" "}
        <strong style={{ color: "var(--text-primary)" }}>
          {Math.min(totalItems, (currentPage - 1) * pageSize + 1)}
        </strong>{" "}
        to{" "}
        <strong style={{ color: "var(--text-primary)" }}>
          {Math.min(totalItems, currentPage * pageSize)}
        </strong>{" "}
        of <strong style={{ color: "var(--text-primary)" }}>{totalItems}</strong> records
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
        <button
          onClick={() => !isFirstPage && onPageChange(currentPage - 1)}
          disabled={isFirstPage}
          className="btn btn-secondary"
          style={{
            padding: "0.4rem 0.75rem",
            fontSize: "0.85rem",
            display: "inline-flex",
            alignItems: "center",
            gap: "0.25rem",
            cursor: isFirstPage ? "not-allowed" : "pointer",
            opacity: isFirstPage ? 0.5 : 1,
          }}
          aria-label="Go to previous page"
        >
          <ChevronLeft size={16} />
          <span>Previous</span>
        </button>

        <span
          style={{
            padding: "0.4rem 0.75rem",
            fontSize: "0.85rem",
            fontWeight: 600,
            color: "var(--text-secondary)",
            backgroundColor: "var(--bg-muted)",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border-subtle)",
          }}
          aria-current="page"
        >
          Page {currentPage} of {totalPages}
        </span>

        <button
          onClick={() => !isLastPage && onPageChange(currentPage + 1)}
          disabled={isLastPage}
          className="btn btn-secondary"
          style={{
            padding: "0.4rem 0.75rem",
            fontSize: "0.85rem",
            display: "inline-flex",
            alignItems: "center",
            gap: "0.25rem",
            cursor: isLastPage ? "not-allowed" : "pointer",
            opacity: isLastPage ? 0.5 : 1,
          }}
          aria-label="Go to next page"
        >
          <span>Next</span>
          <ChevronRight size={16} />
        </button>
      </div>
    </nav>
  );
}
