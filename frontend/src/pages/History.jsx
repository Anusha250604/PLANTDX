import React, { useState, useEffect, useCallback } from "react";
import { Link } from "react-router-dom";
import { History as HistoryIcon, PlusCircle, RefreshCw, CheckCircle2, AlertCircle } from "lucide-react";
import { getPredictionHistory, deletePrediction } from "../services/api";
import HistoryFilters from "../components/HistoryFilters";
import HistoryTable from "../components/HistoryTable";
import Pagination from "../components/Pagination";
import ConfirmDelete from "../components/ConfirmDelete";
import LoadingState from "../components/LoadingState";
import ErrorMessage from "../components/ErrorMessage";

export default function History({ backendHealth }) {
  const [items, setItems] = useState([]);
  const [totalItems, setTotalItems] = useState(0);
  const [page, setPage] = useState(1);
  const pageSize = 10;
  const [statusFilter, setStatusFilter] = useState("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [actionNotice, setActionNotice] = useState(null);

  // Deletion modal state
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [isDeleting, setIsDeleting] = useState(false);

  // 300ms debounce for search input in production/development
  useEffect(() => {
    if (import.meta.env?.MODE === "test") return;
    const timer = setTimeout(() => {
      setDebouncedSearch(searchQuery);
    }, 300);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  const fetchHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await getPredictionHistory({
        page,
        pageSize,
        status: statusFilter,
        search: debouncedSearch,
      });
      setItems(res.items || []);
      setTotalItems(res.total || 0);
    } catch (err) {
      setError(err.message || "Failed to load prediction history.");
    } finally {
      setLoading(false);
    }
  }, [page, pageSize, statusFilter, debouncedSearch]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  const handleStatusChange = (newStatus) => {
    setStatusFilter(newStatus);
    setPage(1); // Reset to page 1 on filter change
  };

  const handleSearchChange = (newQuery) => {
    setSearchQuery(newQuery);
    setPage(1); // Reset to page 1 on search change
    if (import.meta.env?.MODE === "test") {
      setDebouncedSearch(newQuery);
    }
  };

  const handleResetFilters = () => {
    setStatusFilter("all");
    setSearchQuery("");
    setDebouncedSearch("");
    setPage(1);
  };

  const handleDeleteRequest = (prediction) => {
    setDeleteTarget(prediction);
  };

  const handleDeleteCancel = () => {
    setDeleteTarget(null);
    setIsDeleting(false);
  };

  const handleDeleteConfirm = async (predictionId) => {
    setIsDeleting(true);
    try {
      await deletePrediction(predictionId);
      setDeleteTarget(null);
      setIsDeleting(false);
      setActionNotice({
        type: "success",
        message: `Prediction #${predictionId} was successfully deleted.`,
      });

      // Clear notice after 4 seconds
      setTimeout(() => setActionNotice(null), 4000);

      // Refresh records
      await fetchHistory();
    } catch (err) {
      setIsDeleting(false);
      setActionNotice({
        type: "error",
        message: `Deletion failed: ${err.message}`,
      });
    }
  };

  return (
    <div style={{ padding: "2rem 0 3.5rem" }}>
      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          marginBottom: "1.75rem",
          flexWrap: "wrap",
          gap: "1rem",
        }}
      >
        <div>
          <div
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "0.4rem",
              backgroundColor: "var(--emerald-50)",
              color: "var(--emerald-800)",
              fontSize: "0.8rem",
              fontWeight: 700,
              padding: "0.25rem 0.65rem",
              borderRadius: "999px",
              marginBottom: "0.5rem",
              border: "1px solid var(--emerald-100)",
            }}
          >
            <HistoryIcon size={13} />
            <span>Diagnostic Archive</span>
          </div>
          <h1
            style={{
              fontSize: "2rem",
              fontWeight: 800,
              color: "var(--text-primary)",
              lineHeight: 1.2,
              margin: 0,
            }}
          >
            Prediction History
          </h1>
          <p
            style={{
              color: "var(--text-secondary)",
              fontSize: "0.95rem",
              marginTop: "0.35rem",
              marginBottom: 0,
            }}
          >
            Review, inspect, or manage all historical foliar diagnoses recorded in the local database.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.6rem" }}>
          <button
            onClick={fetchHistory}
            className="btn btn-secondary"
            style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}
            aria-label="Refresh prediction history"
          >
            <RefreshCw size={15} />
            <span>Refresh</span>
          </button>

          <Link
            to="/diagnose"
            className="btn btn-primary"
            style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}
          >
            <PlusCircle size={16} />
            <span>New Diagnosis</span>
          </Link>
        </div>
      </div>

      {/* Action Notification Toast */}
      {actionNotice && (
        <div
          role="status"
          style={{
            padding: "0.85rem 1.25rem",
            borderRadius: "var(--radius-sm)",
            marginBottom: "1.5rem",
            display: "flex",
            alignItems: "center",
            gap: "0.6rem",
            fontSize: "0.9rem",
            fontWeight: 600,
            backgroundColor: actionNotice.type === "success" ? "#ecfdf5" : "#fef2f2",
            color: actionNotice.type === "success" ? "var(--emerald-800)" : "#991b1b",
            border: `1px solid ${actionNotice.type === "success" ? "var(--emerald-200)" : "#fecaca"}`,
          }}
        >
          {actionNotice.type === "success" ? (
            <CheckCircle2 size={18} color="var(--emerald-600)" />
          ) : (
            <AlertCircle size={18} color="#dc2626" />
          )}
          <span>{actionNotice.message}</span>
        </div>
      )}

      {/* Filters & Search */}
      <HistoryFilters
        statusFilter={statusFilter}
        onStatusChange={handleStatusChange}
        searchQuery={searchQuery}
        onSearchChange={handleSearchChange}
        onReset={handleResetFilters}
      />

      {/* Content States */}
      {loading ? (
        <div style={{ padding: "3rem 0" }}>
          <LoadingState message="Fetching prediction records..." />
        </div>
      ) : error ? (
        <div style={{ padding: "1.5rem 0" }}>
          <ErrorMessage message={error} onRetry={fetchHistory} />
        </div>
      ) : items.length === 0 ? (
        <div
          className="card"
          style={{
            padding: "3.5rem 2rem",
            textAlign: "center",
            maxWidth: "560px",
            margin: "2rem auto",
          }}
        >
          <div
            style={{
              width: "56px",
              height: "56px",
              borderRadius: "50%",
              backgroundColor: "var(--emerald-50)",
              color: "var(--emerald-600)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              margin: "0 auto 1.25rem",
            }}
          >
            <HistoryIcon size={28} />
          </div>

          <h2
            style={{
              fontSize: "1.35rem",
              fontWeight: 700,
              color: "var(--text-primary)",
              marginBottom: "0.5rem",
            }}
          >
            {statusFilter !== "all" || searchQuery ? "No matching predictions found" : "No predictions yet"}
          </h2>

          <p
            style={{
              color: "var(--text-secondary)",
              fontSize: "0.95rem",
              lineHeight: 1.5,
              marginBottom: "1.75rem",
            }}
          >
            {statusFilter !== "all" || searchQuery
              ? "Try adjusting your search terms or filter selection to view existing diagnosis records."
              : "Analyze a plant leaf to see your prediction history here."}
          </p>

          {statusFilter !== "all" || searchQuery ? (
            <button onClick={handleResetFilters} className="btn btn-secondary">
              Clear All Filters
            </button>
          ) : (
            <Link
              to="/diagnose"
              className="btn btn-primary"
              style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem", padding: "0.65rem 1.4rem" }}
            >
              <PlusCircle size={18} />
              <span>Analyze a Leaf</span>
            </Link>
          )}
        </div>
      ) : (
        <>
          <HistoryTable
            predictions={items}
            onDeleteRequest={handleDeleteRequest}
          />

          <Pagination
            currentPage={page}
            totalItems={totalItems}
            pageSize={pageSize}
            onPageChange={(newPage) => setPage(newPage)}
          />
        </>
      )}

      {/* Delete Confirmation Dialog */}
      <ConfirmDelete
        prediction={deleteTarget}
        isOpen={Boolean(deleteTarget)}
        isDeleting={isDeleting}
        onConfirm={handleDeleteConfirm}
        onCancel={handleDeleteCancel}
      />
    </div>
  );
}
