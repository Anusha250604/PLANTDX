import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";

import Dashboard from "../pages/Dashboard";
import History from "../pages/History";
import PredictionDetail from "../pages/PredictionDetail";
import DashboardStatCard from "../components/DashboardStatCard";
import DiseaseDistribution from "../components/DiseaseDistribution";
import HealthDistribution from "../components/HealthDistribution";
import RecentPredictions from "../components/RecentPredictions";
import HistoryFilters from "../components/HistoryFilters";
import HistoryTable from "../components/HistoryTable";
import Pagination from "../components/Pagination";
import ConfirmDelete from "../components/ConfirmDelete";
import * as api from "../services/api";

describe("Phase 13: Dashboard, History & Prediction Detail Unit & Integration Tests", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  const mockStats = {
    total_predictions: 12,
    healthy_count: 4,
    diseased_count: 7,
    low_confidence_count: 1,
    average_confidence: 0.945,
    min_confidence: 0.82,
    max_confidence: 0.99,
    disease_distribution: {
      "Tomato Early Blight": 5,
      "Potato Late Blight": 2,
      "Healthy": 4,
      "Tomato Target Spot": 1,
    },
  };

  const mockRecentHistory = {
    items: [
      {
        id: 101,
        plant_name: "Tomato",
        disease_name: "Early Blight",
        status: "Diseased",
        confidence: 0.965,
        created_at: "2026-10-08T10:15:00Z",
      },
      {
        id: 102,
        plant_name: "Tomato",
        disease_name: "Healthy",
        status: "Healthy",
        confidence: 0.985,
        created_at: "2026-10-08T09:45:00Z",
      },
    ],
    total: 12,
    page: 1,
    pageSize: 10,
  };

  // 1. Dashboard renders with header and controls
  it("1. Dashboard page renders telemetry header, refresh, and new diagnosis buttons", async () => {
    vi.spyOn(api, "getDashboardStats").mockResolvedValue(mockStats);
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue(mockRecentHistory);

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/Diagnostic Dashboard/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /Refresh dashboard statistics/i })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /New Diagnosis/i })).toBeInTheDocument();
  });

  // 2. Dashboard statistics render from API data
  it("2. Dashboard renders accurate summary metrics from real API response", async () => {
    vi.spyOn(api, "getDashboardStats").mockResolvedValue(mockStats);
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue(mockRecentHistory);

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("region", { name: /Total Analyses statistic/i })).toHaveTextContent("12");
      expect(screen.getByRole("region", { name: /Healthy Foliage statistic/i })).toHaveTextContent("4");
      expect(screen.getByRole("region", { name: /Diseased Plants statistic/i })).toHaveTextContent("7");
      expect(screen.getByRole("region", { name: /Average Confidence statistic/i })).toHaveTextContent("94.5%");
    });
  });

  // 3. Empty dashboard state
  it("3. Empty dashboard state renders clean prompt and CTA when total predictions is zero", async () => {
    vi.spyOn(api, "getDashboardStats").mockResolvedValue({
      total_predictions: 0,
      healthy_count: 0,
      diseased_count: 0,
      low_confidence_count: 0,
      average_confidence: 0,
      disease_distribution: {},
    });
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue({ items: [], total: 0 });

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/No analysis activity yet/i)).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /Analyze a Leaf/i })).toBeInTheDocument();
    });
  });

  // 4. Disease distribution renders
  it("4. Disease distribution renders ranked disease frequencies and percentage bars", () => {
    render(
      <DiseaseDistribution
        distribution={mockStats.disease_distribution}
        totalPredictions={mockStats.total_predictions}
      />
    );

    expect(screen.getByText("Disease Distribution")).toBeInTheDocument();
    expect(screen.getByText("Tomato Early Blight")).toBeInTheDocument();
    expect(screen.getByText("5")).toBeInTheDocument();
    expect(screen.getByText("Potato Late Blight")).toBeInTheDocument();
    expect(screen.getByText("2")).toBeInTheDocument();
  });

  // 5. Healthy vs diseased distribution renders
  it("5. Health breakdown renders comparative healthy and diseased proportions", () => {
    render(
      <HealthDistribution
        healthyCount={4}
        diseasedCount={7}
        lowConfidenceCount={1}
        totalPredictions={12}
      />
    );

    expect(screen.getByText("Health Breakdown")).toBeInTheDocument();
    expect(screen.getByText("Healthy")).toBeInTheDocument();
    expect(screen.getByText("Diseased")).toBeInTheDocument();
    expect(screen.getByText("Uncertain")).toBeInTheDocument();
  });

  // 6. Recent predictions render on dashboard
  it("6. Recent predictions component renders rows with plant, condition, status, and view link", () => {
    render(
      <MemoryRouter>
        <RecentPredictions items={mockRecentHistory.items} />
      </MemoryRouter>
    );

    expect(screen.getByText("Recent Analyses")).toBeInTheDocument();
    expect(screen.getAllByText("Tomato").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("Early Blight")).toBeInTheDocument();
    expect(screen.getByText("96.5%")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /View details for prediction #101/i })).toHaveAttribute(
      "href",
      "/predictions/101"
    );
  });

  // 7. History page renders
  it("7. History page renders archive title, filters, and records", async () => {
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue(mockRecentHistory);

    render(
      <MemoryRouter>
        <History />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("Prediction History")).toBeInTheDocument();
      expect(screen.getByPlaceholderText(/Search by plant or condition/i)).toBeInTheDocument();
      expect(screen.getByText("#101")).toBeInTheDocument();
      expect(screen.getByText("#102")).toBeInTheDocument();
    });
  });

  // 8. History pagination works
  it("8. Pagination controls reflect page state and trigger navigation events", () => {
    const handlePageChange = vi.fn();

    render(
      <Pagination
        currentPage={1}
        totalItems={25}
        pageSize={10}
        onPageChange={handlePageChange}
      />
    );

    expect(screen.getByText(/Page 1 of 3/i)).toBeInTheDocument();
    const prevBtn = screen.getByRole("button", { name: /Go to previous page/i });
    const nextBtn = screen.getByRole("button", { name: /Go to next page/i });

    expect(prevBtn).toBeDisabled();
    expect(nextBtn).not.toBeDisabled();

    fireEvent.click(nextBtn);
    expect(handlePageChange).toHaveBeenCalledWith(2);
  });

  // 9. History empty state
  it("9. History empty state renders friendly prompt and link to diagnose", async () => {
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue({ items: [], total: 0 });

    render(
      <MemoryRouter>
        <History />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/No predictions yet/i)).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /Analyze a Leaf/i })).toHaveAttribute(
        "href",
        "/diagnose"
      );
    });
  });

  // 10. History filters work
  it("10. History filters switch status tabs and fire search queries", async () => {
    const fetchSpy = vi.spyOn(api, "getPredictionHistory").mockResolvedValue(mockRecentHistory);

    render(
      <MemoryRouter>
        <History />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("Prediction History")).toBeInTheDocument();
    });

    const healthyBtn = screen.getByRole("button", { name: /Healthy/i });
    fireEvent.click(healthyBtn);

    expect(fetchSpy).toHaveBeenCalledWith(
      expect.objectContaining({ status: "healthy", page: 1 })
    );

    const searchInput = screen.getByPlaceholderText(/Search by plant or condition/i);
    fireEvent.change(searchInput, { target: { value: "Apple" } });

    expect(fetchSpy).toHaveBeenCalledWith(
      expect.objectContaining({ search: "Apple", page: 1 })
    );
  });

  // 11. Prediction detail renders
  it("11. Prediction detail page renders diagnosis, top candidate probabilities, and guidance", async () => {
    const mockDetail = {
      prediction: {
        prediction_id: 202,
        plant: "Tomato",
        disease: "Early Blight",
        predicted_class: "Tomato___Early_blight",
        status: "Diseased",
        confidence: 0.978,
        top_predictions: [
          { class: "Tomato___Early_blight", confidence: 0.978, plant: "Tomato", disease: "Early Blight" },
        ],
        created_at: "2026-10-08T11:00:00Z",
      },
      disease_info: {
        plant_name: "Tomato",
        disease_name: "Early Blight",
        description: "Foliar blight pathogen.",
        symptoms: "Target leaf spots.",
        general_management: "Crop rotation and copper sprays.",
        prevention: "Mulching and spacing.",
        is_healthy: false,
        information_available: true,
      },
    };

    vi.spyOn(api, "fetchPredictionDetail").mockResolvedValue(mockDetail);

    render(
      <MemoryRouter initialEntries={["/predictions/202"]}>
        <Routes>
          <Route path="/predictions/:id" element={<PredictionDetail />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("Back to History")).toBeInTheDocument();
      expect(screen.getAllByText("Tomato").length).toBeGreaterThanOrEqual(1);
      expect(screen.getAllByText("Early Blight").length).toBeGreaterThanOrEqual(1);
      expect(screen.getAllByText(/97.8/i).length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText("Disease Information")).toBeInTheDocument();
    });
  });

  // 12. Prediction detail 404
  it("12. Prediction detail 404 displays error notice when ID does not exist", async () => {
    vi.spyOn(api, "fetchPredictionDetail").mockRejectedValue(
      new Error("Prediction #999 could not be retrieved.")
    );

    render(
      <MemoryRouter initialEntries={["/predictions/999"]}>
        <Routes>
          <Route path="/predictions/:id" element={<PredictionDetail />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("Prediction Not Found")).toBeInTheDocument();
      expect(screen.getByText(/Prediction #999 could not be retrieved/i)).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /Return to Prediction History/i })).toBeInTheDocument();
    });
  });

  // 13. Delete confirmation appears
  it("13. Delete confirmation modal displays specimen summary and cancel/confirm buttons", () => {
    const handleConfirm = vi.fn();
    const handleCancel = vi.fn();

    render(
      <ConfirmDelete
        prediction={{ id: 55, plant_name: "Potato", disease_name: "Late Blight" }}
        isOpen={true}
        isDeleting={false}
        onConfirm={handleConfirm}
        onCancel={handleCancel}
      />
    );

    expect(screen.getByText(/Delete prediction from history\?/i)).toBeInTheDocument();
    expect(screen.getByText(/Potato — Late Blight/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Cancel/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Delete Record/i })).toBeInTheDocument();
  });

  // 14. Successful deletion refreshes state
  it("14. Deleting a record calls delete API and refreshes history listing", async () => {
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue(mockRecentHistory);
    const deleteSpy = vi.spyOn(api, "deletePrediction").mockResolvedValue({ success: true });

    render(
      <MemoryRouter>
        <History />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("#101")).toBeInTheDocument();
    });

    const deleteBtn = screen.getByRole("button", { name: /Delete prediction #101/i });
    fireEvent.click(deleteBtn);

    // Confirmation dialog should open
    expect(screen.getByText(/Delete prediction from history\?/i)).toBeInTheDocument();

    const confirmBtn = screen.getByRole("button", { name: /Delete Record/i });
    fireEvent.click(confirmBtn);

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith(101);
    });
  });

  // 15. Delete failure displays error
  it("15. Delete failure displays error notification without crashing", async () => {
    vi.spyOn(api, "getPredictionHistory").mockResolvedValue(mockRecentHistory);
    vi.spyOn(api, "deletePrediction").mockRejectedValue(new Error("Server write error"));

    render(
      <MemoryRouter>
        <History />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("#101")).toBeInTheDocument();
    });

    const deleteBtn = screen.getByRole("button", { name: /Delete prediction #101/i });
    fireEvent.click(deleteBtn);

    const confirmBtn = screen.getByRole("button", { name: /Delete Record/i });
    fireEvent.click(confirmBtn);

    await waitFor(() => {
      expect(screen.getByText(/Deletion failed: Server write error/i)).toBeInTheDocument();
    });
  });

  // 16. Loading state
  it("16. Loading state renders while dashboard is fetching statistics", () => {
    vi.spyOn(api, "getDashboardStats").mockReturnValue(new Promise(() => {})); // Never resolves
    vi.spyOn(api, "getPredictionHistory").mockReturnValue(new Promise(() => {}));

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>
    );

    expect(screen.getByText(/Loading diagnostic activity statistics/i)).toBeInTheDocument();
  });

  // 17. Backend error state
  it("17. Backend error state renders alert with retry trigger on failure", async () => {
    vi.spyOn(api, "getDashboardStats").mockRejectedValue(new Error("Cannot connect to port 8000"));
    vi.spyOn(api, "getPredictionHistory").mockRejectedValue(new Error("Cannot connect to port 8000"));

    render(
      <MemoryRouter>
        <Dashboard />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeInTheDocument();
      expect(screen.getByText(/Cannot connect to port 8000/i)).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /Try Again/i })).toBeInTheDocument();
    });
  });

  // 18. Responsive stat cards render
  it("18. DashboardStatCard component renders semantic title, value, and badge", () => {
    render(
      <DashboardStatCard
        title="Total Analyses"
        value={42}
        subtitle="Specimens processed"
        badgeText="Active"
        badgeType="healthy"
      />
    );

    expect(screen.getByText(/Total Analyses/i)).toBeInTheDocument();
    expect(screen.getByText("42")).toBeInTheDocument();
    expect(screen.getByText("Specimens processed")).toBeInTheDocument();
    expect(screen.getByText("Active")).toBeInTheDocument();
  });
});
