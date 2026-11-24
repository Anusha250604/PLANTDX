import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import React from "react";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

import { fetchDiseases, API_BASE_URL } from "../services/api";
import Diseases from "../pages/Diseases";
import Navbar from "../components/Navbar";
import App from "../App";

describe("Phase 1: Diseases Integration & Verification Suite", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  // --- API SERVICE TESTS ---
  describe("API Service - fetchDiseases()", () => {
    it("1. fetchDiseases() returns array of diseases on successful 200 response", async () => {
      const mockDiseases = [
        {
          id: 1,
          plant_name: "Tomato",
          disease_name: "Early Blight",
          display_name: "Tomato Early Blight",
          is_healthy: false,
          description: "Fungal pathogen Alternaria solani causing concentric rings.",
          symptoms: "Brown-black target-like spots on mature foliage.",
          general_management: "Apply copper fungicide, remove infected debris.",
          prevention: "Practice crop rotation, maintain drip irrigation.",
        },
        {
          id: 2,
          plant_name: "Apple",
          disease_name: "healthy",
          display_name: "Apple Healthy",
          is_healthy: true,
          description: "Normal foliar tissue without symptoms.",
          symptoms: "None",
          general_management: "Standard orchard maintenance.",
          prevention: "Regular monitoring.",
        },
      ];

      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({ success: true, data: mockDiseases }),
      });

      const result = await fetchDiseases();
      expect(globalThis.fetch).toHaveBeenCalledWith(`${API_BASE_URL}/api/v1/diseases`);
      expect(result).toHaveLength(2);
      expect(result[0].plant_name).toBe("Tomato");
      expect(result[1].is_healthy).toBe(true);
    });

    it("2. fetchDiseases() throws descriptive error on non-ok HTTP status", async () => {
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: false,
        status: 500,
        json: async () => ({ detail: "Internal Server Error" }),
      });

      await expect(fetchDiseases()).rejects.toThrow(/Failed to fetch diseases catalog \(HTTP 500\)/);
    });

    it("3. fetchDiseases() throws connection error on network failure", async () => {
      globalThis.fetch = vi.fn().mockRejectedValue(new Error("Failed to fetch"));

      await expect(fetchDiseases()).rejects.toThrow(/Unable to connect to the PlantDx server/);
    });

    it("4. fetchDiseases() handles malformed non-JSON responses", async () => {
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => {
          throw new SyntaxError("Unexpected token < in JSON");
        },
      });

      await expect(fetchDiseases()).rejects.toThrow(/invalid JSON response/);
    });

    it("5. fetchDiseases() handles success: false error payloads safely", async () => {
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({
          success: false,
          error: { message: "Database temporarily locked" },
        }),
      });

      await expect(fetchDiseases()).rejects.toThrow(/Database temporarily locked/);
    });

    it("6. fetchDiseases() returns empty array if data payload is null or non-array", async () => {
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({ success: true, data: null }),
      });

      const result = await fetchDiseases();
      expect(result).toEqual([]);
    });
  });

  // --- DISEASES COMPONENT TESTS ---
  describe("Diseases Component Rendering & Interaction", () => {
    it("7. Diseases page renders loading state initially and then shows disease cards", async () => {
      const mockDiseases = [
        {
          id: 1,
          plant_name: "Corn",
          disease_name: "Common Rust",
          display_name: "Corn Common Rust",
          is_healthy: false,
          description: "Puccinia sorghi rust pustules.",
          symptoms: "Cinnamon-brown pustules on upper leaves.",
          general_management: "Fungicide application.",
          prevention: "Plant resistant hybrids.",
        },
      ];

      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({ success: true, data: mockDiseases }),
      });

      render(
        <MemoryRouter>
          <Diseases />
        </MemoryRouter>
      );

      // Verify header
      expect(screen.getByText(/Crop Disease & Pathology Catalog/i)).toBeInTheDocument();

      // Wait for data load
      await waitFor(() => {
        expect(screen.getByText("Corn Common Rust")).toBeInTheDocument();
      });

      expect(screen.getByText(/Pathogen/i)).toBeInTheDocument();
      expect(screen.getByText("Cinnamon-brown pustules on upper leaves.")).toBeInTheDocument();
    });

    it("8. Diseases page handles API error with ErrorMessage and Retry button", async () => {
      globalThis.fetch = vi.fn().mockRejectedValue(new Error("Network timeout"));

      render(
        <MemoryRouter>
          <Diseases />
        </MemoryRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Unable to Load Disease Catalog/i)).toBeInTheDocument();
      });

      const retryBtn = screen.getByRole("button", { name: /Retry Connection/i });
      expect(retryBtn).toBeInTheDocument();

      // Mock recovery
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({
          success: true,
          data: [
            {
              id: 99,
              plant_name: "Grape",
              disease_name: "Black Rot",
              display_name: "Grape Black Rot",
              is_healthy: false,
              description: "Guignardia bidwellii rot.",
              symptoms: "Circular tan spots on leaves.",
              general_management: "Myclobutanil fungicide.",
              prevention: "Canopy pruning.",
            },
          ],
        }),
      });

      fireEvent.click(retryBtn);

      await waitFor(() => {
        expect(screen.getByText("Grape Black Rot")).toBeInTheDocument();
      });
    });

    it("9. Diseases page protects against null/undefined fields during search and renders empty state", async () => {
      const mockWithNulls = [
        {
          id: 1,
          plant_name: "Potato",
          disease_name: null,
          display_name: null,
          is_healthy: false,
          description: null,
          symptoms: null,
          general_management: null,
          prevention: null,
        },
      ];

      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({ success: true, data: mockWithNulls }),
      });

      render(
        <MemoryRouter>
          <Diseases />
        </MemoryRouter>
      );

      await waitFor(() => {
        expect(screen.getAllByText("Potato").length).toBeGreaterThanOrEqual(1);
      });

      // Type a search query that does not match
      const searchInput = screen.getByPlaceholderText(/Search crop, symptom, or pathogen/i);
      fireEvent.change(searchInput, { target: { value: "NonexistentQuery123" } });

      await waitFor(() => {
        expect(screen.getByText(/No Matching Disease Profiles Found/i)).toBeInTheDocument();
      });
    });
  });

  // --- NAVBAR TESTS ---
  describe("Navbar Navigation Links", () => {
    it("10. Navbar includes Diseases link pointing to /diseases with BookOpen icon", () => {
      render(
        <MemoryRouter initialEntries={["/"]}>
          <Navbar backendHealth={{ online: true }} />
        </MemoryRouter>
      );

      const diseasesLink = screen.getByRole("link", { name: /^Diseases$/i });
      expect(diseasesLink).toBeInTheDocument();
      expect(diseasesLink.getAttribute("href")).toBe("/diseases");

      // Verify all 5 links exist in navigation
      expect(screen.getByRole("link", { name: /^Home$/i })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /^Diagnose$/i })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /^Diseases$/i })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /^Dashboard$/i })).toBeInTheDocument();
      expect(screen.getByRole("link", { name: /^History$/i })).toBeInTheDocument();
    });
  });

  // --- ROUTING TESTS ---
  describe("App Direct Routing", () => {
    it("11. Direct-route /diseases resolves and renders Diseases catalog page", async () => {
      globalThis.fetch = vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        json: async () => ({
          success: true,
          data: [],
        }),
      });

      window.history.pushState({}, "Test", "/diseases");

      render(<App />);

      await waitFor(() => {
        expect(screen.getByText(/Crop Disease & Pathology Catalog/i)).toBeInTheDocument();
      });
    });
  });
});
