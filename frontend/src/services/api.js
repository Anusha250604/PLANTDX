/**
 * PlantDx Centralized API Service Layer
 * Interfaces with the FastAPI backend at VITE_API_BASE_URL.
 */

const envApiUrl = import.meta.env.VITE_API_BASE_URL;
export const API_BASE_URL = (
  typeof envApiUrl === "string" ? envApiUrl : "http://localhost:8000"
).replace(/\/+$/, "");

/**
 * Checks system operational and model readiness status.
 * @returns {Promise<{online: boolean, model_loaded: boolean, details: object, error?: string}>}
 */
export async function checkHealth() {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 6000);

  try {
    const response = await fetch(`${API_BASE_URL}/api/v1/health`, {
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    if (!response.ok) {
      return {
        online: false,
        model_loaded: false,
        status: `HTTP ${response.status}`,
        error: `Backend returned HTTP status ${response.status}`,
      };
    }

    const json = await response.json();
    return {
      online: true,
      model_loaded: Boolean(json.model_loaded ?? json.data?.model_loaded),
      version: json.version || "1.0.0",
      service: json.service || "PlantDx API",
      data: json.data || json,
    };
  } catch (err) {
    clearTimeout(timeoutId);
    return {
      online: false,
      model_loaded: false,
      status: "offline",
      error: err.name === "AbortError" 
        ? "Connection timed out" 
        : "Unable to reach PlantDx API server",
    };
  }
}

/**
 * Uploads a leaf photograph to FastAPI for inference and Grad-CAM generation.
 * @param {File} imageFile - Leaf image file (JPG, PNG, WEBP)
 * @param {number} [topK=3] - Number of top candidate predictions
 * @returns {Promise<object>} Prediction response payload
 */
export async function predictLeaf(imageFile, topK = 3) {
  if (!imageFile) {
    throw new Error("No image file selected for analysis.");
  }

  const formData = new FormData();
  // Provide both 'file' and 'image' field aliases accepted by FastAPI backend
  formData.append("file", imageFile);
  formData.append("image", imageFile);

  const endpoint = `${API_BASE_URL}/api/v1/predict?top_k=${encodeURIComponent(topK)}`;

  let response;
  try {
    response = await fetch(endpoint, {
      method: "POST",
      body: formData,
    });
  } catch (netErr) {
    throw new Error(
      "Unable to connect to the PlantDx server. Please make sure the backend is running at " +
      API_BASE_URL + " and try again."
    );
  }

  let result;
  try {
    result = await response.json();
  } catch (parseErr) {
    throw new Error(`Server returned non-JSON response (HTTP ${response.status}).`);
  }

  if (!response.ok || result.success === false) {
    const errorDetail = result?.error?.message 
      || result?.detail 
      || (Array.isArray(result?.error?.details) ? result.error.details.map(d => d.msg).join(", ") : null)
      || `Analysis failed with HTTP status ${response.status}`;
    throw new Error(errorDetail);
  }

  return result.data;
}

/**
 * Returns the stream URL for the prediction's Grad-CAM heatmap.
 * @param {number|string} predictionId
 * @returns {string}
 */
export function getGradcamUrl(predictionId) {
  if (!predictionId) return null;
  return `${API_BASE_URL}/api/v1/predictions/${predictionId}/gradcam`;
}

/**
 * Returns the stream URL for the uploaded original leaf image.
 * @param {number|string} predictionId
 * @returns {string}
 */
export function getOriginalImageUrl(predictionId) {
  if (!predictionId) return null;
  return `${API_BASE_URL}/api/v1/predictions/${predictionId}/image`;
}

/**
 * Normalizes relative backend URLs to full absolute URLs.
 * @param {string} relativeUrl
 * @returns {string|null}
 */
export function getFullMediaUrl(relativeUrl) {
  if (!relativeUrl) return null;
  if (relativeUrl.startsWith("http://") || relativeUrl.startsWith("https://") || relativeUrl.startsWith("blob:") || relativeUrl.startsWith("data:")) {
    return relativeUrl;
  }
  return `${API_BASE_URL}${relativeUrl.startsWith("/") ? "" : "/"}${relativeUrl}`;
}

/**
 * Retrieves details of a specific prediction by ID.
 * @param {number|string} predictionId
 */
export async function fetchPredictionDetail(predictionId) {
  const response = await fetch(`${API_BASE_URL}/api/v1/predictions/${predictionId}`);
  if (!response.ok) {
    throw new Error(`Prediction #${predictionId} could not be retrieved.`);
  }
  const result = await response.json();
  return result.data;
}

/**
 * Fetches dashboard summary statistics from FastAPI backend.
 * @returns {Promise<{
 *   total_predictions: number,
 *   healthy_count: number,
 *   diseased_count: number,
 *   low_confidence_count: number,
 *   average_confidence: number,
 *   disease_distribution: Object.<string, number>,
 *   min_confidence?: number,
 *   max_confidence?: number,
 * }>}
 */
export async function getDashboardStats() {
  const response = await fetch(`${API_BASE_URL}/api/v1/dashboard/stats`);
  if (!response.ok) {
    throw new Error(`Failed to fetch dashboard statistics (HTTP ${response.status}).`);
  }
  const result = await response.json();
  if (result.success === false) {
    throw new Error(result.error?.message || "Failed to load dashboard statistics.");
  }
  return result.data;
}

/**
 * Fetches paginated prediction history with optional status and search filters.
 * @param {Object} [options]
 * @param {number} [options.page=1]
 * @param {number} [options.pageSize=10]
 * @param {string|null} [options.status=null]
 * @param {string|null} [options.search=null]
 * @returns {Promise<{
 *   items: Array<object>,
 *   total: number,
 *   page: number,
 *   pageSize: number,
 * }>}
 */
export async function getPredictionHistory({ page = 1, pageSize = 10, status = null, search = null } = {}) {
  const params = new URLSearchParams();
  if (page) params.append("page", page);
  if (pageSize) params.append("page_size", pageSize);
  if (status && status !== "all") params.append("status", status);
  if (search && search.trim()) params.append("search", search.trim());

  const response = await fetch(`${API_BASE_URL}/api/v1/predictions?${params.toString()}`);
  if (!response.ok) {
    throw new Error(`Failed to retrieve prediction history (HTTP ${response.status}).`);
  }
  const result = await response.json();
  if (result.success === false) {
    throw new Error(result.error?.message || "Failed to load prediction history.");
  }

  const headerTotal = response.headers.get("X-Total-Count");
  const total = result.total ?? (headerTotal ? parseInt(headerTotal, 10) : (result.data ? result.data.length : 0));

  return {
    items: result.data || [],
    total,
    page: result.page || page,
    pageSize: result.page_size || pageSize,
  };
}

/**
 * Deletes a previous prediction by ID and removes associated files.
 * @param {number|string} predictionId
 * @returns {Promise<{success: boolean, message: string}>}
 */
export async function deletePrediction(predictionId) {
  if (!predictionId) {
    throw new Error("Prediction ID is required for deletion.");
  }
  const response = await fetch(`${API_BASE_URL}/api/v1/predictions/${predictionId}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    let errorDetail = `Failed to delete prediction #${predictionId} (HTTP ${response.status}).`;
    try {
      const errJson = await response.json();
      if (errJson.detail) errorDetail = errJson.detail;
    } catch (_) {}
    throw new Error(errorDetail);
  }
  return await response.json();
}

/**
 * Fetches the curated plant disease catalog from the FastAPI backend.
 * @param {Object} [options]
 * @param {number} [options.skip=0] - Pagination offset
 * @param {number} [options.limit=100] - Maximum records to retrieve
 * @returns {Promise<Array<object>>} Array of disease information records
 */
export async function fetchDiseases({ skip = 0, limit = 100 } = {}) {
  const params = new URLSearchParams();
  if (skip) params.append("skip", skip);
  if (limit && limit !== 100) params.append("limit", limit);
  const queryString = params.toString();
  const url = `${API_BASE_URL}/api/v1/diseases${queryString ? `?${queryString}` : ""}`;

  let response;
  try {
    response = await fetch(url);
  } catch (netErr) {
    throw new Error(
      "Unable to connect to the PlantDx server to load diseases catalog. Please check backend connection."
    );
  }

  if (!response.ok) {
    throw new Error(`Failed to fetch diseases catalog (HTTP ${response.status}).`);
  }

  let result;
  try {
    result = await response.json();
  } catch (parseErr) {
    throw new Error(
      `Server returned invalid JSON response for diseases catalog (HTTP ${response.status}).`
    );
  }

  if (result.success === false) {
    throw new Error(result.error?.message || "Failed to load diseases catalog.");
  }

  return Array.isArray(result.data) ? result.data : [];
}

/**
 * Backward-compatible helper for prediction request.
 */
export const requestPrediction = predictLeaf;
