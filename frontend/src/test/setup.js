import "@testing-library/jest-dom";

// Mock URL.createObjectURL and URL.revokeObjectURL in jsdom
if (typeof window !== "undefined") {
  window.URL.createObjectURL = (blob) => `blob:mock-url-${blob?.name || "test"}`;
  window.URL.revokeObjectURL = () => {};
}
