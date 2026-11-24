import React, { useState, useEffect, lazy, Suspense } from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import Navbar from "./components/Navbar";
import Footer from "./components/Footer";
import Home from "./pages/Home";
import Diagnose from "./pages/Diagnose";
import LoadingState from "./components/LoadingState";
import { checkHealth } from "./services/api";

const Dashboard = lazy(() => import("./pages/Dashboard"));
const History = lazy(() => import("./pages/History"));
const Diseases = lazy(() => import("./pages/Diseases"));
const PredictionDetail = lazy(() => import("./pages/PredictionDetail"));
const NotFound = lazy(() => import("./pages/NotFound"));

export default function App() {
  const [backendHealth, setBackendHealth] = useState(null);

  useEffect(() => {
    let isMounted = true;

    async function verifyHealth() {
      try {
        const health = await checkHealth();
        if (isMounted) {
          setBackendHealth(health);
        }
      } catch (err) {
        if (isMounted) {
          setBackendHealth({ online: false, model_loaded: false, error: err.message });
        }
      }
    }

    verifyHealth();
    // Poll health status every 15 seconds
    const intervalId = setInterval(verifyHealth, 15000);

    return () => {
      isMounted = false;
      clearInterval(intervalId);
    };
  }, []);

  return (
    <BrowserRouter>
      <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
        {/* Navigation Bar */}
        <Navbar backendHealth={backendHealth} />

        {/* Main Routed Content */}
        <main className="container" style={{ flex: 1, width: "100%" }}>
          <Suspense fallback={<LoadingState message="Loading page..." />}>
            <Routes>
              <Route path="/" element={<Home backendHealth={backendHealth} />} />
              <Route path="/diagnose" element={<Diagnose backendHealth={backendHealth} />} />
              <Route path="/diseases" element={<Diseases />} />
              <Route path="/dashboard" element={<Dashboard backendHealth={backendHealth} />} />
              <Route path="/history" element={<History backendHealth={backendHealth} />} />
              <Route path="/predictions/:id" element={<PredictionDetail />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Suspense>
        </main>

        {/* Footer */}
        <Footer />
      </div>
    </BrowserRouter>
  );
}
