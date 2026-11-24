import React from "react";
import { Link, NavLink } from "react-router-dom";
import { Sprout, Home, Stethoscope, BookOpen, LayoutDashboard, History } from "lucide-react";

export default function Navbar({ backendHealth }) {
  const isOnline = Boolean(backendHealth?.online);
  const isChecking = backendHealth === null;

  return (
    <header
      style={{
        backgroundColor: "var(--bg-surface)",
        borderBottom: "1px solid var(--border-subtle)",
        position: "sticky",
        top: 0,
        zIndex: 50,
        boxShadow: "0 1px 3px 0 rgba(0, 0, 0, 0.04)",
      }}
    >
      <div
        className="container"
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          height: "68px",
          gap: "1rem",
          flexWrap: "wrap",
        }}
      >
        {/* Brand */}
        <Link
          to="/"
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.6rem",
            textDecoration: "none",
            color: "inherit",
          }}
          aria-label="PlantDx Home"
        >
          <div
            style={{
              backgroundColor: "var(--emerald-600)",
              color: "#ffffff",
              padding: "0.45rem",
              borderRadius: "var(--radius-sm)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            <Sprout size={22} />
          </div>
          <div>
            <div
              style={{
                fontFamily: "var(--font-heading)",
                fontWeight: 800,
                fontSize: "1.25rem",
                lineHeight: 1.1,
                color: "var(--emerald-900)",
                display: "flex",
                alignItems: "center",
                gap: "0.25rem",
              }}
            >
              <span>PlantDx</span>
            </div>
            <div
              style={{
                fontSize: "0.72rem",
                color: "var(--text-muted)",
                fontWeight: 500,
                lineHeight: 1.1,
              }}
            >
              Explainable Foliar Diagnosis
            </div>
          </div>
        </Link>

        {/* Navigation Links */}
        <nav
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.35rem",
            flexWrap: "wrap",
          }}
          aria-label="Main Navigation"
        >
          <NavLink
            to="/"
            end
            style={({ isActive }) => ({
              display: "flex",
              alignItems: "center",
              gap: "0.35rem",
              padding: "0.45rem 0.75rem",
              borderRadius: "var(--radius-sm)",
              fontSize: "0.9rem",
              fontWeight: 600,
              textDecoration: "none",
              color: isActive ? "var(--emerald-800)" : "var(--text-secondary)",
              backgroundColor: isActive ? "var(--emerald-50)" : "transparent",
              border: isActive ? "1px solid var(--emerald-100)" : "1px solid transparent",
              transition: "var(--transition)",
            })}
          >
            <Home size={16} />
            <span>Home</span>
          </NavLink>

          <NavLink
            to="/diagnose"
            style={({ isActive }) => ({
              display: "flex",
              alignItems: "center",
              gap: "0.35rem",
              padding: "0.45rem 0.75rem",
              borderRadius: "var(--radius-sm)",
              fontSize: "0.9rem",
              fontWeight: 600,
              textDecoration: "none",
              color: isActive ? "var(--emerald-800)" : "var(--text-secondary)",
              backgroundColor: isActive ? "var(--emerald-50)" : "transparent",
              border: isActive ? "1px solid var(--emerald-100)" : "1px solid transparent",
              transition: "var(--transition)",
            })}
          >
            <Stethoscope size={16} />
            <span>Diagnose</span>
          </NavLink>

          <NavLink
            to="/diseases"
            style={({ isActive }) => ({
              display: "flex",
              alignItems: "center",
              gap: "0.35rem",
              padding: "0.45rem 0.75rem",
              borderRadius: "var(--radius-sm)",
              fontSize: "0.9rem",
              fontWeight: 600,
              textDecoration: "none",
              color: isActive ? "var(--emerald-800)" : "var(--text-secondary)",
              backgroundColor: isActive ? "var(--emerald-50)" : "transparent",
              border: isActive ? "1px solid var(--emerald-100)" : "1px solid transparent",
              transition: "var(--transition)",
            })}
          >
            <BookOpen size={16} />
            <span>Diseases</span>
          </NavLink>

          <NavLink
            to="/dashboard"
            style={({ isActive }) => ({
              display: "flex",
              alignItems: "center",
              gap: "0.35rem",
              padding: "0.45rem 0.75rem",
              borderRadius: "var(--radius-sm)",
              fontSize: "0.9rem",
              fontWeight: 600,
              textDecoration: "none",
              color: isActive ? "var(--emerald-800)" : "var(--text-secondary)",
              backgroundColor: isActive ? "var(--emerald-50)" : "transparent",
              border: isActive ? "1px solid var(--emerald-100)" : "1px solid transparent",
              transition: "var(--transition)",
            })}
          >
            <LayoutDashboard size={16} />
            <span>Dashboard</span>
          </NavLink>

          <NavLink
            to="/history"
            style={({ isActive }) => ({
              display: "flex",
              alignItems: "center",
              gap: "0.35rem",
              padding: "0.45rem 0.75rem",
              borderRadius: "var(--radius-sm)",
              fontSize: "0.9rem",
              fontWeight: 600,
              textDecoration: "none",
              color: isActive ? "var(--emerald-800)" : "var(--text-secondary)",
              backgroundColor: isActive ? "var(--emerald-50)" : "transparent",
              border: isActive ? "1px solid var(--emerald-100)" : "1px solid transparent",
              transition: "var(--transition)",
            })}
          >
            <History size={16} />
            <span>History</span>
          </NavLink>
        </nav>

        {/* Backend Status Indicator */}
        <div style={{ display: "flex", alignItems: "center" }}>
          {isChecking ? (
            <div
              className="badge badge-neutral"
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.4rem",
                fontSize: "0.8rem",
                padding: "0.3rem 0.75rem",
              }}
              title="Checking connection to PlantDx backend..."
            >
              <span
                style={{
                  display: "inline-block",
                  width: "8px",
                  height: "8px",
                  borderRadius: "50%",
                  backgroundColor: "#94a3b8",
                }}
              />
              <span>Connecting...</span>
            </div>
          ) : isOnline ? (
            <div
              className="badge badge-healthy"
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.4rem",
                fontSize: "0.8rem",
                padding: "0.3rem 0.75rem",
              }}
              title="FastAPI backend is online and model is loaded"
            >
              <span
                style={{
                  display: "inline-block",
                  width: "8px",
                  height: "8px",
                  borderRadius: "50%",
                  backgroundColor: "var(--emerald-600)",
                }}
              />
              <span>● Backend Online</span>
            </div>
          ) : (
            <div
              className="badge badge-warning"
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.4rem",
                fontSize: "0.8rem",
                padding: "0.3rem 0.75rem",
              }}
              title={`Cannot reach backend server: ${backendHealth?.error || "Offline"}`}
            >
              <span
                style={{
                  display: "inline-block",
                  width: "8px",
                  height: "8px",
                  borderRadius: "50%",
                  backgroundColor: "var(--status-warning)",
                }}
              />
              <span>● Backend Offline</span>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
