import React from "react";

export default function DashboardStatCard({
  title,
  value,
  subtitle,
  icon: Icon,
  badgeText,
  badgeType = "neutral", // "healthy" | "diseased" | "warning" | "neutral"
  accentColor = "var(--emerald-600)",
  iconBg = "var(--emerald-50)",
}) {
  return (
    <div
      className="card"
      style={{
        padding: "1.25rem",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        gap: "0.75rem",
        position: "relative",
        borderTop: `3px solid ${accentColor}`,
        minHeight: "130px",
      }}
      role="region"
      aria-label={`${title} statistic`}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.5rem" }}>
        <span
          style={{
            fontSize: "0.85rem",
            fontWeight: 600,
            color: "var(--text-secondary)",
            textTransform: "uppercase",
            letterSpacing: "0.03em",
          }}
        >
          {title}
        </span>
        {Icon && (
          <div
            style={{
              padding: "0.45rem",
              borderRadius: "var(--radius-sm)",
              backgroundColor: iconBg,
              color: accentColor,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
            }}
            aria-hidden="true"
          >
            <Icon size={20} />
          </div>
        )}
      </div>

      <div style={{ display: "flex", alignItems: "baseline", gap: "0.75rem", flexWrap: "wrap" }}>
        <span
          style={{
            fontFamily: "var(--font-heading)",
            fontSize: "1.85rem",
            fontWeight: 800,
            color: "var(--text-primary)",
            lineHeight: 1,
          }}
        >
          {value}
        </span>
        {badgeText && (
          <span className={`badge badge-${badgeType}`} style={{ fontSize: "0.75rem" }}>
            {badgeText}
          </span>
        )}
      </div>

      {subtitle && (
        <div
          style={{
            fontSize: "0.78rem",
            color: "var(--text-muted)",
            lineHeight: 1.3,
          }}
        >
          {subtitle}
        </div>
      )}
    </div>
  );
}
