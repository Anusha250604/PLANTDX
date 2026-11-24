import React from "react";
import { ShieldAlert } from "lucide-react";

export default function Disclaimer({ customText }) {
  return (
    <div
      role="note"
      aria-label="Advisory Disclaimer"
      style={{
        display: "flex",
        alignItems: "flex-start",
        gap: "0.75rem",
        backgroundColor: "var(--emerald-50)",
        border: "1px solid var(--emerald-100)",
        borderRadius: "var(--radius-sm)",
        padding: "0.85rem 1rem",
        fontSize: "0.82rem",
        color: "var(--emerald-900)",
        lineHeight: 1.5,
      }}
    >
      <ShieldAlert size={18} color="var(--emerald-700)" style={{ flexShrink: 0, marginTop: "2px" }} />
      <div>
        <strong>Agricultural Advisory Notice: </strong>
        {customText || (
          "PlantDx is an AI-based educational and preliminary screening system. Predictions are based on trained image data and should not be treated as a definitive agricultural diagnosis. Consult a qualified agricultural professional for confirmation and treatment decisions."
        )}
      </div>
    </div>
  );
}
