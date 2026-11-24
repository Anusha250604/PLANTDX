"""
PlantDx Architecture and Workflow Diagram Generator
Generates publication-quality 300 DPI PNG diagrams:
1. docs/images/plantdx_system_architecture.png
2. docs/images/plantdx_prediction_workflow.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path


def create_system_architecture_diagram(output_path: Path):
    fig, ax = plt.subplots(figsize=(16, 11), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 11)
    ax.axis("off")

    # Title & Subtitle Banner
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")

    title_box = patches.FancyBboxPatch(
        (0.5, 10.1), 15.0, 0.75,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor="#1e293b", edgecolor="#0f172a", linewidth=1.5
    )
    ax.add_patch(title_box)
    ax.text(8.0, 10.55, "PLANTDX — SYSTEM ARCHITECTURE", ha="center", va="center",
            fontsize=15, fontweight="bold", color="#ffffff", fontfamily="sans-serif")
    ax.text(8.0, 10.25, "Decoupled 4-Tier Production Architecture for Explainable Foliar Pathology Diagnosis",
            ha="center", va="center", fontsize=9.5, color="#94a3b8", fontfamily="sans-serif")

    # Tier 1: Client Tier (React 19 + Vite 8.3)
    c_box = patches.FancyBboxPatch(
        (0.6, 6.8), 4.4, 3.0,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor="#f0fdf4", edgecolor="#16a34a", linewidth=1.8
    )
    ax.add_patch(c_box)
    ax.text(2.8, 9.55, "CLIENT TIER", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#15803d")
    ax.text(2.8, 9.3, "React 19.2 + Vite 8.3 Single-Page App", ha="center", va="center",
            fontsize=8.5, color="#166534")

    # Client Sub-boxes
    pages = [
        ("Home View (/)", "ProjectStats, HowItWorks, Hero"),
        ("Diagnose View (/diagnose)", "Drag-and-Drop Image Uploader"),
        ("Diagnosis Result Panel", "ConfidenceBar, Top-3, Disease Guidance"),
        ("Grad-CAM Viewer", "Side-by-Side & Split Slider Modes"),
        ("Analytics & History", "Telemetry Dashboard & Prediction Archive")
    ]
    for idx, (p_title, p_desc) in enumerate(pages):
        py = 8.85 - idx * 0.46
        p_patch = patches.FancyBboxPatch(
            (0.8, py - 0.16), 4.0, 0.40,
            boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor="#ffffff", edgecolor="#86efac", linewidth=1.0
        )
        ax.add_patch(p_patch)
        ax.text(0.95, py + 0.04, p_title, ha="left", va="center",
                fontsize=8.0, fontweight="bold", color="#14532d")
        ax.text(0.95, py - 0.09, p_desc, ha="left", va="center",
                fontsize=7.0, color="#4b5563")

    # Tier 2: FastAPI Gateway Tier
    g_box = patches.FancyBboxPatch(
        (5.8, 4.8), 4.4, 5.0,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor="#eff6ff", edgecolor="#2563eb", linewidth=1.8
    )
    ax.add_patch(g_box)
    ax.text(8.0, 9.55, "GATEWAY TIER", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#1d4ed8")
    ax.text(8.0, 9.3, "FastAPI 0.110.0 + Uvicorn ASGI Server", ha="center", va="center",
            fontsize=8.5, color="#1e40af")

    services = [
        ("Security Middleware", "CORS, CSP, X-Frame, Nosniff, Request Timing"),
        ("Image Validation Guard", "MIME Whitelist, Deep PIL byte verification"),
        ("POST /api/v1/predict", "Core diagnostic prediction endpoint"),
        ("GET /api/v1/predictions", "Paginated history query & detail (/id)"),
        ("GET /api/v1/dashboard/stats", "Aggregate telemetry & distribution metrics"),
        ("GET /api/v1/diseases", "Complete agronomic disease knowledgebase"),
        ("PredictionService", "Coordinates validation, inference & metadata"),
        ("ModelService (Singleton)", "Manages model weights & class index map"),
        ("GradCAMService", "Gradient backprop & JET colormap blending")
    ]
    for idx, (s_title, s_desc) in enumerate(services):
        sy = 8.85 - idx * 0.46
        s_patch = patches.FancyBboxPatch(
            (6.0, sy - 0.16), 4.0, 0.40,
            boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor="#ffffff", edgecolor="#93c5fd", linewidth=1.0
        )
        ax.add_patch(s_patch)
        ax.text(6.15, sy + 0.04, s_title, ha="left", va="center",
                fontsize=8.0, fontweight="bold", color="#1e3a8a")
        ax.text(6.15, sy - 0.09, s_desc, ha="left", va="center",
                fontsize=7.0, color="#4b5563")

    # Tier 3: ML & Explainable AI Tier
    m_box = patches.FancyBboxPatch(
        (11.0, 5.0), 4.4, 4.8,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor="#fefce8", edgecolor="#ca8a04", linewidth=1.8
    )
    ax.add_patch(m_box)
    ax.text(13.2, 9.55, "ML & EXPLAINABILITY (XAI) TIER", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#a16207")
    ax.text(13.2, 9.3, "TensorFlow 2.19.0 / Keras 3.0 Transfer Learning", ha="center", va="center",
            fontsize=8.5, color="#854d0e")

    ml_components = [
        ("Preprocessing Pipeline", "Resize to 224x224 RGB, EfficientNet norm"),
        ("Frozen Backbone (2.71M Params)", "EfficientNet-B0 (7 MBConv blocks)"),
        ("Penultimate Layer: 'top_conv'", "Spatial feature map: (None, 7, 7, 1280)"),
        ("Trainable Head (1.39M Params)", "GlobalAveragePooling2D + Dropout(0.3)"),
        ("38-Class Softmax Output", "Dense(38) probabilities distribution"),
        ("Grad-CAM Engine", "Alpha-weighted pooling of top_conv gradients"),
        ("Visual Overlay Generator", "Bilinear 224x224 upsampling + JET colormap"),
        ("Model Artifacts (28.36 MB)", "efficientnet_b0.keras + class_names.json")
    ]
    for idx, (m_title, m_desc) in enumerate(ml_components):
        my = 8.85 - idx * 0.49
        m_patch = patches.FancyBboxPatch(
            (11.2, my - 0.17), 4.0, 0.42,
            boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor="#ffffff", edgecolor="#fde047", linewidth=1.0
        )
        ax.add_patch(m_patch)
        ax.text(11.35, my + 0.04, m_title, ha="left", va="center",
                fontsize=8.0, fontweight="bold", color="#713f12")
        ax.text(11.35, my - 0.09, m_desc, ha="left", va="center",
                fontsize=7.0, color="#4b5563")

    # Tier 4: Persistence Tier (SQLAlchemy + SQLite)
    d_box = patches.FancyBboxPatch(
        (0.6, 0.8), 14.8, 3.4,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor="#f8fafc", edgecolor="#475569", linewidth=1.8
    )
    ax.add_patch(d_box)
    ax.text(8.0, 3.9, "PERSISTENCE TIER — SQLAlchemy 2.0 ORM & Relational SQLite", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#334155")
    ax.text(8.0, 3.65, "Canonical Database: plant_disease.db (Canonical Root Database)",
            ha="center", va="center", fontsize=8.5, color="#64748b")

    db_tables = [
        ("predictions Table",
         "Stores core prediction records: UUID, image_path, predicted_class, crop, disease, confidence, is_healthy, execution_time_ms, created_at timestamp.",
         2.5),
        ("prediction_details Table",
         "Maintains Top-K candidates: foreign key to prediction_id, candidate class_name, rank index (1..3), individual probability confidence score.",
         7.5),
        ("disease_information Table",
         "Pre-seeded agronomic catalog: class_name, crop, pathogen name/type, characteristic visual symptoms, chemical fungicides, organic cultural remedies, prevention.",
         12.5)
    ]
    for title, desc, cx in db_tables:
        t_patch = patches.FancyBboxPatch(
            (cx - 2.15, 1.2), 4.3, 2.1,
            boxstyle="round,pad=0.06,rounding_size=0.08",
            facecolor="#ffffff", edgecolor="#94a3b8", linewidth=1.2
        )
        ax.add_patch(t_patch)
        ax.text(cx, 3.0, title, ha="center", va="center",
                fontsize=9.0, fontweight="bold", color="#1e293b")
        # Split desc into multiple lines
        words = desc.split()
        lines = []
        cur_line = []
        for w in words:
            cur_line.append(w)
            if len(" ".join(cur_line)) > 32:
                lines.append(" ".join(cur_line))
                cur_line = []
        if cur_line:
            lines.append(" ".join(cur_line))
        for l_idx, l_text in enumerate(lines[:5]):
            ax.text(cx, 2.65 - l_idx * 0.28, l_text, ha="center", va="center",
                    fontsize=7.2, color="#475569")

    # Connector Arrows
    arrow_props = dict(arrowstyle="-|>", color="#2563eb", lw=2.0, mutation_scale=15)
    ax.annotate("", xy=(5.8, 8.0), xytext=(5.0, 8.0), arrowprops=arrow_props)
    ax.text(5.4, 8.2, "HTTP REST", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1d4ed8")

    arrow_props_rev = dict(arrowstyle="-|>", color="#16a34a", lw=2.0, mutation_scale=15)
    ax.annotate("", xy=(5.0, 7.5), xytext=(5.8, 7.5), arrowprops=arrow_props_rev)
    ax.text(5.4, 7.25, "JSON Data", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#15803d")

    arrow_props_ml = dict(arrowstyle="-|>", color="#ca8a04", lw=2.0, mutation_scale=15)
    ax.annotate("", xy=(11.0, 7.8), xytext=(10.2, 7.8), arrowprops=arrow_props_ml)
    ax.text(10.6, 8.0, "Tensor Input", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#a16207")

    arrow_props_ml_rev = dict(arrowstyle="-|>", color="#2563eb", lw=2.0, mutation_scale=15)
    ax.annotate("", xy=(10.2, 7.0), xytext=(11.0, 7.0), arrowprops=arrow_props_ml_rev)
    ax.text(10.6, 6.75, "Probabilities", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#1d4ed8")

    arrow_props_db = dict(arrowstyle="-|>", color="#475569", lw=2.0, mutation_scale=15)
    ax.annotate("", xy=(8.0, 4.2), xytext=(8.0, 4.8), arrowprops=arrow_props_db)
    ax.text(8.3, 4.5, "SQLAlchemy ORM", ha="left", va="center", fontsize=7.5, fontweight="bold", color="#334155")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"Saved system architecture diagram to: {output_path}")


def create_prediction_workflow_diagram(output_path: Path):
    fig, ax = plt.subplots(figsize=(16, 9.5), dpi=300)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.5)
    ax.axis("off")

    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")

    # Title Banner
    title_box = patches.FancyBboxPatch(
        (0.5, 8.6), 15.0, 0.75,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        facecolor="#0f172a", edgecolor="#020617", linewidth=1.5
    )
    ax.add_patch(title_box)
    ax.text(8.0, 9.05, "PLANTDX — END-TO-END PREDICTION DATA-FLOW", ha="center", va="center",
            fontsize=15, fontweight="bold", color="#ffffff", fontfamily="sans-serif")
    ax.text(8.0, 8.75, "Chronological Step-by-Step Foliar Inference, Explainability (Grad-CAM), and Diagnostic Lifecycle",
            ha="center", va="center", fontsize=9.5, color="#94a3b8", fontfamily="sans-serif")

    steps = [
        (1, "1. Foliar Upload", "User drops leaf photo\n(.jpg, .png, .webp)\nin React UI.", "#16a34a", 1.8, 7.0),
        (2, "2. Client Validation", "Validates file < 10MB\nand mime-type before\nsubmitting form.", "#16a34a", 4.9, 7.0),
        (3, "3. API Ingestion", "FastAPI /predict receives\npayload; deep PIL byte\nvalidation & UUID.", "#2563eb", 8.0, 7.0),
        (4, "4. Preprocessing", "Resizes to 224x224 RGB;\napplies EfficientNet\nnormalization.", "#ca8a04", 11.1, 7.0),
        (5, "5. Model Inference", "EfficientNet-B0 forward\npass across 7 MBConv\nblocks + Dense head.", "#ca8a04", 14.2, 7.0),
        (6, "6. Candidate Scoring", "Softmax vector computed;\nextracts top class & top-3\nalternative candidates.", "#ca8a04", 14.2, 3.4),
        (7, "7. Grad-CAM XAI", "Gradients pooled from\npenultimate 'top_conv'\nlayer -> 224x224 heatmap.", "#ea580c", 11.1, 3.4),
        (8, "8. Colormap Blend", "OpenCV JET colormap\nblended at 45% alpha\nonto original leaf image.", "#ea580c", 8.0, 3.4),
        (9, "9. DB Persistence", "Saves UUID, diagnosis,\nconfidence & top-3 into\nSQLite plant_disease.db.", "#475569", 4.9, 3.4),
        (10, "10. UI Presentation", "Renders diagnosis card,\ninteractive split slider\n& agronomic guidance.", "#16a34a", 1.8, 3.4)
    ]

    for num, title, desc, col, x, y in steps:
        box = patches.FancyBboxPatch(
            (x - 1.35, y - 1.1), 2.7, 2.2,
            boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor="#ffffff", edgecolor=col, linewidth=2.0
        )
        ax.add_patch(box)

        # Header badge
        badge = patches.FancyBboxPatch(
            (x - 1.35, y + 0.65), 2.7, 0.45,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor=col, edgecolor=col, linewidth=1.0
        )
        ax.add_patch(badge)
        ax.text(x, y + 0.88, title, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#ffffff")

        # Step description text
        lines = desc.split("\n")
        for l_idx, l_text in enumerate(lines):
            ax.text(x, y + 0.25 - l_idx * 0.28, l_text, ha="center", va="center",
                    fontsize=7.8, color="#1e293b")

    # Connectors between steps
    arrow_style = dict(arrowstyle="-|>", lw=2.2, mutation_scale=16)

    # 1 -> 2
    ax.annotate("", xy=(3.55, 7.0), xytext=(3.15, 7.0), arrowprops=dict(**arrow_style, color="#16a34a"))
    # 2 -> 3
    ax.annotate("", xy=(6.65, 7.0), xytext=(6.25, 7.0), arrowprops=dict(**arrow_style, color="#2563eb"))
    # 3 -> 4
    ax.annotate("", xy=(9.75, 7.0), xytext=(9.35, 7.0), arrowprops=dict(**arrow_style, color="#ca8a04"))
    # 4 -> 5
    ax.annotate("", xy=(12.85, 7.0), xytext=(12.45, 7.0), arrowprops=dict(**arrow_style, color="#ca8a04"))
    # 5 -> 6 (Downwards)
    ax.annotate("", xy=(14.2, 4.5), xytext=(14.2, 5.9), arrowprops=dict(**arrow_style, color="#ca8a04"))
    # 6 -> 7
    ax.annotate("", xy=(12.45, 3.4), xytext=(12.85, 3.4), arrowprops=dict(**arrow_style, color="#ea580c"))
    # 7 -> 8
    ax.annotate("", xy=(9.35, 3.4), xytext=(9.75, 3.4), arrowprops=dict(**arrow_style, color="#ea580c"))
    # 8 -> 9
    ax.annotate("", xy=(6.25, 3.4), xytext=(6.65, 3.4), arrowprops=dict(**arrow_style, color="#475569"))
    # 9 -> 10
    ax.annotate("", xy=(3.15, 3.4), xytext=(3.55, 3.4), arrowprops=dict(**arrow_style, color="#16a34a"))

    # Summary legend bar at bottom
    leg_box = patches.FancyBboxPatch(
        (0.5, 0.4), 15.0, 0.7,
        boxstyle="round,pad=0.06,rounding_size=0.1",
        facecolor="#e2e8f0", edgecolor="#cbd5e1", linewidth=1.0
    )
    ax.add_patch(leg_box)
    ax.text(8.0, 0.75, "Protocol Legend:   ■ Green = Client / UI Actions   |   ■ Blue = API Validation   |   ■ Gold = Deep Learning Inference   |   ■ Orange = Explainable AI (Grad-CAM)   |   ■ Slate = Persistence",
            ha="center", va="center", fontsize=8.2, fontweight="semibold", color="#334155")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()
    print(f"Saved prediction workflow diagram to: {output_path}")


if __name__ == "__main__":
    out_dir = Path("docs/images")
    create_system_architecture_diagram(out_dir / "plantdx_system_architecture.png")
    create_prediction_workflow_diagram(out_dir / "plantdx_prediction_workflow.png")

