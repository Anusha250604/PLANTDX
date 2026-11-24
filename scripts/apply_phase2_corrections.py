# -*- coding: utf-8 -*-
"""
Update build_corrected_readme.py with all Phase 2 corrections:
1. Replace <repository-url> with https://github.com/Anusha250604/PLANTDX.git
2. Clean all markdown escape characters and angle brackets that interfere with GitHub rendering
3. Refine production claims to research/educational decision-support platform
4. Update frontend page references (adding NotFound.jsx)
5. Refine diagnostic workflow description in screenshots
"""

from pathlib import Path

path = Path("scripts/build_corrected_readme.py")
content = path.read_text(encoding="utf-8")

replacements = [
    # 1. Repository URL
    ("git clone <repository-url>", "git clone https://github.com/Anusha250604/PLANTDX.git\ncd PLANTDX"),
    
    # 2. Angle brackets and markdown escapes interfering with GitHub rendering
    ("frequently report >95% accuracy", "frequently report exceeding 95% accuracy"),
    ("layer `top_conv` ($7\\times7\\times1280$), dynamically upsampled to $224\\times224$", "layer `top_conv` (7 × 7 × 1280), dynamically upsampled to 224 × 224"),
    ("flags low-confidence predictions (< 50%) with a triage warning.", "flags low-confidence predictions (under 50%) with a triage warning."),
    ("format restrictions (JPEG, PNG, WEBP < 10MB)", "format restrictions (JPEG, PNG, WEBP under 10 MB)"),
    ("(RGB normalized to $[-1, 1]$)", "(RGB normalized to [-1, 1])"),
    ("learning rate $\\eta = 10^{-3}$", "learning rate 10⁻³ (1e-3)"),
    ("reduced learning rate $\\eta = 10^{-5}$", "reduced learning rate 10⁻⁵ (1e-5)"),
    ("* $Z = U \\times V = 7 \\times 7 = 49$", "* Z = U × V = 7 × 7 = 49"),
    ("* $\\alpha_k^c$ captures", "* alpha_k^c captures"),
    ("extracts exact gradients $\\frac{\\partial y^c}{\\partial A}$.", "extracts exact gradients ∂y^c / ∂A."),
    ("calculates importance weights $\\alpha_k^c$.", "calculates importance weights alpha_k^c."),
    ("normalized to $[0.0, 1.0]$.", "normalized to [0.0, 1.0]."),
    ("resized to $224 \\times 224$", "resized to 224 × 224"),
    ("   $$\\text{Overlay} = 0.45 \\times \\text{Heatmap} + 0.55 \\times \\text{Original}$$", "   `Overlay = 0.45 * Heatmap + 0.55 * Original` (blended at 45% heatmap opacity)"),
    ("coarse $7 \\times 7$ grid", "coarse 7 × 7 grid"),
    ("confuse fixed $224 \\times 224$ feature", "confuse fixed 224 × 224 feature"),
    ("resolution ($2560 \\times 1680$)", "resolution (2560 × 1680)"),
    ("at $2560 \\times 1680$ resolution", "at 2560 × 1680 resolution"),
    ("$38 \\times 38$ normalized confusion matrix", "38 × 38 normalized confusion matrix"),
    ("spatial grid of $7 \\times 7$ cells", "spatial grid of 7 × 7 cells"),

    # 3. Production claims refined to educational/research decision-support platform
    ("production-style modular architecture", "modular research and educational decision-support architecture"),
    ("serving production assets", "serving compiled frontend distribution assets"),
    ("The primary production model artifact", "The primary trained model artifact"),
    ("# Required production weights (~28.36 MB)", "# Trained model weights (~28.36 MB)"),
    ("Multi-container production deployment", "Multi-container reference deployment"),
    ("# Production model artifacts, class maps, metadata", "# Trained model artifacts, class maps, metadata"),
    ("Production weights (`efficientnet_b0.keras`)", "Trained model weights (`efficientnet_b0.keras`)"),
    ("# 4. Verify Frontend Production Build (Zero errors)", "# 4. Verify Frontend Distribution Build (Zero errors)"),
    ("| **Active Frontend Production Build**| `npm.cmd run build` | 1 | 1 | Vite v8.3.2 production compilation", "| **Active Frontend Distribution Build**| `npm.cmd run build` | 1 | 1 | Vite v8.3.2 client compilation"),

    # 4. Frontend pages inventory
    ("  - Pages: Home, Diagnose, Dashboard, History, Diseases, Prediction Detail", "  - Pages: Home, Diagnose, Dashboard, History, Diseases, Prediction, PredictionDetail, NotFound"),
    ("├── pages/                   # Home.jsx, Diagnose.jsx, Dashboard.jsx, History.jsx, Diseases.jsx, Prediction.jsx, PredictionDetail.jsx", "├── pages/                   # Home.jsx, Diagnose.jsx, Dashboard.jsx, History.jsx, Diseases.jsx, Prediction.jsx, PredictionDetail.jsx, NotFound.jsx"),
    ("`Home.jsx`, `Diagnose.jsx`, `Dashboard.jsx`, `History.jsx`, `Diseases.jsx`, `Prediction.jsx`, `PredictionDetail.jsx`", "`Home.jsx`, `Diagnose.jsx`, `Dashboard.jsx`, `History.jsx`, `Diseases.jsx`, `Prediction.jsx`, `PredictionDetail.jsx`, `NotFound.jsx`"),

    # 5. Home statistics caption (aligning with diagnostic workflow)
    ("### 2. Home Page Statistics & 4-Step Process", "### 2. Home Page Statistics & Diagnostic Workflow Overview"),
    ("the 4-step diagnostic workflow, and core technology stack badges.", "the diagnostic workflow overview, and core technology stack badges."),
]

applied = 0
for target, repl in replacements:
    if target in content:
        content = content.replace(target, repl)
        applied += 1
    else:
        print(f"WARNING: Target not found: '{target}'")

path.write_text(content, encoding="utf-8")
print(f"Applied {applied}/{len(replacements)} replacements in {path}")

