# -*- coding: utf-8 -*-
"""
PlantDx — Complete Final README Verification Script
Checks all 28 sections, markdown syntax, relative links, image files,
author credits, metric reconciliation, control characters, tables,
and audit requirements.
"""

import os
import re
import sys
from pathlib import Path

def main():
    readme_path = Path("README.md")
    if not readme_path.exists():
        print("ERROR: README.md does not exist!")
        sys.exit(1)

    text = readme_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    print(f"Loaded README.md: {len(text)} bytes, {len(lines)} lines")

    issues = []

    # 1. Non-breaking spaces and control characters
    nbsp_count = text.count("\u00a0")
    if nbsp_count > 0:
        issues.append(f"Found {nbsp_count} non-breaking spaces (\\u00a0)")
    else:
        print("[PASS] 0 non-breaking spaces found.")

    for ch, name in [('\a', 'BELL'), ('\b', 'BACKSPACE'), ('\f', 'FORMFEED'), ('\v', 'VERTICAL_TAB')]:
        cnt = text.count(ch)
        if cnt > 0:
            issues.append(f"Found {cnt} control characters of type {name}!")
        else:
            print(f"[PASS] 0 {name} control characters found.")

    # 2. Markdown fence balance
    fences = [line for line in lines if line.strip().startswith("```")]
    if len(fences) % 2 != 0:
        issues.append(f"Unbalanced code fences: found {len(fences)} ``` occurrences")
    else:
        print(f"[PASS] Code fences balanced: {len(fences)} occurrences ({len(fences)//2} blocks)")

    # 3. Check all 28 numbered sections
    expected_sections = [
        "01. Project Title and Badges",
        "02. Project Overview",
        "03. Problem Statement",
        "04. Project Objectives",
        "05. Key Features",
        "06. System Architecture",
        "07. Application Diagnostic Workflow",
        "08. Technology Stack",
        "09. Dataset Details",
        "10. Deep Learning Model — EfficientNet-B0",
        "11. Explainable AI — Grad-CAM",
        "12. Model Comparison",
        "13. External Dataset Evaluation — PlantDoc",
        "14. Model Artifact Placement Strategy",
        "15. Model Reproducibility",
        "16. Installation Prerequisites",
        "17. Local Installation and Execution",
        "18. Docker Deployment",
        "19. REST API Documentation",
        "20. Repository Structure",
        "21. Application Screenshots",
        "22. Experimental Results and Visualizations",
        "23. Security Measures",
        "24. Automated Testing",
        "25. Limitations",
        "26. Future Enhancements",
        "27. Academic Attribution",
        "28. License",
    ]

    found_sections = []
    for exp in expected_sections:
        pattern = rf"^##\s+{re.escape(exp)}"
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            found_sections.append(exp)
        else:
            issues.append(f"Missing section: '## {exp}'")

    print(f"[PASS] Sections verified: {len(found_sections)} / {len(expected_sections)} present.")

    # 4. Check relative links and images
    link_pattern = r'\[([^\]]+)\]\(([^)]+)\)'
    links = re.findall(link_pattern, text)
    checked_links = 0
    checked_images = 0

    for link_text, target in links:
        target_clean = target.strip()
        if target_clean.startswith("http://") or target_clean.startswith("https://") or target_clean.startswith("#") or target_clean.startswith("mailto:"):
            continue
        target_path = target_clean.split("#")[0]
        if not target_path:
            continue
        p = Path(target_path)
        if not p.exists():
            issues.append(f"Broken relative link: [{link_text}]({target}) -> {p} not found")
        else:
            checked_links += 1

    img_pattern = r'!\[([^\]]*)\]\(([^)]+)\)'
    imgs = re.findall(img_pattern, text)
    for alt_text, target in imgs:
        target_clean = target.strip()
        if target_clean.startswith("http://") or target_clean.startswith("https://"):
            continue
        p = Path(target_clean.split("#")[0])
        if not p.exists():
            issues.append(f"Broken image reference: ![{alt_text}]({target}) -> {p} not found")
        else:
            checked_images += 1

    print(f"[PASS] Verified {checked_links} local file links and {checked_images} local image embeds (all resolve).")

    # 5. Check all 10 screenshots specifically
    screenshot_files = [
        "01_home_hero.png",
        "02_home_stats_and_workflow.png",
        "03_diagnose_upload_interface.png",
        "04_prediction_result_workbench.png",
        "05_gradcam_slider_view.png",
        "06_gradcam_side_by_side.png",
        "07_disease_agronomic_guidance.png",
        "08_analytics_dashboard.png",
        "09_prediction_history_archive.png",
        "10_prediction_detail_apple_rust.png"
    ]
    for sc in screenshot_files:
        sc_path = Path("docs/images/screenshots") / sc
        if not sc_path.exists():
            issues.append(f"Screenshot file missing on disk: {sc_path}")
        if f"docs/images/screenshots/{sc}" not in text:
            issues.append(f"Screenshot not referenced in README: docs/images/screenshots/{sc}")

    print(f"[PASS] All {len(screenshot_files)} screenshots exist on disk and are referenced in README.")

    # 6. Check Architecture and Workflow diagram files
    diagram_files = [
        "docs/images/plantdx_system_architecture.png",
        "docs/images/plantdx_prediction_workflow.png"
    ]
    for df in diagram_files:
        df_path = Path(df)
        if not df_path.exists():
            issues.append(f"Diagram file missing on disk: {df_path}")
        if df not in text:
            issues.append(f"Diagram not referenced in README: {df}")

    print(f"[PASS] All {len(diagram_files)} architecture diagrams exist on disk and are referenced in README.")

    # 7. Check table formatting
    table_blocks = []
    current_table = []
    for i, line in enumerate(lines, 1):
        if '|' in line and line.strip().startswith('|') and line.strip().endswith('|'):
            current_table.append((i, line))
        else:
            if current_table:
                table_blocks.append(current_table)
                current_table = []
    if current_table:
        table_blocks.append(current_table)

    for idx, tbl in enumerate(table_blocks, 1):
        col_counts = [len(l[1].split('|')) - 2 for l in tbl]
        if len(set(col_counts)) != 1:
            issues.append(f"Table {idx} starting at line {tbl[0][0]} has mismatched column counts: {set(col_counts)}")

    print(f"[PASS] All {len(table_blocks)} markdown tables have consistent column counts.")

    # 8. Check specific required audit strings
    required_strings = [
        "https://github.com/Anusha250604/PLANTDX.git",
        "Akshita S S",
        "Anusha G",
        "Muthmayil M",
        "Actionable Agronomic Integration",
        "python -m app.db.seed",
        "Oxlint",
        "10-step foliar diagnosis",
        "124 Passing | 189 Defined",
        "backend/app/api/v1/",
        "backend/app/services/",
        "frontend/src/pages/",
        "prediction_service.py",
        "Diseases.jsx",
        "Prediction.jsx",
        "PredictionDetail.jsx",
        "NotFound.jsx",
        "top_conv",
        "12,943,334",
        "4,098,249",
        "95.69%",
        "87.07%",
        "21.49%",
        "40.92%",
        "54,305",
        "2,578"
    ]

    for req in required_strings:
        if req not in text:
            issues.append(f"Missing required audit string: '{req}'")
        else:
            print(f"[PASS] Required string present: '{req}'")

    # 9. Verify absence of invalid or unsupported claims
    disallowed_substrings = [
        "<repository-url>",
        "backend/app/routers/",
        "Clinical Integration",
        "production-style modular architecture",
        "production-grade",
    ]
    for dis in disallowed_substrings:
        if dis in text:
            issues.append(f"Found disallowed or unsupported claim string: '{dis}'")
        else:
            print(f"[PASS] Verified absence of disallowed string: '{dis}'")

    print("\n--- FINAL VERIFICATION SUMMARY ---")
    if issues:
        print(f"FAILED with {len(issues)} issues:")
        for idx, iss in enumerate(issues, 1):
            print(f"  {idx}. {iss}")
        sys.exit(1)
    else:
        print("ALL VERIFICATION CHECKS PASSED PERFECTLY (0 ERRORS)!")

if __name__ == "__main__":
    main()
