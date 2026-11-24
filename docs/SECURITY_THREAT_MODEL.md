# Security Threat Model: PlantDx Platform

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning (**PlantDx**)  
**Project Root**: `D:\codes\plant-disease-ai`  
**Phase**: Phase 15 — Security Hardening & Secure Configuration  
**Date**: October 8, 2026  
**Status**: **ACTIVE & VERIFIED**  
**Authors**: Akshita SS (243115243004), Anusha G (243115243006), Muthmayil M (243115243061)  

---

## 1. Threat Modeling Methodology

The threat model evaluates the application architecture according to STRIDE (Spoofing, Tampering, Repudiation, Information Disclosure, Denial of Service, Elevation of Privilege) tailored to an agricultural deep-learning diagnostic web platform:
- **FastAPI Backend**: Python 3.12 ASGI web service handling HTTP multipart foliar uploads, REST API queries, and SQLite ORM operations.
- **Deep Learning Pipeline**: TensorFlow/Keras EfficientNet-B0 foliar inference with OpenCV Grad-CAM explainability generation.
- **Database Layer**: SQLite relational database storing 38 botanical pathology profiles, user prediction records, and diagnostic details.
- **Vite + React 19 Frontend**: Client-side application rendering agricultural diagnosis results, Grad-CAM overlays, interactive history, and telemetry dashboards.

---

## 2. Threat Analysis Matrix

| # | Threat | Attack Surface | Initial Risk | Current Protection & Hardening Mitigation | Verification Method | Final Status |
|:---:|:---|:---|:---:|:---|:---|:---:|
| **1** | **Malicious File Upload** | `POST /api/v1/predict` multipart form upload | **High** | Filesystem writes use randomly generated UUIDs (`img_{uuid}.ext`). Client-supplied filenames are never used for disk paths. Content validation verifies PIL decodability. | `test_fake_image_rejection` | **MITIGATED** |
| **2** | **MIME Spoofing** | Content-Type header on file upload | **Medium** | MIME header validated against whitelist (`image/jpeg`, `image/png`, `image/webp`). Content verified by PIL magic byte inspection. | `test_mime_spoofing_rejection` | **MITIGATED** |
| **3** | **Extension Spoofing** | Renamed files (e.g. `.exe` or `.txt` renamed to `.jpg`) | **High** | PIL `img.verify()` and format check ensures underlying image data is strictly JPEG, PNG, or WEBP regardless of file extension. | `test_fake_image_rejection` | **MITIGATED** |
| **4** | **Path Traversal** | File endpoints, uploads, Grad-CAM streaming | **High** | Filenames stripped via `sanitize_client_filename`. Image streaming and unlinking validated with `is_safe_path` containment check. | `test_is_safe_path_containment`, `test_upload_with_traversal_filename` | **MITIGATED** |
| **5** | **Filename Injection** | Client `filename` attribute in multipart payload | **Medium** | Stripped using `sanitize_client_filename` before DB insertion; filesystem storage uses server-generated UUID. | `test_malicious_filename_sanitization` | **MITIGATED** |
| **6** | **Oversized Uploads** | Large binary streaming in `/predict` | **Medium** | Enforced chunk-by-chunk streaming cap at 10 MB (`MAX_UPLOAD_SIZE_MB`); triggers immediate HTTP 413 and buffer cleanup. | `test_oversized_upload_rejection` | **MITIGATED** |
| **7** | **Corrupted Images** | Truncated or malformed image buffers | **Low** | PIL `img.load()` and `img.verify()` ensures complete readability; raises clean HTTP 400 without crashing process. | `test_corrupted_image_rejection` | **MITIGATED** |
| **8** | **Resource Exhaustion** | Decompression bombs, massive pixel dimensions | **High** | `Image.MAX_IMAGE_PIXELS = 25_000_000` enforced; dimensions capped at $10000 \times 10000$; `top_k` bounded between 1 and 38. | `test_query_parameter_bounds`, unit verification | **MITIGATED** |
| **9** | **SQL Injection** | Catalog and prediction history search endpoints | **High** | SQLAlchemy ORM parameterized queries used exclusively; zero string concatenation in database filters. | `test_sql_injection_safety_on_search` | **MITIGATED** |
| **10** | **Cross-Site Scripting (XSS)** | Botanical text display, search parameters | **High** | React JSX auto-escapes all HTML; `dangerouslySetInnerHTML` forbidden; `source_url` sanitized to prevent `javascript:` links. | `test_xss_payload_safety_on_endpoints`, frontend test | **MITIGATED** |
| **11** | **CORS Abuse** | Cross-origin browser requests | **Medium** | `CORSMiddleware` configured with explicit origins (`http://localhost:5173`, `http://127.0.0.1:5173`); restricted HTTP methods. | `test_cors_configuration` | **MITIGATED** |
| **12** | **Information Disclosure** | API error payloads | **Medium** | Global exception handler catches unhandled errors; returns generic HTTP 500 error envelope; suppresses internal details. | `test_error_response_no_traceback_disclosure` | **MITIGATED** |
| **13** | **Stack Trace Exposure** | Unhandled 500 server errors | **High** | Global exception handler prevents Python tracebacks, module paths, or file locations from reaching the client. | `test_error_response_no_traceback_disclosure` | **MITIGATED** |
| **14** | **Secret Leakage** | Repository configuration, `.env` files | **High** | Database files (`*.db`) and `.env` files added to `.gitignore`; `.env.example` verified free of sensitive credentials. | `test_secrets_management_cleanliness` | **MITIGATED** |
| **15** | **Static File Abuse** | `/outputs` static directory mounting | **Medium** | Starlette `StaticFiles` enforces path containment; API streaming endpoints require valid database prediction ID. | `test_invalid_id_boundaries`, live smoke test | **MITIGATED** |
| **16** | **Unauthorized File Access** | Image retrieval endpoints | **High** | `/predictions/{id}/image` and `/gradcam` verify database ownership and enforce `is_safe_path` containment. | `test_invalid_id_boundaries` | **MITIGATED** |
| **17** | **Unsafe Deletion** | `DELETE /api/v1/predictions/{id}` | **High** | Filesystem unlinking strictly verifies that target paths resolve within `UPLOAD_DIR` and `OUTPUT_DIR` before calling `unlink()`. | `test_safe_deletion_and_repeat_calls` | **MITIGATED** |
| **18** | **Malicious Query Parameters** | Search, filter, and pagination inputs | **Medium** | Strict Pydantic query bounds (`max_length=100`, `ge=1`, `le=100`); invalid inputs return HTTP 422. | `test_query_parameter_bounds` | **MITIGATED** |
| **19** | **Excessive Page Sizes** | `page_size` parameter in `/predictions` | **Medium** | Enforced `le=100` ceiling via FastAPI `Query`; prevents memory exhaustion from unbounded database queries. | `test_query_parameter_bounds` | **MITIGATED** |
| **20** | **Dependency Vulnerabilities** | Outdated or vulnerable third-party packages | **Medium** | `npm audit` returned 0 vulnerabilities; Python packages audited against current stable versions. | `npm.cmd audit`, verify script | **MITIGATED** |
| **21** | **Debug Mode Exposure** | Development settings leaking internals | **Medium** | Production deployment recommendations documented; global error handler overrides debug trace disclosure. | Code inspection, verification script | **MITIGATED** |

---

## 3. Threat Modeling Conclusion

All 21 realistic threat vectors identified for the PlantDx platform have been analyzed, mitigated, and verified through automated test suites and live API evaluations. Zero unhandled high-risk attack surfaces remain exposed.
