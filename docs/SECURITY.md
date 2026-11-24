# PlantDx Platform Security Architecture & Guidelines

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning (**PlantDx**)  
**Project Root**: `D:\codes\plant-disease-ai`  
**Phase**: Phase 15 — Security Hardening & Secure Configuration  
**Date**: October 8, 2026  
**Status**: **IMPLEMENTED & VERIFIED**  
**Authors**: Akshita SS (243115243004), Anusha G (243115243006), Muthmayil M (243115243061)  

---

## 1. Security Overview

The **PlantDx** system is an academic deep-learning diagnostic platform that classifies 38 botanical conditions and renders Grad-CAM saliency heatmaps. This document details the application security mechanisms implemented during Phase 15, outlines architectural threat mitigations, and provides security recommendations for future production environments.

In accordance with Phase 15 design principles, security hardening has been implemented to be practical, minimal, non-disruptive to model inference, and fully testable without fabricating synthetic enterprise credentials or over-engineering the architecture.

---

## 2. Threat Model Summary

A comprehensive threat analysis is cataloged in `docs/SECURITY_THREAT_MODEL.md`. Twenty-one attack vectors across STRIDE categories were assessed, mitigated, and verified with zero unhandled critical vulnerabilities.

---

## 3. Upload Security

- **Status**: **IMPLEMENTED**
- **Server-Generated Filenames**: Uploaded foliage specimens are stored using randomly generated UUIDs (`img_{uuid}.ext`). Client-supplied filenames are never used for filesystem paths.
- **Original Filename Sanitization**: The user-supplied filename is sanitized using `sanitize_client_filename()` (stripping POSIX `/` and Windows `\` traversal tokens and `..`) before recording in the database.
- **File System Isolation**: Uploads are restricted to `backend/uploads/` and Grad-CAM outputs to `backend/outputs/` (or `uploads/gradcam/`).
- **Immediate Unlinking on Failure**: Any temporary file created during a failed or aborted request is immediately cleaned up via `try...finally` guards.

---

## 4. File Validation

- **Status**: **IMPLEMENTED**
- **Extension Whitelist**: Only `.jpg`, `.jpeg`, `.png`, and `.webp` extensions are permitted.
- **MIME Header Verification**: Allowed MIME types are checked (`image/jpeg`, `image/png`, `image/webp`).
- **Deep Image Verification**: PIL `img.verify()` inspects underlying magic bytes, rejecting renamed executables, PDFs, or corrupt buffers.
- **Decodability & Color Space**: The image is decoded via PIL and OpenCV into memory and converted to 3-channel RGB.

---

## 5. Path Traversal Protection

- **Status**: **IMPLEMENTED**
- **Directory Containment**: A dedicated security helper `is_safe_path(base_dir, target_path)` verifies that the canonical resolved path strictly resides within the authorized base directory using `pathlib.Path.is_relative_to()`.
- **Streaming Endpoints**: `GET /api/v1/predictions/{id}/image` and `GET /api/v1/predictions/{id}/gradcam` reject paths containing `..` or attempting to escape the storage root with HTTP 403 Forbidden.
- **Deletion Guards**: `PredictionService.delete_prediction()` verifies path containment before invoking filesystem `unlink()`.

---

## 6. API Input Validation

- **Status**: **IMPLEMENTED**
- **Pydantic Model Constraints**: All query and path parameters are validated using FastAPI and Pydantic.
- **ID Boundary Enforcements**: Non-positive integer IDs ($\le 0$) return clean HTTP 404 responses rather than executing redundant database queries.
- **Top-K Bounding**: The `top_k` parameter in `/predict` is constrained to $1 \le \text{top\_k} \le 38$ (matching total model classes). Invalid inputs return HTTP 422.
- **Pagination Limits**: `page` ($\ge 1$), `page_size` ($1 \le \text{page\_size} \le 100$), and `skip` ($\ge 0$) prevent excessive memory consumption.
- **String Length Limits**: Search strings and filter tokens are restricted to a maximum of 100 characters (`max_length=100`).

---

## 7. Database Security

- **Status**: **IMPLEMENTED**
- **SQLAlchemy ORM Parameterization**: All database interactions use SQLAlchemy ORM expressions (`filter()`, `ilike()`, `like()`). No raw SQL query strings are constructed from user input.
- **SQL Injection Immunity**: SQL-injection payloads (`' OR '1'='1`, `'; DROP TABLE...`) are bound safely as search terms and cannot alter query structure.
- **Foreign Key Cascading**: Database models enforce `cascade="all, delete-orphan"` between `Prediction` and `PredictionDetail`, preventing orphaned records.

---

## 8. Cross-Site Scripting (XSS) Protection

- **Status**: **IMPLEMENTED**
- **Automatic JSX Escaping**: React 19 JSX natively escapes all variable interpolations, ensuring strings like `<script>alert(1)</script>` are rendered strictly as text.
- **Zero Raw HTML Injection**: `dangerouslySetInnerHTML` is prohibited across the entire codebase.
- **URL Sanitization in External Links**: In `DiseaseInformation.jsx`, the `source_url` link is sanitized to only allow `http://`, `https://`, or relative paths, preventing `javascript:` pseudo-protocol execution.
- **Tabnabbing Mitigation**: External links explicitly include `rel="noopener noreferrer"`.

---

## 9. Cross-Origin Resource Sharing (CORS)

- **Status**: **IMPLEMENTED**
- **Explicit Origin Whitelist**: The API restricts cross-origin access to configured development clients (`http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:3000`). Wildcard `*` origins are not used with credentials.
- **Method Restrictions**: Permitted HTTP methods are limited to `["GET", "POST", "DELETE", "OPTIONS"]`.
- **Exposed Headers**: Exposes only necessary metadata headers (`X-Total-Count`).

---

## 10. Security Headers

- **Status**: **IMPLEMENTED**
The following HTTP security headers are enforced via FastAPI middleware on all responses:
- `X-Content-Type-Options: nosniff`: Prevents MIME-type sniffing.
- `X-Frame-Options: DENY`: Protects against clickjacking and UI redressing.
- `Referrer-Policy: strict-origin-when-cross-origin`: Restricts referrer information leakage.
- `Permissions-Policy: camera=(), microphone=(), geolocation=()`: Disables access to unused browser device features.
- `Content-Security-Policy`: Restricts script and resource loading while maintaining compatibility with Swagger UI documentation.

---

## 11. Error Handling & Information Disclosure

- **Status**: **IMPLEMENTED**
- **Global Exception Handler**: Unhandled server exceptions are caught by a global handler returning a sanitized JSON error envelope (`INTERNAL_SERVER_ERROR`).
- **Traceback Suppression**: Python stack traces, database file paths, internal line numbers, and operating system details are never returned to the client.
- **Server-Side Logging**: Detailed tracebacks are captured exclusively in internal application logs (`logger.error(..., exc_info=True)`).

---

## 12. Logging Security

- **Status**: **IMPLEMENTED**
- **Sanitized Log Statements**: Request timing middleware logs only the HTTP method, request path, status code, and latency.
- **Zero Sensitive Data Logging**: Binary image buffers, database credentials, authentication headers, and environment variables are excluded from logging.

---

## 13. Environment & Secret Management

- **Status**: **IMPLEMENTED**
- **Repository Hygiene**: `.gitignore` explicitly excludes `.env`, `.env.local`, `.env.production`, and SQLite database binaries (`*.db`, `*.sqlite`, `*.sqlite3`).
- **Clean Configuration Templates**: Both `backend/.env.example` and `frontend/.env.example` contain non-sensitive placeholders without real keys or passwords.
- **Client-Side Environment Separation**: Only variables prefixed with `VITE_` are exposed to the browser; no backend configuration is leaked to the bundle.

---

## 14. Dependency Security

- **Status**: **IMPLEMENTED**
- **Node.js Audit**: `npm audit` reported **0 vulnerabilities** across the entire React/Vite client package dependency tree.
- **Python Runtime**: Python dependencies (FastAPI, Starlette, SQLAlchemy, Pillow, NumPy, OpenCV) audited against current stable versions.

---

## 15. Static File Security

- **Status**: **IMPLEMENTED**
- **Encapsulated Serving**: Static outputs are served via Starlette `StaticFiles` with automatic traversal guards.
- **Specimen Image Streaming**: Access to uploaded leaf images and Grad-CAM visualizations requires valid database records and verified path containment.

---

## 16. Resource Limits & Denial of Service Protection

- **Status**: **IMPLEMENTED**
- **Upload Size Ceiling**: Enforced 10 MB payload ceiling (`MAX_UPLOAD_SIZE_MB = 10`).
- **Decompression Bomb Protection**: Pillow's `Image.MAX_IMAGE_PIXELS` is explicitly set to $25,000,000$ pixels ($\sim 5000 \times 5000$). Decompression bomb attempts trigger an immediate HTTP 400 Bad Request.
- **Maximum Dimensions**: Image width and height are bounded at $10,000 \times 10,000$ pixels.
- **Pagination Upper Bounds**: History queries are constrained to a maximum of 100 items per page (`page_size <= 100`).

---

## 17. Development vs. Production Configuration

- **Development Mode (Current)**:
  - `DEBUG = true` in `.env`
  - Swagger UI accessible at `/docs` and `/redoc`
  - Local SQLite database file `plant_disease.db`
- **Production Recommendations**:
  - Set `APP_ENV = "production"` and `DEBUG = false`
  - Restrict or authenticate access to `/docs`
  - Use an industrial WSGI/ASGI reverse proxy (e.g., Nginx) terminating TLS/HTTPS
  - Mount persistent upload directories on isolated storage volumes

---

## 18. Future Recommendations (Production Deployments)

The following capabilities are designated as **FUTURE RECOMMENDATIONS** for enterprise hosting beyond the academic project scope:
- **Rate Limiting**: Implement Redis-backed token bucket rate limiting (e.g. `slowapi`) to mitigate automated scraping.
- **ClamAV Antivirus Scanning**: Integrate asynchronous malware scanning for uploaded files in multi-tenant environments.
- **User Authentication & RBAC**: Implement OAuth2 / JWT authentication for diagnostic history access if private patient/crop records are introduced.
- **PostgreSQL Database Migration**: Transition from SQLite to managed PostgreSQL for high-concurrency production workloads.
- **Web Application Firewall (WAF)**: Deploy behind AWS WAF or Cloudflare for Layer 7 DDoS mitigation.

---

## 19. Known Limitations

- **Local Storage Architecture**: PlantDx stores images and Grad-CAM outputs on the local file system rather than distributed object storage (e.g., Amazon S3).
- **Public Diagnostic Catalog**: Botanical disease profiles are educational reference data and are publicly readable without authentication.
