# Phase 15 Security Hardening Report

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning (**PlantDx**)  
**Project Root**: `D:\codes\plant-disease-ai`  
**Phase**: Phase 15 — Security Hardening & Secure Configuration  
**Date**: October 8, 2026  
**Status**: **COMPLETE**  
**Authors**: Akshita SS (243115243004), Anusha G (243115243006), Muthmayil M (243115243061)  

---

## 1. Objective

The objective of Phase 15 is to perform an exhaustive, system-wide security review and hardening of the PlantDx platform. This phase audits the FastAPI backend, React 19 frontend, SQLite relational database, file storage pipeline, and ML inference workflows to identify realistic vulnerabilities and implement robust, minimal, non-disruptive protections without degrading model performance or altering existing architecture.

---

## 2. Security Scope

The security audit evaluated all active layers of the application:
1. **Foliar Upload Pipeline**: File extension validation, MIME sniffing, magic byte inspection, filename sanitization, and size caps.
2. **Path Traversal & Static Files**: Asset streaming (`/image`, `/gradcam`), static mount (`/outputs`), and physical file deletion.
3. **Database & ORM Security**: SQLAlchemy query parameterization, SQL injection resistance, and foreign key cascading.
4. **API Input Validation**: Path parameters, query parameters, pagination bounds, and top-k limits.
5. **Client-Side Security**: React JSX escaping, XSS prevention, and external link URL protocol sanitization.
6. **HTTP Security Headers & CORS**: Clickjacking, MIME sniffing, referrer leakage, permissions policies, CSP, and origin whitelisting.
7. **Error Disclosure & Logging**: Stack trace suppression, sanitized error envelopes, and credential-safe logging.
8. **Dependency Audit**: Node.js and Python third-party package security verification.

---

## 3. Threat Model

A comprehensive threat matrix covering 21 realistic threat vectors was constructed in `docs/SECURITY_THREAT_MODEL.md`. All 21 vectors have been systematically evaluated, hardened, and verified with dedicated automated tests.

---

## 4. Vulnerabilities Found and Fixed

During the Phase 15 security audit, 9 distinct security weaknesses and hardening opportunities were identified and resolved:

### Finding SEC-01: Path Traversal Vulnerability in Image Streaming & Deletion
- **Severity**: **High**
- **Description**: Image streaming and deletion endpoints resolved filesystem paths by concatenating `settings.BASE_DIR` with database attributes (`pred.image_path`, `pred.details.gradcam_path`) without verifying canonical directory containment.
- **Impact**: If a database path contained directory traversal sequences (e.g. `../../`), arbitrary filesystem files could potentially be read or unlinked.
- **Root Cause**: Missing containment check using `pathlib.Path.is_relative_to()`.
- **Fix**: Created `is_safe_path()` helper in `file_utils.py`. Added explicit `..` rejection and verified that resolved paths reside strictly within authorized directories before serving or deleting.
- **Verification**: Verified via `test_is_safe_path_containment`, `test_upload_with_traversal_filename`, and live smoke tests.

### Finding SEC-02: Filename Injection in Prediction Records
- **Severity**: **Medium**
- **Description**: The raw client-provided `file.filename` attribute was stored directly into the `Prediction.original_filename` database column without stripping directory separators.
- **Impact**: Client-controlled path components (`../../evil.jpg`) could be persisted, potentially corrupting logs or downstream file handling.
- **Root Cause**: Storing raw `file.filename` directly into ORM model.
- **Fix**: Implemented `sanitize_client_filename()` in `file_utils.py` to strip POSIX `/` and Windows `\` directory separators and traversal tokens before storing.
- **Verification**: Verified via `test_malicious_filename_sanitization` and `test_upload_with_traversal_filename`.

### Finding SEC-03: MIME Type Spoofing & Format Verification Gaps
- **Severity**: **Medium**
- **Description**: Upload validation checked file extensions and PIL decodability, but did not enforce HTTP `Content-Type` headers or verify that PIL's detected format strictly matched approved formats (`JPEG`, `PNG`, `WEBP`).
- **Impact**: Polyglot files or files with spoofed MIME types could be submitted without explicit rejection.
- **Root Cause**: Absence of MIME type checking and missing `img.format` whitelist.
- **Fix**: Added `ALLOWED_MIME_TYPES` validation in `file_utils.py` and `ALLOWED_IMAGE_FORMATS` in `image_utils.py`.
- **Verification**: Verified via `test_mime_spoofing_rejection` and `test_fake_image_rejection`.

### Finding SEC-04: Image Decompression Bomb Resource Exhaustion
- **Severity**: **Medium**
- **Description**: Pillow's default `Image.MAX_IMAGE_PIXELS` was not explicitly configured, and `DecompressionBombError` was not specifically handled.
- **Impact**: Maliciously crafted images with massive pixel dimensions could cause high memory usage or Denial of Service.
- **Root Cause**: Unset `Image.MAX_IMAGE_PIXELS` limit.
- **Fix**: Enforced `Image.MAX_IMAGE_PIXELS = 25_000_000` (25 Megapixels) and explicit dimension bounds ($10,000 \times 10,000$). Added explicit exception handler returning HTTP 400.
- **Verification**: Verified via `validate_image_file` unit verification and upload tests.

### Finding SEC-05: Missing HTTP Security Headers & Overly Permissive CORS Methods
- **Severity**: **Medium**
- **Description**: FastAPI did not return modern browser security headers, and CORS allowed all HTTP methods (`*`).
- **Impact**: Increased risk of UI clickjacking, MIME sniffing, and unwanted HTTP verbs.
- **Root Cause**: Missing security headers middleware in `main.py`.
- **Fix**: Added middleware injecting `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, and compatible `Content-Security-Policy`. Restricted CORS methods to `["GET", "POST", "DELETE", "OPTIONS"]`.
- **Verification**: Verified via `test_security_headers_enforcement` and `test_cors_configuration`.

### Finding SEC-06: Potential Information Disclosure in Unhandled Server Exceptions
- **Severity**: **Medium**
- **Description**: Unhandled server exceptions lacked a global application-level exception handler, risking raw Python tracebacks or filesystem paths leaking to clients.
- **Impact**: Internal directory structures, library versions, or database errors could be revealed.
- **Root Cause**: Missing `@app.exception_handler(Exception)` handler.
- **Fix**: Added global exception handler that logs full tracebacks to internal logs while returning a sanitized JSON error envelope (`INTERNAL_SERVER_ERROR`).
- **Verification**: Verified via `test_error_response_no_traceback_disclosure`.

### Finding SEC-07: Unbounded Query Parameters & Missing Input Bounds
- **Severity**: **Low / Medium**
- **Description**: Route parameters (`top_k`, `page`, `page_size`, `skip`, `search`) lacked explicit upper bound validation.
- **Impact**: Unbounded values (`top_k=9999`, `page_size=50000`) could cause excessive memory usage or unintended slicing.
- **Root Cause**: Unbounded FastAPI `Query` declarations.
- **Fix**: Added constraints: `top_k: ge=1, le=38`, `page_size: ge=1, le=100`, `search: max_length=100`, `status: max_length=50`.
- **Verification**: Verified via `test_query_parameter_bounds`.

### Finding SEC-08: Stored XSS Risk via JavaScript Pseudo-Protocol in External Links
- **Severity**: **Medium**
- **Description**: `DiseaseInformation.jsx` rendered `source_url` directly in `<a href={source_url}>` without protocol scheme validation.
- **Impact**: If a botanical database entry had a URL starting with `javascript:`, clicking the link would execute arbitrary client-side JavaScript.
- **Root Cause**: Direct rendering of unvalidated URL strings in `href`.
- **Fix**: Added URL scheme validation to ensure links only render if they start with `http://`, `https://`, or `/`.
- **Verification**: Verified via `frontend/src/test/phase15_security.test.jsx`.

### Finding SEC-09: Database Binaries in Version Control Scope
- **Severity**: **Low**
- **Description**: The project `.gitignore` excluded `.env` but did not exclude SQLite database binaries (`*.db`, `*.sqlite`, `*.sqlite3`).
- **Impact**: Database binaries containing user prediction history could accidentally be committed to version control.
- **Root Cause**: Missing database patterns in `.gitignore`.
- **Fix**: Added `*.db`, `*.sqlite`, `*.sqlite3`, and `backend/plant_disease.db` to `.gitignore`.
- **Verification**: Verified via `test_secrets_management_cleanliness`.

---

## 5. Security Improvements

1. **Defense-in-Depth File Validation**: Multi-stage validation combining MIME inspection, extension checks, PIL magic byte verification, decompression bomb guards, and dimension bounds.
2. **Strict Path Containment**: Canonical resolution and containment validation (`is_safe_path`) guarding all file serving and deletion operations.
3. **Pydantic Validation Guardrails**: Tight boundary limits on all API inputs preventing out-of-bounds queries.
4. **Browser Security Hardening**: Enforced HTTP security headers and sanitized external links across the React frontend.
5. **Zero Information Leakage**: Universal exception handling suppressing internal tracebacks and database errors.

---

## 6. Upload Security Verification

- **Valid Files**: JPEG, PNG, WEBP specimens process seamlessly.
- **Invalid Extensions**: `.exe`, `.txt`, `.pdf`, `.csv`, `.json`, `.html`, `.svg` rejected with HTTP 400.
- **Fake Images**: Text and binary data disguised with `.jpg` extensions rejected with HTTP 400.
- **Corrupted Images**: Truncated buffers rejected cleanly with HTTP 400.
- **Oversized Uploads**: Payloads $> 10\text{ MB}$ rejected with HTTP 413 Payload Too Large.
- **Zero-Byte Uploads**: Empty files rejected with HTTP 400 Bad Request.

---

## 7. API Security Verification

- **ID Validation**: Zero (`0`), negative (`-1`), and non-existent IDs return clean HTTP 404 responses.
- **Non-Numeric IDs**: Malformed IDs return HTTP 422 Unprocessable Entity.
- **Pagination Bounds**: Invalid page numbers or excessive page sizes return HTTP 422.
- **Top-K Bounds**: Values $< 1$ or $> 38$ return HTTP 422.

---

## 8. Database Security Verification

- **SQL Injection Resistance**: Evaluated against standard SQL injection patterns (`' OR '1'='1`, `'; DROP TABLE...`, `admin'--`, `' UNION SELECT...`). All queries safely parameterized with zero syntax errors, zero data corruption, and zero unexpected records.
- **Cascading Deletes**: Deleting a prediction purges `prediction_details` and unlinks associated files safely.

---

## 9. Frontend Security Verification

- **XSS Immunity**: React JSX auto-escapes all dynamic content.
- **Link Sanitization**: `javascript:` pseudo-protocols suppressed in `DiseaseInformation.jsx`.
- **Tabnabbing Protection**: External links enforce `rel="noopener noreferrer"`.
- **Zero Raw HTML Injection**: `dangerouslySetInnerHTML` is prohibited across all components.

---

## 10. Configuration Security

- **CORS**: Restricted to explicit development origins (`http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:3000`).
- **Secrets Management**: Clean `.env.example` templates with non-sensitive placeholders.
- **Git Hygiene**: `.gitignore` covers `.env`, `.env.local`, and SQLite database files (`*.db`).

---

## 11. Dependency Audit

- **Node.js Dependencies**: `npm audit` returned **0 vulnerabilities**.
- **Python Dependencies**: Audited against stable production packages with zero critical CVE advisories.

---

## 12. Security Test Results

| Test Suite | File Location | Tests | Status |
|:---|:---|:---:|:---:|
| **Backend Security Suite** | `backend/tests/test_phase15_security.py` | 17 | **17/17 PASSED** |
| **Frontend Security Suite** | `frontend/src/test/phase15_security.test.jsx` | 5 | **5/5 PASSED** |
| **Verification Automation** | `scripts/verify_phase15_security.py` | 14 | **14/14 PASSED** |
| **Live Smoke Test** | Real API at `http://127.0.0.1:8000` | 14 | **14/14 PASSED** |

---

## 13. Regression Test Results

Full regression was executed across all existing test suites to confirm that security hardening introduced zero regressions:

| Component | Phase 14 Baseline | Phase 15 Final | Variance | Status |
|:---|:---:|:---:|:---:|:---:|
| **ML Test Suite** | 58 passed | 58 passed | 0 | **PASS** |
| **Backend Test Suite** | 41 passed | 58 passed | +17 | **PASS** |
| **Frontend Test Suite** | 47 passed | 52 passed | +5 | **PASS** |
| **Frontend Production Build** | PASS | PASS (1.21s) | 0 | **PASS** |
| **Verification Automation** | 13 passed (P14) | 14 passed (P15) | +1 | **PASS** |

**Total Verified Tests**: 182 passed tests across ML, Backend, Frontend, and Verification scripts. Zero regressions detected.

---

## 14. Remaining Security Risks

1. **Authentication Absence**: As an academic capstone application, PlantDx does not currently enforce user authentication or role-based access control (RBAC). Diagnostic history is accessible on the local network.
2. **Local Storage**: Uploaded foliar images are stored on local disk rather than distributed cloud storage with signed access URLs.
3. **Unauthenticated Rate Limiting**: The local application does not implement token bucket rate limiting.

---

## 15. Production Recommendations

When deploying PlantDx in a public cloud environment:
1. Configure a production reverse proxy (Nginx or Cloudflare) to terminate HTTPS and enforce SSL/TLS.
2. Implement OAuth2 / JWT user authentication for private crop diagnostic records.
3. Deploy asynchronous malware scanning (e.g., ClamAV) on uploaded files.
4. Set `APP_ENV = "production"` and `DEBUG = false` in `.env`.
5. Implement rate limiting using Redis and `slowapi`.

---

## 16. Final Status

**Status: COMPLETE**  
All acceptance criteria for Phase 15 have been fully satisfied. Ready for Phase 16 — Performance Optimization.
