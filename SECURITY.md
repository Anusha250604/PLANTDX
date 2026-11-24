# Security Policy

## Supported Versions

The following table summarizes the security maintenance lifecycle for PlantDx releases:

| Version | Supported | Notes |
| :--- | :---: | :--- |
| `1.0.x` | :white_check_mark: | Active production release branch |
| `< 1.0` | :x: | Development and milestone checkpoints |

---

## Reporting a Vulnerability

We take the security and integrity of PlantDx seriously. If you discover a security vulnerability, please do **NOT** open a public issue on GitHub. Public disclosure can put users and agricultural deployments at risk.

### Vulnerability Reporting Procedure

1. **Email Disclosure**: Send a detailed advisory report to the project maintainers or team leads.
2. **Include Technical Details**:
   - Component affected (FastAPI backend, React frontend, ML inference pipeline, database ORM, or container orchestration).
   - Detailed steps to reproduce the vulnerability (including proof-of-concept scripts or payload examples).
   - Potential impact (e.g., path traversal, denial of service, memory exhaustion, injection).
3. **Response Timeline**:
   - Acknowledgement within **48 hours**.
   - Initial triage and assessment within **5 business days**.
   - Remediation patch and coordinated advisory release timeline established upon confirmation.

---

## Built-In Security Architecture

PlantDx has undergone comprehensive security hardening and threat modeling across 21 threat vectors (cataloged in [`docs/SECURITY_THREAT_MODEL.md`](docs/SECURITY_THREAT_MODEL.md)):

* **Upload Hardening**:
  - Whitelist validation of extensions (`.jpg`, `.jpeg`, `.png`, `.webp`) and MIME headers (`image/jpeg`, `image/png`, `image/webp`).
  - Deep image byte inspection via PIL `img.verify()` to block polyglot binaries or spoofed payloads.
  - Server-generated UUID filenames (`img_{uuid}.ext`) to prevent path traversal and arbitrary file overwrite.
  - Strict 10 MB payload limits and Pillow decompression bomb mitigations.
* **Path Containment**:
  - Dedicated `is_safe_path()` checks enforcing canonical directory boundaries on all storage reads and streaming endpoints (`/api/v1/predictions/{id}/image` and `/gradcam`).
* **HTTP Security Headers**:
  - Middleware injection of `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, and strict `Content-Security-Policy`.
* **Model Deserialization Safety**:
  - Production model weights use modern Keras v3 native zipped format (`.keras`) rather than legacy pickle-based formats, preventing arbitrary code execution.
* **Database & Secret Protection**:
  - SQLite database files and environment credentials (`.env`) are strictly excluded by `.gitignore` and `.dockerignore`.
  - Database queries use parameterized SQLAlchemy ORM statements, preventing SQL injection.

For full technical specifications, refer to [`docs/SECURITY.md`](docs/SECURITY.md) and [`docs/SECURITY_THREAT_MODEL.md`](docs/SECURITY_THREAT_MODEL.md).

