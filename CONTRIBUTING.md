# Contributing to PlantDx

Thank you for your interest in contributing to **PlantDx — Plant Disease Detection and Explainable Diagnosis Using Deep Learning**! We welcome contributions from developers, machine learning researchers, plant pathologists, and agricultural extension specialists.

Please take a moment to review this document to ensure a smooth, productive collaboration.

---

## Code of Conduct

This project adheres to the [Contributor Covenant 2.1](CODE_OF_CONDUCT.md). By participating in this project, you are expected to uphold this code of conduct. Please report unacceptable behavior following the instructions in `CODE_OF_CONDUCT.md`.

---

## Getting Started

### 1. Prerequisites
Ensure your local environment meets the minimum version requirements:
* **Python**: 3.11+ (verified on 3.12.5)
* **Node.js**: v18+ (verified on Node 20+ / 24+) and `npm` v9+
* **Git**: 2.30+
* **Docker & Docker Compose** (optional for containerized workflows)

### 2. Fork and Clone
```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/<your-username>/plant-disease-ai.git
cd plant-disease-ai

# Set upstream remote to track original repo
git remote add upstream https://github.com/<original-owner>/plant-disease-ai.git
```

### 3. Setting Up Local Environment

#### Backend Setup:
```bash
cd backend
python -m venv .venv

# On Linux/macOS:
source .venv/bin/activate
# On Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env    # Configure local settings
```

#### Frontend Setup:
```bash
cd ../frontend
npm install
cp .env.example .env    # Configure VITE_API_BASE_URL (defaults to http://localhost:8000)
```

---

## Development Workflow

1. **Create a Feature Branch**:
   Always branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   # or for bug fixes:
   git checkout -b fix/issue-description
   ```

2. **Branch Naming Conventions**:
   * `feature/<feature-name>`: New capabilities or functional enhancements.
   * `fix/<bug-description>`: Bug fixes and error resolutions.
   * `docs/<topic>`: Documentation additions or updates.
   * `refactor/<scope>`: Code refactoring without changing observable behavior.
   * `test/<scope>`: Adding or updating test suites.

3. **Code Style Guidelines**:
   * **Python**:
     * Follow **PEP 8** style guidelines.
     * Use type annotations where practical.
     * Keep docstrings formatted according to Google or Sphinx docstring conventions.
     * Ensure all Pydantic schemas use Pydantic v2 syntax.
   * **JavaScript / React**:
     * Follow React 19 functional component architecture and React Hooks best practices.
     * Use clean JSX structure with semantic HTML and ARIA accessibility labels.
     * Format with ESLint and Prettier standards.
   * **SQLAlchemy & Databases**:
     * Never hardcode relative SQLite paths without using `settings.get_resolved_path()`.
     * Maintain database isolation in automated tests.

---

## Testing & Quality Verification

Before submitting any Pull Request, ensure that all relevant test suites pass cleanly on your local machine:

```powershell
# 1. Run Machine Learning Pipeline Tests
python -m pytest ml/tests -v

# 2. Run Backend Configuration & Unit Tests
python -m pytest backend/tests -v

# 3. Run Frontend Unit & Component Tests
cd frontend
npm test -- --run

# 4. Verify Frontend Production Build Compiles Without Errors
npm run build
```

> [!IMPORTANT]
> **No Broken Tests**: Pull Requests that fail existing unit tests or break the frontend production build will not be merged.

---

## Model Artifacts & Weight Integrity

* **Do NOT commit binary model weights (`*.keras`, `*.h5`) directly to standard Git commits.**
* The production EfficientNet-B0 weights (~28.36 MB) are managed via Git LFS or attached to GitHub Releases.
* When modifying model architectures or training pipelines, provide reproducible Jupyter notebooks or Python scripts in `ml/src/` alongside metric summary JSON files.

---

## Submitting a Pull Request

1. Push your feature branch to your GitHub fork:
   ```bash
   git push origin feature/your-feature-name
   ```
2. Open a Pull Request against the `main` branch of the upstream repository.
3. Use the provided [Pull Request Template](.github/pull_request_template.md).
4. Clearly state the problem solved, changes made, and include local test execution output.
5. Link any related issues (e.g., `Closes #12`).

---

## Reporting Issues

* **Bug Reports**: Use the [Bug Report Template](.github/ISSUE_TEMPLATE/bug_report.md) with reproduction steps, error logs, and environment details.
* **Feature Requests**: Use the [Feature Request Template](.github/ISSUE_TEMPLATE/feature_request.md) describing the agricultural or technical motivation and proposed approach.
* **Security Vulnerabilities**: Do **not** disclose security vulnerabilities via public GitHub issues. See our [Security Policy](SECURITY.md) for private reporting instructions.

