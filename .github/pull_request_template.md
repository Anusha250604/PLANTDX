## Description
Briefly describe the intent and changes introduced in this pull request.

## Type of Change
- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Performance optimization / Refactoring
- [ ] Documentation update
- [ ] Test suite enhancement

## Component Affected
- [ ] `ml/` (Machine Learning, Training, Evaluation, Grad-CAM)
- [ ] `backend/` (FastAPI REST API, Routers, Database Models)
- [ ] `frontend/` (React SPA, Vite, UI Components)
- [ ] `docker/` (Dockerfile, Compose, Container Networking)
- [ ] `docs/` (Architecture, API, Security, Guides)

## Verification & Testing
Describe the tests you ran to verify your changes. Include commands and summary results:
- [ ] `python -m pytest backend/tests -v`
- [ ] `python -m pytest ml/tests -v`
- [ ] `cd frontend && npm test -- --run`
- [ ] `cd frontend && npm run build`

## Checklist
- [ ] My code adheres to the project's code style and PEP 8 / ESLint standards.
- [ ] I have performed a self-review of my own code.
- [ ] I have commented my code, particularly in hard-to-understand areas.
- [ ] I have made corresponding changes to the documentation where needed.
- [ ] My changes generate no new warnings or build errors.
- [ ] I have not committed binary model weights (`*.keras`) directly to Git history.
- [ ] All new and existing automated tests pass locally.

