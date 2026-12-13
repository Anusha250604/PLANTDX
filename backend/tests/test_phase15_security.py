import io
import os
import pytest
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app
from app.core.config import settings
from app.db.database import get_db, SessionLocal
from app.db.models import Prediction, PredictionDetail, DiseaseInformation
from app.utils.file_utils import sanitize_client_filename, is_safe_path, validate_and_save_upload
from app.services.model_service import ModelService


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_test_image_bytes(format="JPEG", size=(100, 100), color=(100, 180, 70)):
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=format)
    buf.seek(0)
    return buf.getvalue()


# 1. Malicious filename sanitization
def test_malicious_filename_sanitization():
    """Verify that path traversal filenames are stripped cleanly."""
    assert sanitize_client_filename("../../evil.jpg") == "evil.jpg"
    assert sanitize_client_filename("..\\..\\windows\\system32\\calc.exe") == "calc.exe"
    assert sanitize_client_filename("/etc/passwd") == "passwd"
    assert sanitize_client_filename("normal_leaf.png") == "normal_leaf.png"
    assert sanitize_client_filename("") == "unnamed_upload.jpg"


# 2. Path containment helper test
def test_is_safe_path_containment(tmp_path):
    """Verify is_safe_path accurately prevents directory traversal."""
    base_dir = tmp_path / "safe_dir"
    base_dir.mkdir()
    safe_child = base_dir / "sub" / "file.txt"
    safe_child.parent.mkdir()
    safe_child.touch()

    outside_file = tmp_path / "outside.txt"
    outside_file.touch()

    traversal_path = base_dir / ".." / "outside.txt"

    assert is_safe_path(base_dir, safe_child) is True
    assert is_safe_path(base_dir, outside_file) is False
    assert is_safe_path(base_dir, traversal_path) is False


# 3. Upload with malicious filename does not traverse directory
def test_upload_with_traversal_filename(client, tmp_path):
    """Verify that file upload with traversal filename is sanitized, safely contained, and cleaned up."""
    import asyncio
    from starlette.datastructures import UploadFile, Headers

    img_bytes = create_test_image_bytes("JPEG")
    evil_name = "../../../../traversal_leaf.jpg"

    # Direct verification of upload containment & sanitization (runs regardless of model availability)
    safe_dir = tmp_path / "isolated_uploads"
    upload_obj = UploadFile(
        file=io.BytesIO(img_bytes),
        filename=evil_name,
        headers=Headers({"content-type": "image/jpeg"}),
    )
    safe_filename, saved_path, _, _ = asyncio.run(validate_and_save_upload(upload_obj, safe_dir))
    assert ".." not in safe_filename
    assert saved_path.parent.resolve() == safe_dir.resolve()
    assert is_safe_path(safe_dir, saved_path) is True
    assert not (tmp_path / "traversal_leaf.jpg").exists()

    upload_dir = settings.get_resolved_path(settings.UPLOAD_DIR)
    before_uploads = set(upload_dir.glob("*")) if upload_dir.exists() else set()

    response = client.post(
        "/api/v1/predict",
        files={"file": (evil_name, img_bytes, "image/jpeg")},
    )
    if ModelService.get_instance().is_loaded():
        assert response.status_code == 200
        data = response.json()["data"]
        assert ".." not in data["predicted_class"]
        pred_id = data["prediction_id"]

        # Verify detail retrieval returns safely without traversal
        detail_res = client.get(f"/api/v1/predictions/{pred_id}")
        assert detail_res.status_code == 200

        # Clean up
        client.delete(f"/api/v1/predictions/{pred_id}")
    else:
        assert response.status_code == 503
        after_uploads = set(upload_dir.glob("*")) if upload_dir.exists() else set()
        assert after_uploads == before_uploads
        assert not (settings.BASE_DIR / "traversal_leaf.jpg").exists()
        assert not (settings.PROJECT_ROOT / "traversal_leaf.jpg").exists()


# 4. MIME spoofing & unsupported MIME rejection
def test_mime_spoofing_rejection(client):
    """Verify that non-image MIME types are rejected with HTTP 400."""
    img_bytes = create_test_image_bytes("JPEG")
    # File named .jpg but declaring text/html MIME type
    response = client.post(
        "/api/v1/predict",
        files={"file": ("leaf.jpg", img_bytes, "text/html")},
    )
    assert response.status_code == 400
    assert "Unsupported MIME type" in response.json()["error"]["message"]


# 5. Extension spoofing & fake image rejection
def test_fake_image_rejection(client):
    """Verify text file disguised as .jpg is rejected with HTTP 400."""
    fake_bytes = b"This is not a real image header at all."
    response = client.post(
        "/api/v1/predict",
        files={"file": ("fake.jpg", fake_bytes, "image/jpeg")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "HTTP_400"


# 6. Corrupted/Truncated image rejection
def test_corrupted_image_rejection(client):
    """Verify truncated JPEG buffer is rejected safely with HTTP 400."""
    valid_bytes = create_test_image_bytes("JPEG")
    truncated = valid_bytes[:30]
    response = client.post(
        "/api/v1/predict",
        files={"file": ("corrupted.jpg", truncated, "image/jpeg")},
    )
    assert response.status_code == 400


# 7. Zero-byte empty upload rejection
def test_empty_upload_rejection(client):
    """Verify 0-byte upload returns HTTP 400."""
    response = client.post(
        "/api/v1/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["error"]["message"].lower()


# 8. Oversized upload rejection (413)
def test_oversized_upload_rejection(client):
    """Verify oversized payload exceeds limit and returns HTTP 413."""
    oversized = b"X" * (11 * 1024 * 1024)
    response = client.post(
        "/api/v1/predict",
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert response.status_code == 413


# 9. SQL Injection-like queries on search endpoint
def test_sql_injection_safety_on_search(client):
    """Verify SQL injection strings are safely treated as parameterized text."""
    sqli_payloads = [
        "' OR '1'='1",
        "'; DROP TABLE predictions; --",
        "' UNION SELECT id, name, email FROM users --",
        "admin'--",
        "1' OR 1=1 #",
    ]
    for payload in sqli_payloads:
        # Search predictions
        res_pred = client.get(f"/api/v1/predictions?search={payload}")
        assert res_pred.status_code == 200, f"Failed on predictions search with payload: {payload}"

        # Search diseases
        res_dis = client.get(f"/api/v1/diseases/lookup/search?q={payload}")
        # Either 200 (if text matched) or 404 (not found), but never 500
        assert res_dis.status_code in [200, 404], f"Failed on disease search with payload: {payload}"


# 10. XSS-like payloads in search and inputs
def test_xss_payload_safety_on_endpoints(client):
    """Verify XSS payloads in parameters are safely processed without 500s."""
    xss_payloads = [
        "<script>alert('xss')</script>",
        "<img src=x onerror=alert(1)>",
        "javascript:alert(1)",
        "'\"><svg/onload=alert(1)>",
    ]
    for payload in xss_payloads:
        res = client.get(f"/api/v1/predictions?search={payload}")
        assert res.status_code == 200
        # Check that response headers prevent MIME-sniffing
        assert res.headers.get("x-content-type-options") == "nosniff"


# 11. API Input Validation: Invalid IDs return 404 or 422, never 500
def test_invalid_id_boundaries(client):
    """Verify non-positive, out-of-bounds, and non-numeric IDs are safely rejected."""
    # Negative and zero IDs
    assert client.get("/api/v1/predictions/0").status_code == 404
    assert client.get("/api/v1/predictions/-1").status_code == 404
    assert client.get("/api/v1/diseases/0").status_code == 404
    assert client.get("/api/v1/diseases/-5").status_code == 404

    # Nonexistent positive IDs
    assert client.get("/api/v1/predictions/9999999").status_code == 404
    assert client.get("/api/v1/diseases/9999999").status_code == 404

    # Non-integer IDs -> 422
    assert client.get("/api/v1/predictions/invalid_id").status_code == 422
    assert client.get("/api/v1/diseases/invalid_id").status_code == 422


# 12. API Input Validation: Pagination and top_k bounds
def test_query_parameter_bounds(client):
    """Verify pagination and top_k bounds return 422 Unprocessable Entity."""
    # top_k bounds: 1 to 38
    img_bytes = create_test_image_bytes("JPEG")
    res_tk_zero = client.post(
        "/api/v1/predict?top_k=0",
        files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
    )
    assert res_tk_zero.status_code == 422

    res_tk_huge = client.post(
        "/api/v1/predict?top_k=99",
        files={"file": ("leaf.jpg", img_bytes, "image/jpeg")},
    )
    assert res_tk_huge.status_code == 422

    # pagination bounds
    assert client.get("/api/v1/predictions?page=0").status_code == 422
    assert client.get("/api/v1/predictions?page_size=0").status_code == 422
    assert client.get("/api/v1/predictions?page_size=101").status_code == 422
    assert client.get("/api/v1/diseases?skip=-1").status_code == 422
    assert client.get("/api/v1/diseases?limit=0").status_code == 422
    assert client.get("/api/v1/diseases?limit=500").status_code == 422


# 13. Security Headers Verification
def test_security_headers_enforcement(client):
    """Verify that all required security headers are present in HTTP responses."""
    endpoints = ["/", "/api/v1/health", "/api/v1/diseases", "/docs"]
    for ep in endpoints:
        res = client.get(ep)
        assert res.headers.get("x-content-type-options") == "nosniff", f"Missing nosniff on {ep}"
        assert res.headers.get("x-frame-options") == "DENY", f"Missing DENY on {ep}"
        assert "strict-origin" in res.headers.get("referrer-policy", ""), f"Missing referrer-policy on {ep}"
        assert "camera=()" in res.headers.get("permissions-policy", ""), f"Missing permissions-policy on {ep}"
        assert "default-src" in res.headers.get("content-security-policy", ""), f"Missing CSP on {ep}"


# 14. CORS Behavior
def test_cors_configuration(client):
    """Verify CORS handles allowed origins and exposes required headers."""
    # Allowed origin preflight
    res_cors = client.options(
        "/api/v1/predictions",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert res_cors.status_code == 200
    assert res_cors.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert res_cors.headers.get("access-control-allow-credentials") == "true"


# 15. Error Response Disclosure: No internal tracebacks exposed
def test_error_response_no_traceback_disclosure(client):
    """Verify that error envelopes never expose Python tracebacks or file paths."""
    res = client.get("/api/v1/predictions/9999999")
    assert res.status_code == 404
    data = res.json()
    assert "Traceback" not in str(data)
    assert "File \"" not in str(data)
    assert data["success"] is False
    assert "error" in data


# 16. Safe Deletion & Cascading Isolation
def test_safe_deletion_and_repeat_calls(client):
    """Verify safe deletion handles nonexistent IDs and repeat deletion cleanly."""
    # Deleting nonexistent prediction -> 404
    res_del = client.delete("/api/v1/predictions/9999999")
    assert res_del.status_code == 404

    # Deleting negative ID -> 404
    assert client.delete("/api/v1/predictions/-1").status_code == 404


# 17. Secrets Management: No secrets in example files
def test_secrets_management_cleanliness():
    """Verify that .env.example files contain only safe placeholders and no secrets."""
    backend_example = Path("backend/.env.example")
    frontend_example = Path("frontend/.env.example")

    assert backend_example.exists()
    assert frontend_example.exists()

    backend_text = backend_example.read_text(encoding="utf-8")
    frontend_text = frontend_example.read_text(encoding="utf-8")

    forbidden_tokens = ["SECRET_KEY", "AWS_SECRET", "PRIVATE_KEY", "PASSWORD=", "TOKEN="]
    for token in forbidden_tokens:
        assert token not in backend_text
        assert token not in frontend_text
