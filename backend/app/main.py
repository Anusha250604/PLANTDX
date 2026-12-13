import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.core.logging_config import setup_logging, logger
from app.db.database import init_db
from app.api.v1.routes_health import router as health_router
from app.api.v1.routes_prediction import router as prediction_router
from app.api.v1.routes_disease import router as disease_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize logging, directories, and database tables
    setup_logging()
    logger.info("Initializing Plant Disease Detection API (Phase 10 Integration)...")

    # Ensure required storage directories exist
    upload_dir = settings.get_resolved_path(settings.UPLOAD_DIR)
    output_dir = settings.get_resolved_path(settings.OUTPUT_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize Database tables if not already present
    init_db()
    logger.info("Database initialized successfully.")

    yield

    logger.info("Plant Disease Detection API shutting down.")


should_enable_docs = (
    settings.ENABLE_DOCS if settings.ENABLE_DOCS is not None else settings.DEBUG
)

app = FastAPI(
    title="Plant Disease Detection API",
    version=settings.VERSION,
    description="Phase 10 Production Integration for Plant Disease Detection and Explainable Diagnosis.",
    docs_url="/docs" if should_enable_docs else None,
    redoc_url="/redoc" if should_enable_docs else None,
    openapi_url="/openapi.json" if should_enable_docs else None,
    lifespan=lifespan,
)

# Mount outputs directory for static access if needed
output_path = settings.get_resolved_path(settings.OUTPUT_DIR)
output_path.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(output_path)), name="outputs")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Total-Count"],
)


# Security Headers Middleware
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

    # Content-Security-Policy configured to protect APIs while supporting Swagger documentation
    if request.url.path in ["/docs", "/redoc", "/openapi.json"]:
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "img-src 'self' data: https://fastapi.tiangolo.com; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net;"
        )
    else:
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "img-src 'self' data: blob:; "
            "style-src 'self' 'unsafe-inline'; "
            "script-src 'self';"
        )
    return response


# Request timing & logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start_time) * 1000
    logger.info(
        f"{request.method} {request.url.path} - Status: {response.status_code} ({duration_ms:.2f}ms)"
    )
    return response


# Global Exception Handlers
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": {
                "code": f"HTTP_{exc.status_code}",
                "message": exc.detail,
            },
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
        content={
            "success": False,
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Invalid request payload.",
                "details": exc.errors(),
            },
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(
        f"Unhandled internal exception on {request.method} {request.url.path}: {str(exc)}",
        exc_info=True,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected server error occurred. Please contact the administrator.",
            },
        },
    )


# Register API v1 Routers
app.include_router(health_router, prefix=settings.API_V1_STR)
app.include_router(prediction_router, prefix=settings.API_V1_STR)
app.include_router(disease_router, prefix=settings.API_V1_STR)


@app.get("/", summary="Root Endpoint")
def root():
    """
    Phase 10 Root Endpoint providing system status and documentation reference.
    """
    return {
        "success": True,
        "status": "online",
        "message": "Plant Disease Detection API is running",
        "documentation": "/docs" if should_enable_docs else "disabled_in_production",
        "version": settings.VERSION,
        "environment": settings.APP_ENV,
    }

