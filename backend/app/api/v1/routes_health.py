from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import get_db
from app.services.model_service import ModelService

router = APIRouter(tags=["Health"])


@router.get("/health", summary="System & Model Health Check")
def health_check(db: Session = Depends(get_db)):
    """
    Phase 10 Health API endpoint.
    Reports operational status of the service, database connectivity,
    live model loading readiness, and Grad-CAM layer configuration.
    """
    db_connected = False
    try:
        db.execute(text("SELECT 1"))
        db_connected = True
    except Exception:
        db_connected = False

    model_service = ModelService.get_instance()
    is_loaded = model_service.is_loaded()
    classes_count = len(model_service.class_indices)
    classes_sample = list(model_service.class_indices.values())[:5]

    details = {
        "model_loaded": is_loaded,
        "database_connected": db_connected,
        "model_name": "EfficientNetB0",
        "model_path": str(model_service.model_path),
        "configured_target_conv_layer": settings.TARGET_CONV_LAYER,
        "classes_count": classes_count,
        "classes_sample": classes_sample,
        "metadata": model_service.metadata,
    }

    if not db_connected:
        status_str = "unhealthy"
        data_status = "unhealthy"
        success_flag = False
    elif is_loaded:
        status_str = "ok"
        data_status = "healthy"
        success_flag = True
    else:
        status_str = "degraded"
        data_status = "degraded"
        success_flag = True

    payload = {
        "success": success_flag,
        "status": status_str,
        "service": "Plant Disease Detection and Explainable Diagnosis API",
        "version": settings.VERSION,
        "model_loaded": is_loaded,
        "database_connected": db_connected,
        "details": details,
        "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        # Backward-compatible data envelope for Phase 1 consumers
        "data": {
            "status": data_status,
            "service": "plant-disease-api",
            "model_loaded": is_loaded,
            "database_connected": db_connected,
            "classes_count": classes_count,
            "target_conv_layer": settings.TARGET_CONV_LAYER,
            **details,
        },
    }

    if not db_connected:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload,
        )
    return payload
