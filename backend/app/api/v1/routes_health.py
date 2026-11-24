from fastapi import APIRouter
from app.core.config import settings
from app.services.model_service import ModelService

router = APIRouter(tags=["Health"])


@router.get("/health", summary="System & Model Health Check")
def health_check():
    """
    Phase 10 Health API endpoint.
    Reports operational status of the service, live model loading readiness,
    and Grad-CAM layer configuration.
    """
    model_service = ModelService.get_instance()
    is_loaded = model_service.is_loaded()
    classes_count = len(model_service.class_indices)
    classes_sample = list(model_service.class_indices.values())[:5]

    details = {
        "model_loaded": is_loaded,
        "model_name": "EfficientNetB0",
        "model_path": str(model_service.model_path),
        "configured_target_conv_layer": settings.TARGET_CONV_LAYER,
        "classes_count": classes_count,
        "classes_sample": classes_sample,
        "metadata": model_service.metadata,
    }

    status_str = "ok" if is_loaded else "degraded"

    return {
        "success": True,
        "status": status_str,
        "service": "Plant Disease Detection and Explainable Diagnosis API",
        "version": settings.VERSION,
        "model_loaded": is_loaded,
        "details": details,
        "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        # Backward-compatible data envelope for Phase 1 consumers
        "data": {
            "status": "healthy" if is_loaded else "degraded",
            "service": "plant-disease-api",
            "model_loaded": is_loaded,
            "classes_count": classes_count,
            "target_conv_layer": settings.TARGET_CONV_LAYER,
            **details,
        },
    }
