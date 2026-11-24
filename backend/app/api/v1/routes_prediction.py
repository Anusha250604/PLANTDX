import json
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, status, Response, Path as PathParam
from fastapi.responses import JSONResponse, FileResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import get_db
from app.utils.file_utils import is_safe_path
from app.services.prediction_service import PredictionService
from app.schemas.prediction import (
    ApiResponse,
    PredictionResponseData,
    PredictionHistoryItem,
    PredictionDetailResponse,
    DashboardStats,
    TopPrediction,
)

router = APIRouter(tags=["Predictions"])


@router.post(
    "/predict",
    summary="Predict Plant Disease",
    response_model=ApiResponse[PredictionResponseData],
    status_code=status.HTTP_200_OK,
)
async def predict_plant_disease(
    file: Optional[UploadFile] = File(None, description="Plant leaf image (multipart/form-data)"),
    image: Optional[UploadFile] = File(None, description="Alias for file upload field"),
    top_k: Optional[int] = Query(None, ge=1, le=38, description="Number of top predictions to return (1-38)"),
    db: Session = Depends(get_db),
):
    """
    Upload a plant leaf image for automated disease diagnosis:
    1. Validates format (JPEG, PNG, WEBP), content integrity, and size limits.
    2. Normalizes image to 224x224 RGB.
    3. Runs inference via trained EfficientNet-B0 (38 PlantVillage classes).
    4. Computes top-k predictions and confidence.
    5. Generates Grad-CAM visual explainability heatmap on 'top_conv'.
    6. Attaches disease information and persists prediction history in database.
    """
    upload_file = file or image
    if upload_file is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No image file provided. Please provide a file in the 'file' or 'image' field.",
        )

    result = await PredictionService.create_prediction(
        file=upload_file,
        db=db,
        top_k=top_k,
    )
    return ApiResponse(success=True, data=result)


@router.get(
    "/predictions",
    summary="Get Prediction History",
    response_model=ApiResponse[List[PredictionHistoryItem]],
)
def get_prediction_history(
    response: Response,
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    skip: Optional[int] = Query(None, ge=0, description="Optional offset parameter"),
    limit: Optional[int] = Query(None, ge=1, le=100, description="Optional limit parameter"),
    status: Optional[str] = Query(None, max_length=50, description="Filter by status (e.g. 'healthy', 'diseased')"),
    search: Optional[str] = Query(None, max_length=100, description="Search term for plant or disease"),
    db: Session = Depends(get_db),
):
    """
    Returns previous prediction history with pagination, status filter, and keyword search.
    """
    history_items, total_count = PredictionService.get_history(
        db=db,
        page=page,
        page_size=page_size,
        skip=skip,
        limit=limit,
        status_filter=status,
        search=search,
    )
    response.headers["X-Total-Count"] = str(total_count)
    return ApiResponse(
        success=True,
        data=history_items,
        total=total_count,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/predictions/{prediction_id}",
    summary="Get Prediction Details",
    response_model=ApiResponse[PredictionDetailResponse],
)
def get_prediction_by_id(
    prediction_id: int,
    db: Session = Depends(get_db),
):
    """
    Retrieves full details for a previous prediction including top-k predictions
    and associated plant disease information.
    """
    if prediction_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with ID {prediction_id} not found."
        )
    res = PredictionService.get_prediction_by_id(prediction_id, db)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with ID {prediction_id} not found."
        )

    pred, disease_info = res

    top_preds_list = []
    gradcam_url = None
    if pred.details:
        if pred.details.top_predictions_json:
            try:
                raw_top = json.loads(pred.details.top_predictions_json)
                top_preds_list = [TopPrediction(**item) for item in raw_top]
            except Exception:
                pass
        if pred.details.gradcam_path:
            gradcam_url = f"{settings.API_V1_STR}/predictions/{pred.id}/gradcam"


    orig_url = f"{settings.API_V1_STR}/predictions/{pred.id}/image"

    info_available = bool(disease_info and disease_info.get("information_available", True))
    pred_data = PredictionResponseData(
        prediction_id=pred.id,
        predicted_class=pred.predicted_class,
        display_name=disease_info.get("display_name") if disease_info else pred.predicted_class.replace("___", " ").replace("_", " "),
        plant=pred.plant_name,
        disease=pred.disease_name,
        status=pred.status,
        confidence=round(pred.confidence, 4),
        is_low_confidence="low-confidence" in pred.status.lower(),
        top_predictions=top_preds_list,
        gradcam_available=bool(gradcam_url is not None),
        gradcam_path=pred.details.gradcam_path if pred.details else None,
        gradcam_url=gradcam_url,
        original_image_url=orig_url,
        information_available=info_available,
        disease_information=disease_info,
        disease_information_available=info_available,
        disease_info=disease_info,
        message=None if info_available else "Detailed disease information is not currently available for this class.",
        created_at=pred.created_at,
    )

    return ApiResponse(
        success=True,
        data=PredictionDetailResponse(
            prediction=pred_data,
            disease_info=disease_info,
        )
    )


@router.delete(
    "/predictions/{prediction_id}",
    summary="Delete Prediction",
)
def delete_prediction(
    prediction_id: int,
    db: Session = Depends(get_db),
):
    """
    Deletes a prediction record and its associated physical files.
    """
    if prediction_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with ID {prediction_id} not found."
        )
    deleted = PredictionService.delete_prediction(prediction_id, db)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with ID {prediction_id} not found."
        )
    return {
        "success": True,
        "message": f"Prediction with ID {prediction_id} deleted successfully."
    }


@router.get(
    "/predictions/{prediction_id}/gradcam",
    summary="Stream Grad-CAM Visualization",
)
def stream_gradcam_image(
    prediction_id: int,
    db: Session = Depends(get_db),
):
    """
    Streams the Grad-CAM visualization image file for a given prediction.
    Enforces path containment to prevent directory traversal.
    """
    if prediction_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with ID {prediction_id} not found."
        )
    res = PredictionService.get_prediction_by_id(prediction_id, db)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with ID {prediction_id} not found."
        )

    pred, _ = res
    if not pred.details or not pred.details.gradcam_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Grad-CAM visualization was not generated for this prediction."
        )

    # Prevent path traversal attacks
    if ".." in pred.details.gradcam_path:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden path traversal attempt in file reference.",
        )

    file_path = settings.BASE_DIR / pred.details.gradcam_path
    if not file_path.exists():
        # Also check relative to PROJECT_ROOT
        file_path = settings.PROJECT_ROOT / pred.details.gradcam_path
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Grad-CAM file could not be found on disk."
        )

    if not (is_safe_path(settings.BASE_DIR, file_path) or is_safe_path(settings.PROJECT_ROOT, file_path)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden access outside allowed directory.",
        )

    return FileResponse(str(file_path), media_type="image/jpeg")


@router.get(
    "/predictions/{prediction_id}/image",
    summary="Stream Original Leaf Image",
)
def stream_original_image(
    prediction_id: int,
    db: Session = Depends(get_db),
):
    """
    Streams the original uploaded leaf image for a given prediction.
    Enforces path containment to prevent directory traversal.
    """
    if prediction_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with ID {prediction_id} not found."
        )
    res = PredictionService.get_prediction_by_id(prediction_id, db)
    if not res:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction with ID {prediction_id} not found."
        )

    pred, _ = res
    if not pred.image_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original image path is missing."
        )

    # Prevent path traversal attacks
    if ".." in pred.image_path:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden path traversal attempt in file reference.",
        )

    file_path = settings.BASE_DIR / pred.image_path
    if not file_path.exists():
        file_path = settings.PROJECT_ROOT / pred.image_path
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original image file not found on disk."
        )

    if not (is_safe_path(settings.BASE_DIR, file_path) or is_safe_path(settings.PROJECT_ROOT, file_path)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden access outside allowed directory.",
        )

    return FileResponse(str(file_path), media_type="image/jpeg")


@router.get(
    "/dashboard/stats",
    summary="Dashboard Summary Statistics",
    response_model=ApiResponse[DashboardStats],
)
def get_dashboard_statistics(db: Session = Depends(get_db)):
    """
    Provides aggregated diagnostic statistics for dashboard reporting.
    """
    stats = PredictionService.get_dashboard_stats(db)
    return ApiResponse(success=True, data=stats)
