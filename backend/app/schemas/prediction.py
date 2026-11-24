from datetime import datetime
from typing import List, Optional, Any, Generic, TypeVar, Dict
from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ApiError(BaseModel):
    code: str
    message: str
    details: Optional[Any] = None


class ApiResponse(BaseModel, Generic[T]):
    success: bool
    data: Optional[T] = None
    error: Optional[ApiError] = None
    total: Optional[int] = None
    page: Optional[int] = None
    page_size: Optional[int] = None


class TopPrediction(BaseModel):
    class_name: str = Field(..., alias="class")
    confidence: float
    plant: str
    disease: str

    model_config = ConfigDict(populate_by_name=True)


class InferenceTiming(BaseModel):
    preprocessing_ms: float
    inference_ms: float
    gradcam_ms: float
    total_ms: float


class PredictionResponseData(BaseModel):
    prediction_id: int
    predicted_class: str
    display_name: Optional[str] = None
    plant: str
    disease: str
    status: str
    confidence: float
    is_low_confidence: bool = False
    top_predictions: List[TopPrediction]
    gradcam_available: bool = False
    gradcam_path: Optional[str] = None
    gradcam_url: Optional[str] = None
    original_image_url: Optional[str] = None
    information_available: bool = False
    disease_information: Optional[Dict[str, Any]] = None
    disease_information_available: bool = False
    disease_info: Optional[Dict[str, Any]] = None
    message: Optional[str] = None
    inference_timing: Optional[InferenceTiming] = None
    created_at: datetime
    disclaimer: str = (
        "Disclaimer: This prediction is an AI-based preliminary classification for educational "
        "and decision-support purposes, not a definitive agricultural or biological diagnosis."
    )

    model_config = ConfigDict(from_attributes=True)



class PredictionHistoryItem(BaseModel):
    id: int
    original_filename: str
    predicted_class: str
    plant_name: str
    disease_name: str
    status: str
    confidence: float
    created_at: datetime
    gradcam_url: Optional[str] = None
    original_image_url: Optional[str] = None
    is_healthy: Optional[bool] = None

    model_config = ConfigDict(from_attributes=True)


class PredictionDetailResponse(BaseModel):
    prediction: PredictionResponseData
    disease_info: Optional[Dict[str, Any]] = None


class DashboardStats(BaseModel):
    total_predictions: int
    healthy_count: int
    diseased_count: int
    low_confidence_count: int
    average_confidence: float
    disease_distribution: Dict[str, int]
    min_confidence: Optional[float] = None
    max_confidence: Optional[float] = None
