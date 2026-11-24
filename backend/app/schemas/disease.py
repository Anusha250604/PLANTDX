from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, ConfigDict, Field


class DiseaseInfoBase(BaseModel):
    model_class_name: Optional[str] = None
    plant_name: str
    disease_name: str
    display_name: Optional[str] = None
    is_healthy: bool = False
    information_available: bool = True
    description: str
    symptoms: str
    general_management: str
    prevention: str
    source: Optional[str] = None
    source_url: Optional[str] = None


class DiseaseInfoResponse(DiseaseInfoBase):
    id: Optional[int] = None
    management: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    def model_post_init(self, __context: Any) -> None:
        if self.management is None and self.general_management:
            self.management = self.general_management


class DiseaseInfoCreate(DiseaseInfoBase):
    pass


class DiseaseCoverageSummary(BaseModel):
    total_model_classes: int
    database_mappings: int
    detailed_information_available: int
    healthy_classes: int
    information_unavailable: int
    classes: List[Dict[str, Any]]
