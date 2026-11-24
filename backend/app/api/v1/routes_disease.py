from typing import List, Optional, Dict, Any
from fastapi import APIRouter, Depends, HTTPException, Query, Path as PathParam, status
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import DiseaseInformation
from app.services.disease_service import DiseaseService
from app.schemas.disease import DiseaseInfoResponse, DiseaseCoverageSummary

router = APIRouter(tags=["Diseases"])


@router.get("/diseases", summary="Get Diseases List")
def get_diseases(
    skip: int = Query(0, ge=0, description="Pagination offset"),
    limit: int = Query(100, ge=1, le=200, description="Items per page"),
    db: Session = Depends(get_db),
):
    """
    Returns disease knowledge catalog entries without fabricating records.
    """
    records = DiseaseService.list_all(db=db, skip=skip, limit=limit)
    return {
        "success": True,
        "data": [
            DiseaseInfoResponse.model_validate(r).model_dump()
            for r in records
        ],
    }


@router.get("/diseases/coverage", summary="Get Disease Coverage Summary")
def get_disease_coverage(db: Session = Depends(get_db)):
    """
    Returns automated coverage metrics across all 38 PlantVillage model classes.
    Calculates detailed profiles, healthy classes, and information availability.
    """
    all_records = DiseaseService.list_all(db=db, skip=0, limit=200)
    total_classes = 38
    db_mappings = len(all_records)
    healthy_count = sum(1 for r in all_records if r.is_healthy)
    detailed_count = sum(1 for r in all_records if r.information_available and not r.is_healthy)
    unavailable_count = sum(1 for r in all_records if not r.information_available)

    summary = {
        "total_model_classes": total_classes,
        "database_mappings": db_mappings,
        "total_database_mappings": db_mappings,
        "detailed_disease_profiles": detailed_count,
        "detailed_information_count": detailed_count,
        "detailed_information_available": detailed_count,
        "healthy_classes": healthy_count,
        "healthy_classes_count": healthy_count,
        "information_unavailable": unavailable_count,
        "missing_information_count": unavailable_count,
        "classes": [
            {
                "id": r.id,
                "model_class_name": r.model_class_name,
                "plant_name": r.plant_name,
                "disease_name": r.disease_name,
                "display_name": r.display_name,
                "is_healthy": r.is_healthy,
                "information_available": r.information_available,
                "source": r.source,
            }
            for r in all_records
        ],
    }
    return {
        "success": True,
        "data": summary,
    }


@router.get("/diseases/lookup/search", summary="Search Disease Information")
def search_disease_info(
    plant: Optional[str] = Query(None, max_length=100, description="Host plant name (e.g., Tomato)"),
    disease: Optional[str] = Query(None, max_length=100, description="Disease pathology name (e.g., Early Blight)"),
    class_name: Optional[str] = Query(None, max_length=120, description="Raw model class token (e.g., Tomato___Early_blight)"),
    model_class: Optional[str] = Query(None, max_length=120, description="Alternative alias for raw model class token"),
    q: Optional[str] = Query(None, max_length=100, description="Free-text search query across symptoms, description, crop"),
    db: Session = Depends(get_db),
):
    """
    Searches curated botanical disease catalog by crop, disease, class name, or keyword query.
    Returns deterministic, parameterized search results without hallucinations.
    """
    record = None
    target_class = class_name or model_class

    if target_class:
        record = DiseaseService.get_by_model_class(db, target_class)
    elif plant and disease:
        record = DiseaseService.find_disease_info(db, plant_name=plant, disease_name=disease)
    elif disease:
        record = DiseaseService.find_disease_info(db, plant_name="", disease_name=disease)
    elif plant:
        # If plant alone, check exact/first match
        records = DiseaseService.get_by_plant(db, plant)
        if records:
            record = records[0]
    elif q:
        matches = DiseaseService.search(db, q=q, limit=1)
        if matches:
            record = matches[0]

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No matching disease information found for query (plant='{plant}', disease='{disease}', class='{class_name}').",
        )

    return {
        "success": True,
        "data": DiseaseInfoResponse.model_validate(record).model_dump(),
    }


@router.get("/diseases/class/{model_class_name}", summary="Get Disease by Model Class")
@router.get("/diseases/by-class/{model_class_name}", summary="Get Disease by Model Class (Alias)")
def get_disease_by_model_class(
    model_class_name: str = PathParam(..., max_length=120, description="Model class token"),
    db: Session = Depends(get_db),
):
    """
    Retrieves botanical profile corresponding directly to the EfficientNet model class string.
    """
    record = DiseaseService.get_by_model_class(db=db, model_class_name=model_class_name)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Disease information for class '{model_class_name}' not found.",
        )
    return {
        "success": True,
        "data": DiseaseInfoResponse.model_validate(record).model_dump(),
    }


@router.get("/diseases/plant/{plant_name}", summary="Get Diseases by Plant")
def get_diseases_by_plant(
    plant_name: str = PathParam(..., max_length=100, description="Host crop name"),
    db: Session = Depends(get_db),
):
    """
    Retrieves all catalogued pathologies and health categories for a specified crop host.
    """
    records = DiseaseService.get_by_plant(db=db, plant_name=plant_name)
    return {
        "success": True,
        "data": [
            DiseaseInfoResponse.model_validate(r).model_dump()
            for r in records
        ],
    }


@router.get("/diseases/{disease_id}", summary="Get Disease by ID")
def get_disease_by_id(
    disease_id: int,
    db: Session = Depends(get_db),
):
    """
    Retrieves disease information by primary key without fabricating records.
    """
    if disease_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Disease with ID {disease_id} not found."
        )
    record = DiseaseService.get_by_id(db=db, disease_id=disease_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Disease with ID {disease_id} not found."
        )
    return {
        "success": True,
        "data": DiseaseInfoResponse.model_validate(record).model_dump(),
    }
