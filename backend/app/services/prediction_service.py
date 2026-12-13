import time
import json
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from fastapi import UploadFile, HTTPException, status
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import desc, func, case

from app.core.config import settings
from app.core.logging_config import logger
from app.db.models import Prediction, PredictionDetail, User
from app.utils.file_utils import validate_and_save_upload, sanitize_client_filename, is_safe_path
from app.services.model_service import ModelService, ModelNotAvailableException
from app.services.disease_service import DiseaseService
from app.schemas.prediction import (
    PredictionResponseData,
    PredictionHistoryItem,
    TopPrediction,
    InferenceTiming,
    DashboardStats,
)


class PredictionService:
    @staticmethod
    async def create_prediction(
        file: UploadFile,
        db: Session,
        user_id: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> PredictionResponseData:
        start_total = time.perf_counter()
        upload_dir = settings.get_resolved_path(settings.UPLOAD_DIR)
        output_dir = settings.get_resolved_path(settings.OUTPUT_DIR)

        # 1. Validate upload payload (extension, MIME, size, image integrity) before model check
        safe_filename, saved_file_path, file_size, pil_img = await validate_and_save_upload(file, upload_dir)

        committed = False
        gradcam_path: Optional[Path] = None
        try:
            model_service = ModelService.get_instance()
            if not model_service.is_loaded():
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        "Model is not available. Please ensure the model artifact exists at "
                        f"'{settings.MODEL_PATH}'."
                    ),
                )

            # 2. Preprocess image
            t0 = time.perf_counter()
            img_array = model_service.preprocess_image(pil_img)
            t_preprocess = (time.perf_counter() - t0) * 1000.0

            # 3. Model inference
            t1 = time.perf_counter()
            pred_result = model_service.predict(img_array, top_k=top_k)
            t_infer = (time.perf_counter() - t1) * 1000.0

            # 4. Generate Grad-CAM visualization
            t2 = time.perf_counter()
            try:
                gradcam_path = model_service.generate_gradcam(
                    original_image_path=saved_file_path,
                    img_array=img_array,
                    class_index=pred_result["class_index"],
                    output_dir=output_dir,
                )
            except Exception as e:
                logger.warning(f"Grad-CAM generation failed: {str(e)}")
            t_gradcam = (time.perf_counter() - t2) * 1000.0

            # 5. Disease information lookup
            disease_info_obj = DiseaseService.get_by_model_class(
                db=db,
                model_class_name=pred_result["raw_class"],
            )
            if not disease_info_obj:
                disease_info_obj = DiseaseService.find_disease_info(
                    db=db,
                    plant_name=pred_result["plant"],
                    disease_name=pred_result["disease"],
                )

            info_available = bool(disease_info_obj and disease_info_obj.information_available)
            display_name = (
                disease_info_obj.display_name
                if disease_info_obj and disease_info_obj.display_name
                else pred_result["raw_class"].replace("___", " ").replace("_", " ")
            )

            disease_info_dict = None
            message = None
            if info_available and disease_info_obj:
                disease_info_dict = {
                    "id": disease_info_obj.id,
                    "model_class_name": disease_info_obj.model_class_name,
                    "display_name": disease_info_obj.display_name,
                    "plant": disease_info_obj.plant_name,
                    "plant_name": disease_info_obj.plant_name,
                    "disease": disease_info_obj.disease_name,
                    "disease_name": disease_info_obj.disease_name,
                    "is_healthy": disease_info_obj.is_healthy,
                    "information_available": disease_info_obj.information_available,
                    "description": disease_info_obj.description,
                    "symptoms": disease_info_obj.symptoms,
                    "management": disease_info_obj.management,
                    "general_management": disease_info_obj.general_management,
                    "prevention": disease_info_obj.prevention,
                    "source": disease_info_obj.source,
                    "source_url": disease_info_obj.source_url,
                }
            else:
                message = "Detailed disease information is not currently available for this class."
                disease_info_dict = {
                    "id": None,
                    "model_class_name": pred_result["raw_class"],
                    "display_name": display_name,
                    "plant": pred_result["plant"],
                    "plant_name": pred_result["plant"],
                    "disease": pred_result["disease"],
                    "disease_name": pred_result["disease"],
                    "is_healthy": "healthy" in pred_result["raw_class"].lower(),
                    "information_available": False,
                    "description": f"Curated scientific profile for {display_name} is currently undergoing agronomic review.",
                    "symptoms": "Pathological symptoms require verification by a certified plant diagnostic laboratory.",
                    "management": "Maintain adequate plant spacing, sanitize pruning tools, avoid overhead watering, and isolate affected foliage.",
                    "general_management": "Maintain adequate plant spacing, sanitize pruning tools, avoid overhead watering, and isolate affected foliage.",
                    "prevention": "Inspect stock regularly and consult your local agricultural extension service for certified treatment protocols.",
                    "source": "PlantDx Agronomic Registry (Pending Verification)",
                    "source_url": None,
                }

            # 6. Atomic database persistence
            img_rel_path = str(saved_file_path.relative_to(settings.BASE_DIR)).replace("\\", "/")
            db_prediction = Prediction(
                user_id=user_id,
                original_filename=sanitize_client_filename(file.filename or safe_filename),
                image_path=img_rel_path,
                predicted_class=pred_result["raw_class"],
                plant_name=pred_result["plant"],
                disease_name=pred_result["disease"],
                status=pred_result["status"],
                confidence=pred_result["confidence"],
            )
            db.add(db_prediction)
            db.flush()

            gradcam_rel_path = None
            gradcam_url = None
            if gradcam_path and gradcam_path.exists():
                gradcam_rel_path = str(gradcam_path.relative_to(settings.BASE_DIR)).replace("\\", "/")
                gradcam_url = f"{settings.API_V1_STR}/predictions/{db_prediction.id}/gradcam"

            db_detail = PredictionDetail(
                prediction_id=db_prediction.id,
                top_predictions_json=json.dumps(pred_result["top_predictions"]),
                gradcam_path=gradcam_rel_path,
            )
            db.add(db_detail)
            db.commit()
            committed = True
            db.refresh(db_prediction)

            t_total = (time.perf_counter() - start_total) * 1000.0

            top_preds = [
                TopPrediction(**item) for item in pred_result["top_predictions"]
            ]

            orig_url = f"{settings.API_V1_STR}/predictions/{db_prediction.id}/image"

            return PredictionResponseData(
                prediction_id=db_prediction.id,
                predicted_class=pred_result["raw_class"],
                display_name=display_name,
                plant=pred_result["plant"],
                disease=pred_result["disease"],
                status=pred_result["status"],
                confidence=pred_result["confidence"],
                is_low_confidence=pred_result["is_low_confidence"],
                top_predictions=top_preds,
                gradcam_available=bool(gradcam_path is not None),
                gradcam_path=gradcam_rel_path,
                gradcam_url=gradcam_url,
                original_image_url=orig_url,
                information_available=info_available,
                disease_information=disease_info_dict,
                disease_information_available=info_available,
                disease_info=disease_info_dict,
                message=message,
                inference_timing=InferenceTiming(
                    preprocessing_ms=round(t_preprocess, 2),
                    inference_ms=round(t_infer, 2),
                    gradcam_ms=round(t_gradcam, 2),
                    total_ms=round(t_total, 2),
                ),
                created_at=db_prediction.created_at,
            )

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Prediction pipeline failed: {str(e)}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Inference pipeline execution error: {str(e)}"
            )
        finally:
            if not committed:
                try:
                    db.rollback()
                except Exception:
                    pass
                for artifact_path in (saved_file_path, gradcam_path):
                    if artifact_path and artifact_path.exists():
                        artifact_path.unlink(missing_ok=True)

    @staticmethod
    def get_history(
        db: Session,
        page: int = 1,
        page_size: int = 20,
        skip: Optional[int] = None,
        limit: Optional[int] = None,
        status_filter: Optional[str] = None,
        search: Optional[str] = None,
    ) -> Tuple[List[PredictionHistoryItem], int]:
        """
        Retrieves paginated prediction history ordered descending by creation date,
        with optional status filtering and plant/disease search.
        """
        query = db.query(Prediction)

        if status_filter:
            sf = status_filter.strip().lower()
            if sf == "healthy":
                query = query.filter(Prediction.status.ilike("%healthy%"))
            elif sf == "diseased":
                query = query.filter(~Prediction.status.ilike("%healthy%"))

        if search and search.strip():
            s = f"%{search.strip()}%"
            query = query.filter(
                (Prediction.plant_name.ilike(s))
                | (Prediction.disease_name.ilike(s))
                | (Prediction.predicted_class.ilike(s))
            )

        total_count = query.count()

        if skip is not None and limit is not None:
            offset_val = skip
            limit_val = limit
        else:
            p = max(1, page)
            ps = max(1, min(100, page_size))
            offset_val = (p - 1) * ps
            limit_val = ps

        predictions = (
            query
            .options(joinedload(Prediction.details))
            .order_by(desc(Prediction.created_at))
            .offset(offset_val)
            .limit(limit_val)
            .all()
        )

        history_items = []
        for p in predictions:
            gradcam_url = None
            if p.details and p.details.gradcam_path:
                gradcam_url = f"{settings.API_V1_STR}/predictions/{p.id}/gradcam"

            orig_url = f"{settings.API_V1_STR}/predictions/{p.id}/image"
            is_healthy = "healthy" in p.status.lower() or "healthy" in p.predicted_class.lower()

            history_items.append(
                PredictionHistoryItem(
                    id=p.id,
                    original_filename=p.original_filename,
                    predicted_class=p.predicted_class,
                    plant_name=p.plant_name,
                    disease_name=p.disease_name,
                    status=p.status,
                    confidence=float(p.confidence),
                    created_at=p.created_at,
                    gradcam_url=gradcam_url,
                    original_image_url=orig_url,
                    is_healthy=is_healthy,
                )
            )
        return history_items, total_count

    @staticmethod
    def get_prediction_by_id(
        prediction_id: int,
        db: Session,
    ) -> Optional[Tuple[Prediction, Optional[dict]]]:
        prediction = db.query(Prediction).filter(Prediction.id == prediction_id).first()
        if not prediction:
            return None

        disease_info_obj = DiseaseService.get_by_model_class(
            db=db,
            model_class_name=prediction.predicted_class,
        )
        if not disease_info_obj:
            disease_info_obj = DiseaseService.find_disease_info(
                db=db,
                plant_name=prediction.plant_name,
                disease_name=prediction.disease_name,
            )

        disease_info_dict = None
        if disease_info_obj and disease_info_obj.information_available:
            disease_info_dict = {
                "id": disease_info_obj.id,
                "model_class_name": disease_info_obj.model_class_name,
                "display_name": disease_info_obj.display_name,
                "plant": disease_info_obj.plant_name,
                "plant_name": disease_info_obj.plant_name,
                "disease": disease_info_obj.disease_name,
                "disease_name": disease_info_obj.disease_name,
                "is_healthy": disease_info_obj.is_healthy,
                "information_available": disease_info_obj.information_available,
                "description": disease_info_obj.description,
                "symptoms": disease_info_obj.symptoms,
                "management": disease_info_obj.management,
                "general_management": disease_info_obj.general_management,
                "prevention": disease_info_obj.prevention,
                "source": disease_info_obj.source,
                "source_url": disease_info_obj.source_url,
            }
        else:
            disp_name = (
                disease_info_obj.display_name
                if disease_info_obj and disease_info_obj.display_name
                else prediction.predicted_class.replace("___", " ").replace("_", " ")
            )
            disease_info_dict = {
                "id": None,
                "model_class_name": prediction.predicted_class,
                "display_name": disp_name,
                "plant": prediction.plant_name,
                "plant_name": prediction.plant_name,
                "disease": prediction.disease_name,
                "disease_name": prediction.disease_name,
                "is_healthy": "healthy" in prediction.predicted_class.lower(),
                "information_available": False,
                "description": f"Curated scientific profile for {disp_name} is currently undergoing agronomic review.",
                "symptoms": "Pathological symptoms require verification by a certified plant diagnostic laboratory.",
                "management": "Maintain adequate plant spacing, sanitize pruning tools, avoid overhead watering, and isolate affected foliage.",
                "general_management": "Maintain adequate plant spacing, sanitize pruning tools, avoid overhead watering, and isolate affected foliage.",
                "prevention": "Inspect stock regularly and consult your local agricultural extension service for certified treatment protocols.",
                "source": "PlantDx Agronomic Registry (Pending Verification)",
                "source_url": None,
            }

        return prediction, disease_info_dict

    @staticmethod
    def delete_prediction(prediction_id: int, db: Session) -> bool:
        prediction = db.query(Prediction).filter(Prediction.id == prediction_id).first()
        if not prediction:
            return False

        upload_dir = settings.get_resolved_path(settings.UPLOAD_DIR)
        output_dir = settings.get_resolved_path(settings.OUTPUT_DIR)
        base_dir = settings.BASE_DIR

        try:
            if prediction.image_path:
                img_p = base_dir / prediction.image_path
                # Protect against arbitrary file deletion via path traversal
                if img_p.exists() and (is_safe_path(upload_dir, img_p) or is_safe_path(base_dir, img_p)):
                    img_p.unlink()

            if prediction.details and prediction.details.gradcam_path:
                gc_p = base_dir / prediction.details.gradcam_path
                if gc_p.exists() and (is_safe_path(output_dir, gc_p) or is_safe_path(base_dir, gc_p)):
                    gc_p.unlink()
        except Exception as e:
            logger.warning(f"Failed to delete files for prediction {prediction_id}: {str(e)}")

        db.delete(prediction)
        db.commit()
        return True

    @staticmethod
    def get_dashboard_stats(db: Session) -> DashboardStats:
        # Consolidated single-pass aggregate query
        stats_row = (
            db.query(
                func.count(Prediction.id).label("total"),
                func.sum(case((Prediction.status.ilike("%healthy%"), 1), else_=0)).label("healthy"),
                func.sum(case((Prediction.status.ilike("%low-confidence%"), 1), else_=0)).label("low_conf"),
                func.sum(
                    case(
                        (
                            (~Prediction.status.ilike("%healthy%"))
                            & (~Prediction.status.ilike("%low-confidence%")),
                            1
                        ),
                        else_=0
                    )
                ).label("diseased"),
                func.avg(Prediction.confidence).label("avg_conf"),
                func.min(Prediction.confidence).label("min_conf"),
                func.max(Prediction.confidence).label("max_conf"),
            )
            .first()
        )

        total = int(stats_row.total or 0) if stats_row else 0
        if total == 0:
            return DashboardStats(
                total_predictions=0,
                healthy_count=0,
                diseased_count=0,
                low_confidence_count=0,
                average_confidence=0.0,
                disease_distribution={},
            )

        healthy = int(stats_row.healthy or 0)
        low_conf = int(stats_row.low_conf or 0)
        diseased = int(stats_row.diseased or 0)
        avg_conf = float(stats_row.avg_conf or 0.0)
        min_conf = float(stats_row.min_conf or 0.0)
        max_conf = float(stats_row.max_conf or 0.0)

        dist_records = (
            db.query(Prediction.disease_name, func.count(Prediction.id))
            .group_by(Prediction.disease_name)
            .all()
        )
        disease_dist = {str(r[0]): int(r[1]) for r in dist_records}

        return DashboardStats(
            total_predictions=total,
            healthy_count=healthy,
            diseased_count=diseased,
            low_confidence_count=low_conf,
            average_confidence=round(avg_conf, 4),
            disease_distribution=disease_dist,
            min_confidence=round(min_conf, 4),
            max_confidence=round(max_conf, 4),
        )

