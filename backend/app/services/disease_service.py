from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import or_, and_, func
from app.db.models import DiseaseInformation
from app.db.seed import DISEASE_SEED_DATA


class DiseaseService:
    @staticmethod
    def get_by_id(db: Session, disease_id: int) -> Optional[DiseaseInformation]:
        """Retrieves a single disease profile by its primary key ID."""
        return db.query(DiseaseInformation).filter(DiseaseInformation.id == disease_id).first()

    @staticmethod
    def get_by_model_class(db: Session, model_class_name: str) -> Optional[DiseaseInformation]:
        """
        Retrieves disease profile matching the exact or normalized model class token
        (e.g., 'Tomato___Early_blight').
        """
        if not model_class_name:
            return None
        
        target = model_class_name.strip()
        
        # 1. Exact match on model_class_name column
        record = (
            db.query(DiseaseInformation)
            .filter(DiseaseInformation.model_class_name == target)
            .first()
        )
        if record:
            return record

        # 2. Case-insensitive match on model_class_name
        record = (
            db.query(DiseaseInformation)
            .filter(func.lower(DiseaseInformation.model_class_name) == target.lower())
            .first()
        )
        if record:
            return record

        # 3. Parse plant and disease tokens if delimited by '___'
        parts = target.split("___")
        if len(parts) >= 2:
            plant_token = parts[0].replace("_", " ").strip()
            disease_token = parts[1].replace("_", " ").strip()
            found = DiseaseService.find_disease_info(db, plant_token, disease_token)
            if found:
                return found

        # 4. Fallback search by clean name across disease_name or display_name
        clean_name = target.replace("___", " ").replace("_", " ").strip()
        record = (
            db.query(DiseaseInformation)
            .filter(
                or_(
                    func.lower(DiseaseInformation.disease_name) == clean_name.lower(),
                    func.lower(DiseaseInformation.display_name) == clean_name.lower(),
                )
            )
            .first()
        )
        return record

    @staticmethod
    def get_by_plant(db: Session, plant_name: str) -> List[DiseaseInformation]:
        """Retrieves all disease records associated with a specific host crop."""
        if not plant_name:
            return []
        p_clean = plant_name.strip().lower()
        return (
            db.query(DiseaseInformation)
            .filter(func.lower(DiseaseInformation.plant_name) == p_clean)
            .all()
        )

    @staticmethod
    def get_by_disease(db: Session, disease_name: str) -> List[DiseaseInformation]:
        """Retrieves all records matching a specific disease pathology name."""
        if not disease_name:
            return []
        d_clean = disease_name.strip().lower()
        return (
            db.query(DiseaseInformation)
            .filter(func.lower(DiseaseInformation.disease_name) == d_clean)
            .all()
        )

    @staticmethod
    def list_all(db: Session, skip: int = 0, limit: int = 100) -> List[DiseaseInformation]:
        """Returns paginated list of all botanical pathology profiles."""
        return (
            db.query(DiseaseInformation)
            .order_by(DiseaseInformation.id.asc())
            .offset(skip)
            .limit(limit)
            .all()
        )

    @staticmethod
    def search(
        db: Session,
        plant: Optional[str] = None,
        disease: Optional[str] = None,
        class_name: Optional[str] = None,
        q: Optional[str] = None,
        search_query: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 50,
    ) -> List[DiseaseInformation]:
        """
        Performs safe, parameterized multi-attribute search across crop catalog.
        """
        q_term = q or search_query or query
        stmt = db.query(DiseaseInformation)

        if class_name:
            c_clean = class_name.strip()
            stmt = stmt.filter(
                or_(
                    DiseaseInformation.model_class_name == c_clean,
                    func.lower(DiseaseInformation.model_class_name) == c_clean.lower(),
                )
            )

        if plant and plant.strip():
            p_clean = plant.strip().lower()
            stmt = stmt.filter(func.lower(DiseaseInformation.plant_name).contains(p_clean))

        if disease and disease.strip():
            d_clean = disease.strip().lower()
            stmt = stmt.filter(func.lower(DiseaseInformation.disease_name).contains(d_clean))

        if q_term and q_term.strip():
            q_clean = f"%{q_term.strip().lower()}%"
            stmt = stmt.filter(
                or_(
                    func.lower(DiseaseInformation.plant_name).like(q_clean),
                    func.lower(DiseaseInformation.disease_name).like(q_clean),
                    func.lower(DiseaseInformation.display_name).like(q_clean),
                    func.lower(DiseaseInformation.description).like(q_clean),
                    func.lower(DiseaseInformation.symptoms).like(q_clean),
                )
            )

        return stmt.limit(limit).all()

    @staticmethod
    def find_disease_info(
        db: Session,
        plant_name: str,
        disease_name: str,
    ) -> Optional[DiseaseInformation]:
        """
        Attempts exact match, then case-insensitive partial match for plant and disease.
        """
        p_clean = plant_name.lower().strip() if plant_name else ""
        d_clean = disease_name.lower().strip() if disease_name else ""

        # 1. Exact match
        if p_clean and d_clean:
            record = (
                db.query(DiseaseInformation)
                .filter(
                    func.lower(DiseaseInformation.plant_name) == p_clean,
                    func.lower(DiseaseInformation.disease_name) == d_clean,
                )
                .first()
            )
            if record:
                return record

        # 2. Relaxed match: plant contains and disease contains
        if p_clean and d_clean:
            record = (
                db.query(DiseaseInformation)
                .filter(
                    func.lower(DiseaseInformation.plant_name).contains(p_clean),
                    func.lower(DiseaseInformation.disease_name).contains(d_clean),
                )
                .first()
            )
            if record:
                return record

        # 3. Match purely by disease name if provided
        if d_clean:
            record = (
                db.query(DiseaseInformation)
                .filter(func.lower(DiseaseInformation.disease_name) == d_clean)
                .first()
            )
            if record:
                return record

            record = (
                db.query(DiseaseInformation)
                .filter(func.lower(DiseaseInformation.disease_name).contains(d_clean))
                .first()
            )
            if record:
                return record

        # 4. Match purely by plant name if provided
        if p_clean:
            record = (
                db.query(DiseaseInformation)
                .filter(func.lower(DiseaseInformation.plant_name) == p_clean)
                .first()
            )
            if record:
                return record

        return None

    # Backward-compatible aliases for Phase 10 call sites
    get_all_diseases = list_all
    get_disease_by_id = get_by_id
    get_disease_by_class_name = get_by_model_class
