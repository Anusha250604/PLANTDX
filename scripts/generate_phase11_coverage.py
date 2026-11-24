import json
import sys
from pathlib import Path
from datetime import datetime, timezone

# Ensure backend root is on sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.db.database import SessionLocal, init_db
from app.db.models import DiseaseInformation
from app.db.seed import seed_disease_information

def generate_coverage():
    init_db()
    with SessionLocal() as db:
        seed_disease_information(db)
        records = db.query(DiseaseInformation).order_by(DiseaseInformation.id.asc()).all()
        classes_list = []
        sources_set = set()
        for r in records:
            if r.source:
                sources_set.add(r.source)
            classes_list.append({
                "id": r.id,
                "model_class_name": r.model_class_name,
                "display_name": r.display_name,
                "plant_name": r.plant_name,
                "disease_name": r.disease_name,
                "is_healthy": r.is_healthy,
                "information_available": r.information_available,
                "source": r.source,
                "source_url": r.source_url
            })
        total = len(classes_list)
        healthy = sum(1 for c in classes_list if c["is_healthy"])
        detailed_disease = sum(1 for c in classes_list if c["information_available"] and not c["is_healthy"])
        unavailable = sum(1 for c in classes_list if not c["information_available"])

    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "database": "plant_disease.db",
        "total_model_classes": 38,
        "total_database_mappings": total,
        "detailed_disease_profiles": detailed_disease,
        "healthy_classes_count": healthy,
        "detailed_information_available": detailed_disease + healthy,
        "missing_information_count": unavailable,
        "sources_count": len(sources_set),
        "sources_cited": sorted(list(sources_set)),
        "classes": classes_list
    }

    out_path = Path("data/plantdisease_database_coverage.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"Successfully generated {out_path}: {total} database records, {healthy} healthy classes, {detailed_disease} disease profiles.")

if __name__ == "__main__":
    generate_coverage()
