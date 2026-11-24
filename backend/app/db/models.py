from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    DateTime,
    ForeignKey,
    Text,

)
from sqlalchemy.orm import relationship
from app.db.database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=True)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    predictions = relationship("Prediction", back_populates="user", cascade="all, delete-orphan")


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    original_filename = Column(String(255), nullable=False)
    image_path = Column(String(512), nullable=False)
    predicted_class = Column(String(120), nullable=False, index=True)
    plant_name = Column(String(100), nullable=False, index=True)
    disease_name = Column(String(100), nullable=False, index=True)
    status = Column(String(50), nullable=False)  # Healthy, Diseased, Low-confidence
    confidence = Column(Float, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False, index=True)

    user = relationship("User", back_populates="predictions")
    details = relationship(
        "PredictionDetail",
        back_populates="prediction",
        uselist=False,
        cascade="all, delete-orphan",
    )


class PredictionDetail(Base):
    __tablename__ = "prediction_details"

    id = Column(Integer, primary_key=True, index=True)
    prediction_id = Column(
        Integer,
        ForeignKey("predictions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    top_predictions_json = Column(Text, nullable=False)  # JSON serialized list
    gradcam_path = Column(String(512), nullable=True)

    prediction = relationship("Prediction", back_populates="details")


# Alias for naming consistency
PredictionDetails = PredictionDetail


class DiseaseInformation(Base):
    __tablename__ = "disease_information"

    id = Column(Integer, primary_key=True, index=True)
    model_class_name = Column(String(120), unique=True, index=True, nullable=True)
    plant_name = Column(String(100), nullable=False, index=True)
    disease_name = Column(String(100), nullable=False, index=True)
    display_name = Column(String(150), nullable=True)
    is_healthy = Column(Boolean, default=False, nullable=False)
    information_available = Column(Boolean, default=True, nullable=False)
    description = Column(Text, nullable=False)
    symptoms = Column(Text, nullable=False)
    general_management = Column(Text, nullable=False)
    prevention = Column(Text, nullable=False)
    source = Column(String(255), nullable=True)
    source_url = Column(String(512), nullable=True)
    created_at = Column(DateTime, default=utcnow, nullable=False)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    @property
    def management(self) -> str:
        """Alias for general_management."""
        return self.general_management

