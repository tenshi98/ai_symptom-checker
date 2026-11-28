"""Modelos de respuesta del servicio AI Medical Symptom Checker."""
from pydantic import BaseModel, Field


class SymptomAnalysisResponse(BaseModel):
    """Respuesta del endpoint principal."""

    analysis: str = Field(..., description="Posibles causas y consejo general.")
