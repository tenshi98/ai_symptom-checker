"""Rutas HTTP del servicio AI Medical Symptom Checker.

Expone la página de inicio y el endpoint ``/medical/``. La comunicación
con Ollama se delega en :class:`server.services.symptoms.SymptomService`,
inyectado por FastAPI.
"""
import logging
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException
from fastapi.responses import FileResponse

from server.config import get_settings
from server.dependencies import SymptomServiceDep
from server.schemas.responses import SymptomAnalysisResponse
from server.services.ollama import OllamaRequestError, OllamaResponseError

logger = logging.getLogger(__name__)

router = APIRouter()
"""Enrutador con los endpoints públicos del servicio."""


@router.get("/", response_class=FileResponse, summary="Sirve la interfaz web")
def serve_homepage() -> FileResponse:
    """Devuelve el archivo ``static/index.html``.

    :returns: Respuesta con el HTML de la aplicación.
    :rtype: fastapi.responses.FileResponse
    """
    settings = get_settings()
    return FileResponse(settings.static_dir / "index.html")


@router.post("/medical/", response_model=SymptomAnalysisResponse, summary="Analiza síntomas y sugiere posibles causas")
def analyze_symptoms(
    service: SymptomServiceDep,
    symptoms: Annotated[str, Form(description="Síntomas que se analizarán.")],
) -> SymptomAnalysisResponse:
    """Analiza síntomas y sugiere posibles causas.

    :param service: Servicio de dominio inyectado por FastAPI.
    :returns: Resultado generado por el modelo.
    :rtype: server.schemas.responses.SymptomAnalysisResponse
    :raises fastapi.HTTPException: ``500`` si la comunicación con Ollama falla.
    """
    try:
        result = service.analyze(symptoms)
    except OllamaRequestError as exc:
        logger.error("Fallo al contactar con Ollama: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Request to Ollama failed: {exc}",
        ) from exc
    except OllamaResponseError as exc:
        logger.error("Respuesta inválida de Ollama: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SymptomAnalysisResponse(analysis=result)
