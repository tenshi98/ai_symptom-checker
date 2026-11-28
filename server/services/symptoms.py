"""Lógica de dominio: Verificador de síntomas médicos asistido por IA local (DeepSeek)."""
from server.services.ollama import OllamaClient


class SymptomService:
    """Servicio que construye el prompt y delega la generación en Ollama."""

    FALLBACK = "No information available."

    def __init__(self, client: OllamaClient) -> None:
        """Guarda el cliente de Ollama inyectado.

        :param client: Cliente configurado para el modelo local.
        :type client: server.services.ollama.OllamaClient
        """
        self._client = client

    def analyze(self, symptoms: str) -> str:
        """Construye el prompt de dominio y devuelve el texto generado.

        :returns: Respuesta del modelo o el texto de reserva.
        :rtype: str
        """
        full_prompt = (
            "Analyze the following symptoms and suggest possible health conditions:\n\n"
            f"Symptoms: {symptoms}\n\n"
            "Provide a short list of possible causes and general advice "
            "(no treatment recommendations)."
        )
        return self._client.generate(full_prompt, self.FALLBACK)
