import os

import requests

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "1200"))


class OllamaLLM:
    """Thin client for Ollama's /api/generate endpoint."""

    def __init__(
        self,
        model: str = "mistral:latest",
        host: str = OLLAMA_BASE_URL,
        auto_unload: bool = True,
        timeout: float = OLLAMA_TIMEOUT,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.auto_unload = auto_unload
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        if self.auto_unload:
            # Free GPU memory so several models can run one after another.
            payload["keep_alive"] = 0
        response = requests.post(f"{self.host}/api/generate", json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()["response"]
