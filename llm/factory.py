from llm.ollama_llm import OllamaLLM

# Aliases for the models compared in the thesis.
OLLAMA_MODELS = {
    "mistral": "mistral:latest",
    "deepseek": "deepseek-r1:7b",
    "llama": "llama3.1:8b",
}


def create_llm(spec: str) -> OllamaLLM:
    """Build a model from an alias such as 'mistral' or 'ollama:mistral'."""
    name = spec.strip().lower().removeprefix("ollama:")
    if name not in OLLAMA_MODELS:
        raise ValueError(f"Unknown model '{spec}'. Choose from: {', '.join(OLLAMA_MODELS)}")
    return OllamaLLM(model=OLLAMA_MODELS[name])
