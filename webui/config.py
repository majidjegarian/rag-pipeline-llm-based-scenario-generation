OLLAMA_OPTIONS = {
    "Mistral 7B": "ollama:mistral",
    "DeepSeek R1 7B": "ollama:deepseek",
    "Llama 3.1 8B": "ollama:llama",
}

# The chat sidebar also offers the two comparison modes.
LLM_OPTIONS = {
    **OLLAMA_OPTIONS,
    "Compare all LLMs": "compare_all",
    "Compare all retrievers": "compare_retrievers",
}

RETRIEVER_OPTIONS = {
    "VRSD": "vrsd",
    "MMR λ=0 (diversity)": "mmr0",
    "MMR λ=0.5 (balanced)": "mmr05",
    "MMR λ=1 (relevance)": "mmr1",
}

RETRIEVER_DESCRIPTIONS = {
    "vrsd": "Cosine relevance minus a variance penalty on each embedding.",
    "mmr0": "After the first match, prioritize diversity.",
    "mmr05": "Balance relevance and diversity.",
    "mmr1": "Rank by relevance.",
}

DATA_SOURCE_OPTIONS = {
    "Standard (400 tokens)": "standard",
    "Large (600 tokens)": "large",
    "Small (250 tokens)": "small",
}

DATA_SOURCE_DESCRIPTIONS = {
    "standard": "400 tokens per window, with 60-token overlap.",
    "large": "600 tokens per window, with 80-token overlap.",
    "small": "250 tokens per window, with 40-token overlap.",
}

DEFAULT_TOPK = 5
DEFAULT_FAISS_TOPN = 20
DEFAULT_VRSD_ALPHA = 0.2

PAGE_TITLE = "ASAM RAG"
SYSTEM_NAME = "ASAM OpenSCENARIO RAG"
