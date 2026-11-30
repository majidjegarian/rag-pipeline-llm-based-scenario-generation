from pathlib import Path

import requests
import streamlit as st

from llm.corpus import get_data_paths, load_metadata
from llm.ollama_llm import OLLAMA_BASE_URL
from webui.logger import logger


def check_data_files(data_source="standard"):
    return [f"{name}: {path}" for name, path in get_data_paths(data_source).items() if not Path(path).is_file()]


def check_ollama_connection():
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        response.raise_for_status()
        return True, response.json().get("models", [])
    except (requests.RequestException, ValueError) as error:
        logger.warning(f"Ollama check failed: {error}")
        return False, []


def validate_system(data_source="standard"):
    errors = [f"Missing {file}" for file in check_data_files(data_source)]
    connected, models = check_ollama_connection()
    if not connected:
        errors.append(f"Cannot connect to Ollama at {OLLAMA_BASE_URL}. Start Ollama and try again.")
    elif not models:
        errors.append("No Ollama models are installed. Pull a model listed in the README.")
    return not errors, errors


# Heavy objects are cached so the embedding model loads once per settings combination.
@st.cache_resource(ttl=300)
def get_rag_engine(llm_spec, retriever, data_source, topk, faiss_topn, alpha=0.2):
    from llm.rag_engine import RAGEngine

    paths = get_data_paths(data_source)
    return RAGEngine(
        index_path=paths["index"],
        emb_path=paths["embeddings"],
        meta=load_metadata(paths["metadata"]),
        retriever=retriever,
        topk=topk,
        faiss_topn=faiss_topn,
        llm_spec=llm_spec,
        alpha=alpha,
    )


@st.cache_resource(ttl=300)
def get_evaluator(data_source, llm_spec, topk, faiss_topn, alpha):
    from evaluation.evaluator import MultiRetrieverEvaluator

    return MultiRetrieverEvaluator(data_source, llm_spec, topk, faiss_topn, alpha)


def clear_rag_cache():
    get_rag_engine.clear()
    get_evaluator.clear()
