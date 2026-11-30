import time

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from llm.corpus import EMBEDDING_MODEL
from llm.factory import create_llm
from llm.prompt_builder import build_prompt
from retrievers import run_retriever


class RAGEngine:
    """FAISS candidate search, MMR/VRSD reranking and Ollama generation."""

    def __init__(
        self,
        index_path: str,
        emb_path: str,
        meta: list[dict],
        retriever: str = "mmr05",
        topk: int = 5,
        faiss_topn: int = 20,
        llm_spec: str = "ollama:mistral",
        alpha: float = 0.2,
    ):
        if min(topk, faiss_topn) < 1:
            raise ValueError("topk and faiss_topn must be positive.")

        self.index = faiss.read_index(str(index_path))
        self.embeddings = np.load(emb_path)
        self.metadata = meta
        if self.embeddings.shape != (self.index.ntotal, self.index.d):
            raise ValueError("FAISS index and embeddings must have matching dimensions and row counts.")
        if len(self.metadata) != self.index.ntotal:
            raise ValueError("FAISS index and metadata must have matching row counts.")

        self.retriever = retriever
        self.topk = topk
        self.faiss_topn = faiss_topn
        self.alpha = alpha
        self.llm = create_llm(llm_spec)
        self.encoder = SentenceTransformer(EMBEDDING_MODEL)

    def _retrieve(self, question, retriever, trace=None):
        def record(name, start):
            if trace is not None:
                trace["steps"].append({"name": name, "duration_ms": (time.perf_counter() - start) * 1000})

        if self.index.ntotal == 0:
            return []

        start = time.perf_counter()
        # Same prefix convention as the indexed passages ("passage: ").
        query = self.encoder.encode([f"query: {question}"], convert_to_numpy=True, normalize_embeddings=True)
        record("Embed query (BGE)", start)

        start = time.perf_counter()
        candidate_count = min(self.index.ntotal, max(self.faiss_topn, self.topk))
        scores, indices = self.index.search(query, candidate_count)
        record("FAISS search (top-N)", start)

        valid = (indices[0] >= 0) & (indices[0] < len(self.embeddings))
        candidates = indices[0][valid]
        if candidates.size == 0:
            return []

        start = time.perf_counter()
        selected = run_retriever(retriever, query[0], self.embeddings[candidates], top_k=self.topk, alpha=self.alpha)
        record(f"Reranking ({retriever})", start)

        chosen = candidates[selected].tolist()
        if trace is not None:
            trace["chunks"] = [
                {"idx": index, "faiss_score": float(score)}
                for index, score in zip(chosen, scores[0][valid][selected])
            ]
        return chosen

    def retrieve(self, question: str, *, retriever: str | None = None) -> list[int]:
        """Return the selected chunk rows without calling the LLM."""
        return self._retrieve(question, retriever or self.retriever)

    def _run_pipeline(self, question, retriever, trace=None):
        indices = self._retrieve(question, retriever, trace)
        if not indices:
            return "No relevant chunks found.", indices

        prompt = build_prompt(question, [self.metadata[i]["text"] for i in indices])
        start = time.perf_counter()
        answer = self.llm.generate(prompt)
        if trace is not None:
            trace["steps"].append({"name": "LLM generate", "duration_ms": (time.perf_counter() - start) * 1000})
        return answer, indices

    def query(self, question: str, *, retriever: str | None = None):
        """Return (answer, chunk rows)."""
        return self._run_pipeline(question, retriever or self.retriever)

    def query_with_trace(self, question: str, *, retriever: str | None = None):
        """Return (answer, chunk rows, trace with step timings and FAISS scores)."""
        trace = {"question": question, "steps": [], "chunks": []}
        answer, indices = self._run_pipeline(question, retriever or self.retriever, trace)
        return answer, indices, trace
