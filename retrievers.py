import numpy as np

# MMR relevance weight (lambda) for each retriever name.
MMR_WEIGHTS = {"mmr0": 0.0, "mmr05": 0.5, "mmr1": 1.0}
RETRIEVERS = ("vrsd", *MMR_WEIGHTS)


def _normalize(query_vec, doc_vecs):
    if query_vec.ndim == 2 and query_vec.shape[0] == 1:
        query_vec = query_vec[0]
    if doc_vecs.ndim != 2 or query_vec.shape != (doc_vecs.shape[1],):
        raise ValueError("Query and document embedding dimensions must match.")

    query = query_vec / max(np.linalg.norm(query_vec), 1e-12)
    norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    return query, doc_vecs / (norms + 1e-12)


def mmr(query_vec, doc_vecs, lambda_param=0.5, top_k=5):
    """Maximal Marginal Relevance: lambda * sim(q, d) - (1 - lambda) * max sim(d, selected)."""
    query, docs = _normalize(query_vec, doc_vecs)
    relevance = docs @ query
    candidates = list(range(len(docs)))
    selected = []

    for _ in range(min(top_k, len(candidates))):
        scores = relevance[candidates]
        if selected:
            redundancy = (docs[candidates] @ docs[selected].T).max(axis=1)
            scores = lambda_param * scores - (1 - lambda_param) * redundancy
        selected.append(candidates.pop(int(np.argmax(scores))))

    return selected


def vrsd(query_vec, doc_vecs, top_k=5, alpha=0.2):
    """Cosine relevance minus alpha * variance of each candidate embedding."""
    query, docs = _normalize(query_vec, doc_vecs)
    scores = docs @ query - alpha * np.var(doc_vecs, axis=1)
    return np.argsort(scores)[::-1][:max(top_k, 0)].tolist()


def run_retriever(retriever_name, query_vec, candidate_vecs, top_k=5, alpha=0.2):
    name = retriever_name.lower()
    if name == "vrsd":
        return vrsd(query_vec, candidate_vecs, top_k=top_k, alpha=alpha)
    if name in MMR_WEIGHTS:
        return mmr(query_vec, candidate_vecs, lambda_param=MMR_WEIGHTS[name], top_k=top_k)
    raise ValueError(f"Unknown retriever: {retriever_name}")
