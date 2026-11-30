from evaluation.metrics import calculate_all_metrics
from llm.corpus import get_data_paths, load_metadata
from llm.rag_engine import RAGEngine


class MultiRetrieverEvaluator:
    """Runs one question through several retrievers on a shared engine."""

    def __init__(self, data_source="standard", llm_spec="ollama:mistral", topk=5, faiss_topn=20, vrsd_alpha=0.2):
        paths = get_data_paths(data_source)
        self.engine = RAGEngine(
            index_path=paths["index"],
            emb_path=paths["embeddings"],
            meta=load_metadata(paths["metadata"]),
            llm_spec=llm_spec,
            topk=topk,
            faiss_topn=faiss_topn,
            alpha=vrsd_alpha,
        )

    @property
    def metadata(self):
        return self.engine.metadata

    def evaluate_single_retriever(self, question, ground_truth_answer, ground_truth_chunk, retriever):
        try:
            answer, indices, trace = self.engine.query_with_trace(question, retriever=retriever)
            if not indices:
                return {"success": False, "retriever": retriever, "error": "No relevant chunks found"}

            chunks = [self.metadata[index]["text"] for index in indices]
            return {
                "success": True,
                "retriever": retriever,
                "answer": answer,
                "chunks": chunks,
                "chunk_indices": indices,
                "faiss_scores": [chunk["faiss_score"] for chunk in trace["chunks"]],
                "metrics": calculate_all_metrics(question, ground_truth_answer, ground_truth_chunk, answer, chunks),
            }
        except Exception as error:
            return {"success": False, "retriever": retriever, "error": str(error)}

    def evaluate_all_retrievers(self, question, ground_truth_answer, ground_truth_chunk, retrievers):
        return [
            self.evaluate_single_retriever(question, ground_truth_answer, ground_truth_chunk, retriever)
            for retriever in retrievers
        ]
