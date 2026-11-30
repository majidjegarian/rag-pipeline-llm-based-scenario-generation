import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import faiss
import numpy as np

from llm.corpus import get_data_paths, load_metadata
from llm.factory import create_llm
from llm.ollama_llm import OllamaLLM
from llm.rag_engine import RAGEngine
from retrievers import mmr, run_retriever, vrsd


class RetrieverTests(unittest.TestCase):
    def test_mmr_returns_requested_chunks_from_small_pool(self):
        docs = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        result = mmr(docs[0], docs, lambda_param=1, top_k=5)
        self.assertEqual(result, [0, 1, 2])

    def test_mmr_lambda_zero_skips_near_duplicates(self):
        docs = np.array([[1, 0], [0.99, 0.14], [0.6, 0.8]], dtype=np.float32)
        query = np.array([1, 0], dtype=np.float32)
        self.assertEqual(mmr(query, docs, lambda_param=1, top_k=2), [0, 1])
        self.assertEqual(mmr(query, docs, lambda_param=0, top_k=2), [0, 2])

    def test_unknown_retriever(self):
        with self.assertRaisesRegex(ValueError, "Unknown retriever"):
            run_retriever("bm25", np.ones(2), np.eye(2))

    def test_vrsd_uses_original_variance(self):
        query = np.array([1, 0], dtype=np.float32)
        docs = np.array([[2, 0], [1, 1]], dtype=np.float32)
        self.assertEqual(vrsd(query, docs, top_k=2, alpha=0), [0, 1])
        self.assertEqual(vrsd(query, docs, top_k=2, alpha=1), [1, 0])

    def test_zero_query_can_be_ranked(self):
        docs = np.eye(2, dtype=np.float32)
        self.assertEqual(len(mmr(np.zeros(2), docs, top_k=2)), 2)


class EngineTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.docs = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        self.index_path = self.root / "test.index"
        self.emb_path = self.root / "test.npy"
        self.metadata = [{"text": f"Source passage {index}"} for index in range(len(self.docs))]
        index = faiss.IndexFlatIP(self.docs.shape[1])
        index.add(self.docs)
        faiss.write_index(index, str(self.index_path))
        np.save(self.emb_path, self.docs)

    def test_retrieval_only_and_traced_answer(self):
        with (
            patch("llm.rag_engine.SentenceTransformer") as encoder,
            patch("llm.rag_engine.create_llm") as create_llm,
        ):
            encoder.return_value.encode.return_value = self.docs[[0]]
            model = create_llm.return_value
            model.generate.return_value = "Example answer"
            engine = RAGEngine(self.index_path, self.emb_path, self.metadata, retriever="vrsd")

            self.assertEqual(engine.retrieve("Example?", retriever="mmr1"), [0, 1, 2])
            model.generate.assert_not_called()
            answer, indices, trace = engine.query_with_trace("Example?", retriever="mmr1")

        self.assertEqual(engine.retriever, "vrsd")
        self.assertEqual(answer, "Example answer")
        self.assertEqual(indices, [0, 1, 2])
        self.assertEqual([item["faiss_score"] for item in trace["chunks"]], [1, 0, -1])
        self.assertEqual(len(trace["steps"]), 4)
        model.generate.assert_called_once()
        self.assertIn(self.metadata[0]["text"], model.generate.call_args.args[0])

    def test_load_rejects_misaligned_metadata(self):
        with self.assertRaisesRegex(ValueError, "metadata"):
            RAGEngine(self.index_path, self.emb_path, self.metadata[:1])

    def test_data_paths_and_utf8_metadata(self):
        with patch("llm.corpus.DATA_ROOT", self.root):
            paths = get_data_paths("small")
        metadata_path = self.root / "embeddings" / "asam_meta_small.jsonl"
        self.assertEqual(Path(paths["metadata"]), metadata_path)
        metadata_path.parent.mkdir()
        metadata = [{"id": "0", "text": "État"}]
        metadata_path.write_text("\n" + json.dumps(metadata[0], ensure_ascii=False), encoding="utf-8")
        self.assertEqual(load_metadata(metadata_path), metadata)


class OllamaTests(unittest.TestCase):
    def test_factory_accepts_aliases(self):
        self.assertEqual(create_llm("ollama:llama").model, "llama3.1:8b")
        self.assertEqual(create_llm("Mistral").model, "mistral:latest")
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            create_llm("gpt-4")

    @patch("llm.ollama_llm.requests.post")
    def test_generate_uses_url_timeout_and_model(self, post):
        post.return_value = Mock()
        post.return_value.json.return_value = {"response": "Answer"}
        backend = OllamaLLM("mistral:latest", host="http://localhost:11434/", timeout=30)

        self.assertEqual(backend.generate("Prompt"), "Answer")
        post.assert_called_once_with(
            "http://localhost:11434/api/generate",
            json={"model": "mistral:latest", "prompt": "Prompt", "stream": False, "keep_alive": 0},
            timeout=30,
        )


if __name__ == "__main__":
    unittest.main()
