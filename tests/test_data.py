"""Checks that the bundled chunk sets, embeddings and indexes line up."""

import json
import unittest
from pathlib import Path

import faiss
import numpy as np

from llm.corpus import DATA_SOURCES, get_chunk_path, get_data_paths, load_metadata
from scripts.chunk_asam import CHUNK_WINDOWS, chunk_sections, clean_html_to_text

SAMPLE_QUESTIONS = Path(__file__).resolve().parents[1] / "data" / "questions" / "sample_questions.jsonl"


class BundledIndexTests(unittest.TestCase):
    def test_each_chunk_set_is_aligned(self):
        for source in DATA_SOURCES:
            with self.subTest(source=source):
                paths = get_data_paths(source)
                index = faiss.read_index(paths["index"])
                embeddings = np.load(paths["embeddings"])
                metadata = load_metadata(paths["metadata"])

                self.assertEqual(embeddings.shape, (index.ntotal, index.d))
                self.assertEqual(len(metadata), index.ntotal)
                self.assertEqual(metadata, load_metadata(get_chunk_path(source)))
                np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-3)

    def test_sample_questions_have_references(self):
        rows = [json.loads(line) for line in SAMPLE_QUESTIONS.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(rows)
        self.assertTrue(all(row["question"] and row["answer"] and row["relevant_chunk"] for row in rows))


class ChunkerTests(unittest.TestCase):
    def test_headings_start_new_sections(self):
        html = "<h1>Title</h1><p>Intro.</p><h2>Part</h2><p>Body text.</p><div>Ignored</div>"
        text = clean_html_to_text(html)
        chunks = list(chunk_sections(text, "standard"))

        self.assertNotIn("Ignored", text)
        self.assertEqual([chunk["section"] for chunk in chunks], ["sec_0001", "sec_0002"])
        self.assertTrue(chunks[1]["text"].startswith("## Part"))

    def test_windows_overlap(self):
        window, overlap = CHUNK_WINDOWS["small"]
        chunks = list(chunk_sections("\n# Head\n" + "word " * 600, "small"))
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[1]["start_token"], window - overlap)


if __name__ == "__main__":
    unittest.main()
