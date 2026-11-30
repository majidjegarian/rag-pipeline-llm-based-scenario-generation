import unittest
from unittest.mock import Mock, patch

from evaluation.metrics import calculate_all_metrics, calculate_precision_recall
from evaluation.questions import read_questions


class MetricTests(unittest.TestCase):
    def test_lexical_metrics(self):
        metrics = calculate_all_metrics(
            "Which colors appear?",
            "red blue",
            "red green blue",
            "red green yellow unknown",
            ["red green", "green yellow"],
        )
        expected = {
            "precision": 0.5,
            "recall": 2 / 3,
            "f1_retrieval": 4 / 7,
            "diversity": 2 / 3,
            "answer_correctness": 1 / 3,
            "faithfulness": 3 / 4,
            "hallucination": 1 / 4,
        }
        self.assertEqual(metrics.keys(), expected.keys())
        for name, value in expected.items():
            self.assertAlmostEqual(metrics[name], value)

    def test_missing_reference(self):
        self.assertEqual(calculate_precision_recall(["red"], ""), (0.0, 0.0))


class QuestionLoaderTests(unittest.TestCase):
    def test_reads_records_with_and_without_passages(self):
        rows = read_questions([
            "",
            '{"question": "Q1", "answer": "A1", "relevant_chunk": "Passage"}',
            '{"question": "Q2", "answer": "A2", "relevant_chunk": null}',
        ])
        self.assertEqual([row["relevant_chunk"] for row in rows], ["Passage", ""])

    def test_reports_line_number(self):
        with self.assertRaisesRegex(ValueError, "line 2"):
            read_questions(["", "bad JSON"])

    def test_requires_question_and_answer(self):
        with self.assertRaisesRegex(ValueError, "question and an answer"):
            read_questions(['{"question": "Q"}'])


class EvaluatorTests(unittest.TestCase):
    def test_reuses_one_engine_for_each_retriever(self):
        from evaluation.evaluator import MultiRetrieverEvaluator

        engine = Mock()
        engine.metadata = [{"text": "a matching passage"}]
        engine.query_with_trace.return_value = ("a matching passage", [0], {"chunks": [{"faiss_score": 0.95}]})

        with (
            patch("evaluation.evaluator.RAGEngine", return_value=engine),
            patch("evaluation.evaluator.load_metadata", return_value=engine.metadata),
        ):
            results = MultiRetrieverEvaluator().evaluate_all_retrievers(
                "Q", "a matching passage", "a matching passage", ["vrsd", "mmr05"]
            )

        retrievers = [call.kwargs["retriever"] for call in engine.query_with_trace.call_args_list]
        self.assertEqual(retrievers, ["vrsd", "mmr05"])
        self.assertTrue(all(result["success"] for result in results))
        self.assertEqual(results[0]["faiss_scores"], [0.95])
        self.assertEqual(results[0]["metrics"]["answer_correctness"], 1.0)


if __name__ == "__main__":
    unittest.main()
