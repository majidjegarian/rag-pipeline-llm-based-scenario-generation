import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from question_gen.passages import generate_questions
from question_gen.records import parse_question_lines, parse_question_list
from question_gen.sections import parse_pairs


class ResponseParsingTests(unittest.TestCase):
    def test_json_array_keeps_valid_pairs(self):
        response = 'Answer: [{"question": "Q", "answer": "A"}, {"question": "Q"}, 123]'
        self.assertEqual(parse_question_list(response), [{"question": "Q", "answer": "A"}])

    def test_jsonl_ignores_other_lines(self):
        response = 'preface\n{"question": "Q1", "answer": "A1"}\n{"question": "Q2"}'
        self.assertEqual(parse_question_lines(response), [{"question": "Q1", "answer": "A1"}])

    def test_q_and_a_lines(self):
        text = "Q: What?\nA: This.\nQ: Unanswered\nQ: Why?\nA: Because."
        self.assertEqual(
            parse_pairs(text), [{"question": "What?", "answer": "This."}, {"question": "Why?", "answer": "Because."}]
        )


class GenerationTests(unittest.TestCase):
    @patch("question_gen.passages.Client")
    def test_batch_mode_maps_questions_to_chunks_and_respects_limit(self, client):
        client.return_value.generate.return_value = {
            "response": "\n".join([
                json.dumps({"chunk_id": 1, "question": "Q1", "answer": "A1"}),
                json.dumps({"chunk_id": 9, "question": "Unknown chunk", "answer": "A"}),
                json.dumps({"chunk_id": 0, "question": "Q0", "answer": "A0"}),
            ])
        }
        metadata = [{"id": "c0", "text": "first"}, {"id": "c1", "text": "second"}]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out.jsonl"
            count = generate_questions(
                metadata, output, mode="batch", model="m", template="{{batch_chunks}}", limit=2, batch_size=2
            )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(count, 2)
        self.assertEqual([row["source_chunk_id"] for row in rows], ["c1", "c0"])
        self.assertEqual(rows[0]["relevant_chunk"], "second")


if __name__ == "__main__":
    unittest.main()
