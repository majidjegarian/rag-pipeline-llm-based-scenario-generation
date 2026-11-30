import json
from pathlib import Path

from question_gen.records import is_question


def read_questions(lines):
    """Parse JSONL lines; each record needs 'question' and 'answer'."""
    questions = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            question = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError(f"Invalid JSON on line {number}: {error}") from error
        if not is_question(question):
            raise ValueError(f"Line {number} needs a question and an answer.")
        if not isinstance(question.get("relevant_chunk"), str):
            question["relevant_chunk"] = ""
        questions.append(question)
    return questions


def load_from_file(filepath):
    path = Path(filepath)
    try:
        with path.open(encoding="utf-8-sig") as data:
            return read_questions(data)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error


def load_questions_from_dir(directory):
    questions = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        questions.extend(load_from_file(path))
    return questions
