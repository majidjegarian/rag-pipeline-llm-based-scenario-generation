import json
from pathlib import Path


def is_question(item):
    """True for a dict with non-empty 'question' and 'answer' strings."""
    return isinstance(item, dict) and all(
        isinstance(item.get(field), str) and item[field].strip() for field in ("question", "answer")
    )


def parse_question_list(response):
    """Extract the first JSON array in a model response."""
    start = response.find("[")
    end = response.rfind("]")
    if start == -1 or end < start:
        return []
    try:
        records = json.loads(response[start:end + 1])
    except json.JSONDecodeError:
        return []
    return [item for item in records if is_question(item)]


def parse_question_lines(response):
    """Extract JSONL question records, skipping any other lines."""
    records = []
    for line in response.splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if is_question(item):
            records.append(item)
    return records


def write_questions(path, questions, mode="a"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8", newline="\n") as output:
        for question in questions:
            output.write(json.dumps(question, ensure_ascii=False) + "\n")
    return path
