import re
from itertools import combinations

# Display label -> metric key.
METRIC_LABELS = {
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1_retrieval",
    "Diversity": "diversity",
    "Correctness": "answer_correctness",
    "Faithfulness": "faithfulness",
    "Hallucination": "hallucination",
}

STOPWORDS = frozenset("""
the a an and or but in on at to for of with by from as is was are were been
be have has had do does did will would should could may might can this that these
those it its which what who when where why how not i you we they he she
""".split())


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def calculate_precision_recall(
    retrieved_chunks: list[str], ground_truth_chunk: str, threshold: float = 0.3
) -> tuple[float, float]:
    """Precision: share of chunks with Jaccard >= threshold. Recall: best reference word coverage."""
    if not retrieved_chunks or not ground_truth_chunk:
        return 0.0, 0.0

    reference = _words(ground_truth_chunk)
    matches = 0
    recall = 0.0
    for chunk in retrieved_chunks:
        words = _words(chunk)
        if words:
            overlap = len(reference & words)
            matches += overlap / len(reference | words) >= threshold
            if reference:
                recall = max(recall, overlap / len(reference))
    return matches / len(retrieved_chunks), recall


def calculate_diversity_score(chunks: list[str]) -> float:
    """Mean pairwise Jaccard distance between chunks."""
    if len(chunks) < 2:
        return 1.0
    pairs = combinations(filter(None, map(_words, chunks)), 2)
    distances = [1.0 - len(left & right) / len(left | right) for left, right in pairs]
    return sum(distances) / len(distances) if distances else 0.0


def calculate_answer_correctness(generated_answer: str, ground_truth_answer: str) -> float:
    """Token F1 between generated and reference answers."""
    generated = _words(generated_answer or "")
    reference = _words(ground_truth_answer or "")
    if not generated or not reference:
        return 0.0
    overlap = len(generated & reference)
    return _f1(overlap / len(generated), overlap / len(reference))


def calculate_faithfulness(answer: str, relevant_chunks: list[str]) -> float:
    """Share of answer words found in the retrieved chunks."""
    answer_words = _words(answer or "")
    context = set().union(*map(_words, relevant_chunks))
    return len(answer_words & context) / len(answer_words) if answer_words else 0.0


def calculate_hallucination_score(answer: str, ground_truth_chunk: str, retrieved_chunks: list[str]) -> float:
    """Share of non-stopword answer words absent from all context."""
    content = _words(answer or "") - STOPWORDS
    if not content:
        return 0.0
    context = _words(ground_truth_chunk or "").union(*map(_words, retrieved_chunks))
    return len(content - context) / len(content)


def calculate_all_metrics(
    question: str,
    ground_truth_answer: str,
    ground_truth_chunk: str,
    generated_answer: str,
    retrieved_chunks: list[str],
) -> dict[str, float]:
    precision, recall = calculate_precision_recall(retrieved_chunks, ground_truth_chunk)
    return {
        "precision": precision,
        "recall": recall,
        "f1_retrieval": _f1(precision, recall),
        "diversity": calculate_diversity_score(retrieved_chunks),
        "answer_correctness": calculate_answer_correctness(generated_answer, ground_truth_answer),
        "faithfulness": calculate_faithfulness(generated_answer, retrieved_chunks),
        "hallucination": calculate_hallucination_score(generated_answer, ground_truth_chunk, retrieved_chunks),
    }
